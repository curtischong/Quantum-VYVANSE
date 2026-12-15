#!/usr/bin/env python3
"""Standalone Open-Core 4f Crystal/Exchange Field Extractor & 14-Orbital 4f^n Multiplet CI
for Quantum ESPRESSO Open-Core 4f Runs.

Reads converged open-core potential/spin files exported by our QE `opencore_4f` patch
(binary V_eff(nr1,nr2,nr3) & B_xc(nr1,nr2,nr3,3) in Ry + metadata JSON with lattice,
rare-earth atom positions, and atomic radial 4f orbital r, R_4f(r)) and computes:
  1. Exact Fourier-Bessel site-resolved Wybourne crystal-field tensors B_k^q (k=2,4,6, all q)
     and 7x7 Hermitian V_CF^(I) (eV) for every rare-earth site in the unit cell.
  2. Direct real-space / plane-wave matrix element cross-check <Phi_4f | V_eff | Phi_4f>
     (BZ-averaged / exact isolated-atom integral verification).
  3. Ab initio open-core 3d-4f exchange fields B_ex^OC (Tesla) on every RE site.
  4. Exact 14-spin-orbital relativistic 4f^n multiplet CI (H_Coul + H_SOC + H_CF + H_ex)
     yielding free-ion Hund/J audit, J-mixing shift, K_1(T), K_2(T), MAE(T), theta_eq(T),
     and spin-reorientation temperature T_SR (single-site SmCo5 and multi-site Nd2Fe14B!).
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import factorial, pi, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.special import spherical_jn
try:
    from scipy.special import sph_harm_y as _sph_harm_y
    def _eval_sph_harm(ell: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        return _sph_harm_y(ell, m, theta, phi)
except ImportError:
    from scipy.special import sph_harm as _sph_harm
    def _eval_sph_harm(ell: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        return _sph_harm(m, ell, phi, theta)

RY_EV = 13.605693122994
KB_EV = 8.617333262145179e-5
MUB_EV_T = 5.7883818060e-5
BOHR_TO_M = 0.529177210903e-10
EV_TO_J = 1.602176634e-19


# =============================================================================
# 1. Exact Angular Momentum, Wigner 3j, Gaunt c^k, and Wybourne C^(k)_q
# =============================================================================

def wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    if t_min > t_max:
        return 0.0
    pref = (
        ((-1) ** (j1 - j2 - m3))
        * sqrt(
            factorial(j1 + j2 - j3) * factorial(j1 - j2 + j3) * factorial(-j1 + j2 + j3)
            / factorial(j1 + j2 + j3 + 1)
        )
        * sqrt(
            factorial(j1 + m1) * factorial(j1 - m1)
            * factorial(j2 + m2) * factorial(j2 - m2)
            * factorial(j3 + m3) * factorial(j3 - m3)
        )
    )
    tot = 0.0
    for t in range(t_min, t_max + 1):
        den = (
            factorial(t)
            * factorial(j3 - j2 + t + m1)
            * factorial(j3 - j1 + t - m2)
            * factorial(j1 + j2 - j3 - t)
            * factorial(j1 - t - m1)
            * factorial(j2 - t + m2)
        )
        tot += ((-1) ** t) / den
    return float(pref * tot)


def gaunt_ck(l: int, m1: int, m2: int, k: int) -> float:
    q = m1 - m2
    if abs(q) > k:
        return 0.0
    return ((-1) ** m1) * (2 * l + 1) * wigner_3j(l, k, l, 0, 0, 0) * wigner_3j(l, k, l, -m1, q, m2)


def wybourne_C_kq_matrix(k: int, q: int) -> np.ndarray:
    M = np.zeros((7, 7), dtype=np.complex128)
    for i1, m1 in enumerate(range(-3, 4)):
        for i2, m2 in enumerate(range(-3, 4)):
            if m1 - m2 == q:
                M[i1, i2] = gaunt_ck(3, m1, m2, k)
    return M


def complex_ylm_vecs(vecs: np.ndarray, ell: int, m: int) -> np.ndarray:
    """Standard Condon-Shortley complex spherical harmonic Y_{lm}(hat{v})."""
    r = np.linalg.norm(vecs, axis=1)
    theta = np.where(r > 1e-14, np.arccos(np.clip(vecs[:, 2] / np.maximum(r, 1e-14), -1.0, 1.0)), 0.0)
    phi = np.arctan2(vecs[:, 1], vecs[:, 0])
    return _eval_sph_harm(ell, m, theta, phi)


# =============================================================================
# 2. Fourier-Bessel Crystal-Field & Exchange Extractor from QE Open-Core Export
# =============================================================================

def load_qe_opencore_export(meta_json: Path) -> dict[str, Any]:
    """Load QE open-core potential dump written by our patched pw.x."""
    meta = json.loads(meta_json.read_text())
    base = meta_json.parent
    nr1, nr2, nr3 = int(meta["nr1"]), int(meta["nr2"]), int(meta["nr3"])
    v_raw = np.fromfile(base / meta["veff_file"], dtype=np.float64)
    # QE Fortran stores v_rs(nr1, nr2, nr3, 4) column-major -> reshape Fortran order!
    v_grid = v_raw.reshape((nr1, nr2, nr3, 4), order="F")
    meta["v_grid"] = v_grid
    meta["cell_bohr"] = np.asarray(meta["cell_bohr"], dtype=np.float64)
    return meta


def extract_crystal_and_exchange_fields(
    cell_bohr: np.ndarray,
    v_grid_ry: np.ndarray,
    re_sites: list[dict[str, Any]],
    radial_4f_by_species: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    ecutrho_ry: float | None = None,
    verify_pw_matrix: bool = True,
) -> list[dict[str, Any]]:
    """Extract site-resolved Wybourne B_k^q (k=2,4,6), 7x7 V_CF (eV), and B_ex^OC (Tesla).

    Parameters
    ----------
    cell_bohr : (3, 3) rows = lattice vectors in bohr
    v_grid_ry : (nr1, nr2, nr3, 4) [V_eff, Bx, By, Bz] in Ry
    re_sites : list of dicts with keys 'site', 'label', 'species', 'frac'
    radial_4f_by_species : dict[species -> (r_bohr, R_4f(r))] normalized int r^2 R^2 dr = 1
    """
    nr1, nr2, nr3, _ = v_grid_ry.shape
    ng = float(nr1 * nr2 * nr3)
    b_rec = 2.0 * pi * np.linalg.inv(cell_bohr).T

    # Fourier coefficients V(G) = sum_r V(r) exp(-i G.r) / N_grid so V(r) = sum_G V(G) exp(+i G.r)
    v0_fft = np.fft.fftn(v_grid_ry[..., 0]) / ng
    b_fft = [np.fft.fftn(v_grid_ry[..., a + 1]) / ng for a in range(3)]

    f0 = np.fft.fftfreq(nr1) * nr1
    f1 = np.fft.fftfreq(nr2) * nr2
    f2 = np.fft.fftfreq(nr3) * nr3
    g0, g1, g2 = np.meshgrid(f0, f1, f2, indexing="ij")
    G_vecs = (
        g0[..., None] * b_rec[0] + g1[..., None] * b_rec[1] + g2[..., None] * b_rec[2]
    ).reshape(-1, 3)
    G_mag = np.linalg.norm(G_vecs, axis=1)
    v0_flat = v0_fft.ravel()
    b_flat = [bf.ravel() for bf in b_fft]

    # Inscribed G-sphere mask (matches QE's ecutrho cutoff, eliminating anisotropic FFT corners)
    if ecutrho_ry is not None:
        g2_cut = float(ecutrho_ry)  # in Ry, |G|^2 <= ecutrho
    else:
        g_face = min(
            0.5 * nr1 / np.linalg.norm(np.linalg.inv(b_rec)[0]),
            0.5 * nr2 / np.linalg.norm(np.linalg.inv(b_rec)[1]),
            0.5 * nr3 / np.linalg.norm(np.linalg.inv(b_rec)[2]),
        )
        g2_cut = g_face ** 2
    keep = (G_mag ** 2) <= (g2_cut + 1e-10)
    G_vecs = G_vecs[keep]
    G_mag = G_mag[keep]
    v0_flat = v0_flat[keep]
    b_flat = [bf[keep] for bf in b_flat]

    # Racah spherical harmonics C^(k)_q(G_hat) = sqrt(4*pi/(2k+1)) Y_{kq}(G_hat)
    C_G: dict[tuple[int, int], np.ndarray] = {}
    for k in (0, 2, 4, 6):
        fac = sqrt(4.0 * pi / (2 * k + 1))
        for q in range(-k, k + 1):
            c_arr = fac * complex_ylm_vecs(G_vecs, k, q)
            if k > 0:
                c_arr = np.where(G_mag > 1e-12, c_arr, 0.0)
            C_G[(k, q)] = c_arr

    # Radial Bessel integrals J_k(G) = int r^2 R_4f(r)^2 j_k(G r) dr
    g_max = float(np.max(G_mag))
    s_grid = np.linspace(0.0, g_max + 0.05, max(32, int(np.ceil((g_max + 0.05) / 0.015)) + 1))
    J_k_by_sp: dict[str, dict[int, np.ndarray]] = {}
    for sp, (r, R) in radial_4f_by_species.items():
        r = np.asarray(r, dtype=float)
        R = np.asarray(R, dtype=float)
        norm = sqrt(float(simpson((r ** 2) * (R ** 2), x=r)))
        R = R / norm
        w_r = (r ** 2) * (R ** 2)
        J_k_by_sp[sp] = {}
        for k in (0, 2, 4, 6):
            tab = np.empty(len(s_grid), dtype=float)
            for s0 in range(0, len(s_grid), 256):
                qs = s_grid[s0 : s0 + 256]
                tab[s0 : s0 + len(qs)] = simpson(spherical_jn(k, qs[:, None] * r[None, :]) * w_r[None, :], x=r, axis=1)
            J_k_by_sp[sp][k] = CubicSpline(s_grid, tab, bc_type="natural")(G_mag)

    C_mat = {(k, q): wybourne_C_kq_matrix(k, q) for k in (2, 4, 6) for q in range(-k, k + 1)}

    # Optional independent real-space spherical-quadrature cross-check <phi_4f,m | V_eff | phi_4f,m'>
    # (Gauss-Legendre polar x uniform-azimuth Lebedev-like exact angular grid up to l=6)
    if verify_pw_matrix:
        n_th = 16
        n_ph = 32
        mu_gl, w_gl = np.polynomial.legendre.leggauss(n_th)
        th_gl = np.arccos(mu_gl)
        ph_gl = np.linspace(0.0, 2.0 * pi, n_ph, endpoint=False)
        TH, PH = np.meshgrid(th_gl, ph_gl, indexing="ij")
        W_ang = np.meshgrid(w_gl, np.full(n_ph, 2.0 * pi / n_ph), indexing="ij")
        w_ang = (W_ang[0] * W_ang[1]).ravel()
        u_dirs = np.column_stack([
            (np.sin(TH) * np.cos(PH)).ravel(),
            (np.sin(TH) * np.sin(PH)).ravel(),
            np.cos(TH).ravel(),
        ])
        Y3 = np.column_stack([complex_ylm_vecs(u_dirs, 3, m) for m in range(-3, 4)])  # (Nang, 7)

    results = []
    for s in re_sites:
        sp = s["species"]
        frac = np.asarray(s["frac"], dtype=float)
        r_cart = frac @ cell_bohr
        phase = np.exp(1j * (G_vecs @ r_cart))
        v0_ph = v0_flat * phase

        B_kq_eV: dict[tuple[int, int], complex] = {}
        V_cf_7x7 = np.zeros((7, 7), dtype=np.complex128)
        for k in (2, 4, 6):
            ik = (1j) ** k
            jk_G = J_k_by_sp[sp][k]
            for q in range(-k, k + 1):
                val_ry = np.sum(v0_ph * ((2 * k + 1) * ik) * C_G[(k, q)].conj() * jk_G)
                val_eV = complex(val_ry * RY_EV)
                B_kq_eV[(k, q)] = val_eV
                V_cf_7x7 += val_eV * C_mat[(k, q)]
        V_cf_7x7 = 0.5 * (V_cf_7x7 + V_cf_7x7.conj().T)

        wyb_meV = {
            "B20": float(B_kq_eV[(2, 0)].real * 1000.0),
            "B40": float(B_kq_eV[(4, 0)].real * 1000.0),
            "B60": float(B_kq_eV[(6, 0)].real * 1000.0),
            "B44": float(B_kq_eV[(4, 4)].real * 1000.0),
            "B64": float(B_kq_eV[(6, 4)].real * 1000.0),
            "B66": float(B_kq_eV[(6, 6)].real * 1000.0),
            "B22_re": float(B_kq_eV[(2, 2)].real * 1000.0),
            "B22_im": float(B_kq_eV[(2, 2)].imag * 1000.0),
            "B42_re": float(B_kq_eV[(4, 2)].real * 1000.0),
            "B42_im": float(B_kq_eV[(4, 2)].imag * 1000.0),
            "B62_re": float(B_kq_eV[(6, 2)].real * 1000.0),
            "B62_im": float(B_kq_eV[(6, 2)].imag * 1000.0),
        }

        # Open-core exchange field B_ex^OC (Tesla): H_KS = B_xc . sigma = 2 B_xc . S -> B_ex = B_xc_eV / mu_B
        j0_G = J_k_by_sp[sp][0]
        b_xc_eV = np.array([float(np.sum(b_flat[a] * phase * j0_G).real * RY_EV) for a in range(3)])
        b_ex_T = b_xc_eV / MUB_EV_T

        # Independent direct real-space integration check using Fourier series of V_eff on spherical shells
        rs_check_err_meV = None
        if verify_pw_matrix:
            r_rad, R_rad = radial_4f_by_species[sp]
            r_rad = np.asarray(r_rad, dtype=float)
            R_rad = np.asarray(R_rad, dtype=float)
            R_rad = R_rad / sqrt(float(simpson((r_rad ** 2) * (R_rad ** 2), x=r_rad)))
            # Evaluate on a 64-point Gauss-Legendre radial grid covering >99.999% of 4f norm
            r_cut = float(r_rad[min(len(r_rad) - 1, int(np.flatnonzero((r_rad * R_rad) ** 2 > 1e-10)[-1]) + 1)])
            xr, wr = np.polynomial.legendre.leggauss(48)
            rr = 0.5 * r_cut * (xr + 1.0)
            wrr = 0.5 * r_cut * wr
            R_sp = CubicSpline(r_rad, R_rad, bc_type="natural")(rr)
            w_rad = wrr * (rr ** 2) * (R_sp ** 2)
            # Reconstruct V_eff(R_I + r * u_hat) directly from filtered plane waves V(G)
            V_rs = np.zeros((7, 7), dtype=np.complex128)
            # Batch over radial shells to stay fast
            for ir_s, (rv, wv) in enumerate(zip(rr, w_rad)):
                if wv < 1e-14:
                    continue
                pts = rv * u_dirs  # (Nang, 3)
                # V(R_I + pts) = Re sum_G v0_ph(G) exp(i G . pts)
                val_ang = np.zeros(len(u_dirs), dtype=float)
                for g0_i in range(0, len(G_vecs), 4096):
                    gs = G_vecs[g0_i : g0_i + 4096]
                    vs = v0_ph[g0_i : g0_i + 4096]
                    val_ang += (np.exp(1j * (pts @ gs.T)) @ vs).real
                V_rs += (wv * RY_EV) * (Y3.conj().T @ ((w_ang * val_ang)[:, None] * Y3))
            V_rs = 0.5 * (V_rs + V_rs.conj().T)
            V_rs_tl = V_rs - (np.trace(V_rs) / 7.0) * np.eye(7)
            rs_check_err_meV = float(np.max(np.abs(V_rs_tl - V_cf_7x7)) * 1000.0)

        results.append(dict(
            site=int(s["site"]),
            label=s["label"],
            species=sp,
            frac=frac.tolist(),
            wybourne_meV=wyb_meV,
            V_cf_7x7_eV=V_cf_7x7,
            B_xc_open_core_eV=b_xc_eV.tolist(),
            B_ex_open_core_Tesla=b_ex_T.tolist(),
            B_ex_open_core_mag_Tesla=float(np.linalg.norm(b_ex_T)),
            rs_vs_fb_max_err_meV=rs_check_err_meV,
        ))
    return results


# =============================================================================
# 3. Exact 14-Orbital Relativistic 4f^n Multiplet CI Engine
# =============================================================================

def _fock_strings(n_orb: int, n_elec: int) -> list[int]:
    return [sum(1 << i for i in comb) for comb in combinations(range(n_orb), n_elec)]


def _fermion_sign(mask: int, orb: int) -> float:
    return -1.0 if ((mask & ((1 << orb) - 1)).bit_count() & 1) else 1.0


def build_4f_operators():
    ms = np.arange(-3, 4, dtype=float)
    Lz = np.diag(ms).astype(complex)
    Lp = np.zeros((7, 7), dtype=complex)
    for i, m in enumerate(ms[:-1]):
        Lp[i + 1, i] = sqrt(12.0 - m * (m + 1.0))
    Lm = Lp.conj().T
    Lx = 0.5 * (Lp + Lm)
    Ly = -0.5j * (Lp - Lm)
    I7, I2 = np.eye(7, dtype=complex), np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    L_ops = [np.kron(L, I2) for L in (Lx, Ly, Lz)]
    S_ops = [0.5 * np.kron(I7, s) for s in (sx, sy, sz)]
    LS = sum(L @ S for L, S in zip(L_ops, S_ops))
    return L_ops, S_ops, LS


def build_4f_coulomb_terms(F2: float, F4: float, F6: float):
    Fk = {2: F2, 4: F4, 6: F6}
    U = np.zeros((7, 7, 7, 7), dtype=float)
    for i1, m1 in enumerate(range(-3, 4)):
        for i2, m2 in enumerate(range(-3, 4)):
            for i3, m3 in enumerate(range(-3, 4)):
                m4 = m1 + m2 - m3
                if abs(m4) > 3:
                    continue
                U[i1, i2, i3, m4 + 3] = sum(
                    fk * gaunt_ck(3, m1, m3, k) * gaunt_ck(3, m4, m2, k) for k, fk in Fk.items()
                )
    terms = []
    for p in range(14):
        m1, s1 = p // 2, p % 2
        for q in range(p + 1, 14):
            m2, s2 = q // 2, q % 2
            for r in range(14):
                m3, s3 = r // 2, r % 2
                for s in range(r + 1, 14):
                    m4, s4 = s // 2, s % 2
                    vd = U[m1, m2, m3, m4] if (s1 == s3 and s2 == s4) else 0.0
                    ve = U[m1, m2, m4, m3] if (s1 == s4 and s2 == s3) else 0.0
                    amp = vd - ve
                    if abs(amp) > 1e-13:
                        terms.append((p, q, r, s, amp))
    return terms


def build_fock_1b(basis: list[int], h: np.ndarray) -> sparse.csr_matrix:
    imap = {b: i for i, b in enumerate(basis)}
    n = len(basis)
    nzi, nzj = np.nonzero(np.abs(h) > 1e-14)
    rows, cols, vals = [], [], []
    for col, mask in enumerate(basis):
        for i, j in zip(nzi, nzj):
            if not ((mask >> j) & 1):
                continue
            if i == j:
                rows.append(col); cols.append(col); vals.append(h[i, j])
            elif not ((mask >> i) & 1):
                s1 = _fermion_sign(mask, j)
                mid = mask ^ (1 << j)
                s2 = _fermion_sign(mid, i)
                row = imap.get(mid | (1 << i))
                if row is not None:
                    rows.append(row); cols.append(col); vals.append(s1 * s2 * h[i, j])
    return sparse.csr_matrix((np.asarray(vals, dtype=complex), (rows, cols)), shape=(n, n))


def build_fock_2b(basis: list[int], terms) -> sparse.csr_matrix:
    imap = {b: i for i, b in enumerate(basis)}
    n = len(basis)
    by_rs: dict[tuple[int, int], list] = {}
    for p, q, r, s, amp in terms:
        by_rs.setdefault((r, s), []).append((p, q, amp))
    rows, cols, vals = [], [], []
    for col, mask in enumerate(basis):
        occ = [o for o in range(14) if (mask >> o) & 1]
        for a in range(len(occ)):
            r = occ[a]
            for b in range(a + 1, len(occ)):
                s = occ[b]
                pqs = by_rs.get((r, s))
                if not pqs:
                    continue
                sr = _fermion_sign(mask, r)
                m1 = mask ^ (1 << r)
                ss = _fermion_sign(m1, s)
                m2 = m1 ^ (1 << s)
                srs = sr * ss
                for p, q, amp in pqs:
                    if ((m2 >> p) & 1) or ((m2 >> q) & 1):
                        continue
                    sq = _fermion_sign(m2, q)
                    m3 = m2 | (1 << q)
                    sp = _fermion_sign(m3, p)
                    row = imap.get(m3 | (1 << p))
                    if row is not None:
                        rows.append(row); cols.append(col); vals.append(srs * sq * sp * amp)
    H2 = sparse.csr_matrix((np.asarray(vals, dtype=complex), (rows, cols)), shape=(n, n))
    return 0.5 * (H2 + H2.conj().T)


class Multiplet4fIon:
    """Exact 14-spin-orbital 4f^n multiplet CI solver accepting any 7x7 Hermitian V_CF."""

    def __init__(self, name: str, n_elec: int, F2: float, F4: float, F6: float, zeta_4f: float, V_cf_7x7_eV: np.ndarray):
        self.name = name
        self.n_elec = int(n_elec)
        self.basis = _fock_strings(14, n_elec)
        self.dim = len(self.basis)
        L_ops, S_ops, LS = build_4f_operators()
        self.H_coul = build_fock_2b(self.basis, build_4f_coulomb_terms(F2, F4, F6))
        self.H_soc = build_fock_1b(self.basis, zeta_4f * LS)
        V7 = 0.5 * (np.asarray(V_cf_7x7_eV, dtype=complex) + np.asarray(V_cf_7x7_eV, dtype=complex).conj().T)
        self.H_cf = build_fock_1b(self.basis, np.kron(V7, np.eye(2, dtype=complex)))
        self.H_static = (self.H_coul + self.H_soc + self.H_cf).toarray()
        self.H_static = 0.5 * (self.H_static + self.H_static.conj().T)
        self.S_mb = [build_fock_1b(self.basis, S).toarray() for S in S_ops]
        self.L_mb = [build_fock_1b(self.basis, L).toarray() for L in L_ops]
        self.ex_ops = [2.0 * MUB_EV_T * S for S in self.S_mb]

    def free_ion_audit(self) -> dict[str, Any]:
        Hf = (self.H_coul + self.H_soc).toarray()
        Hf = 0.5 * (Hf + Hf.conj().T)
        ev, vec = eigh(Hf)
        rel = ev - ev[0]
        deg0 = int(np.sum(rel < 1e-7))
        v0 = vec[:, 0]
        S2 = sum(float(np.vdot(v0, S @ (S @ v0)).real) for S in self.S_mb)
        L2 = sum(float(np.vdot(v0, L @ (L @ v0)).real) for L in self.L_mb)
        J2 = sum(float(np.vdot(v0, (L + S) @ ((L + S) @ v0)).real) for L, S in zip(self.L_mb, self.S_mb))
        return dict(
            dim=self.dim,
            ground_J_deg=deg0,
            J_eff=0.5 * (-1.0 + sqrt(max(1.0 + 4.0 * J2, 0.0))),
            S_eff=0.5 * (-1.0 + sqrt(max(1.0 + 4.0 * S2, 0.0))),
            L_eff=0.5 * (-1.0 + sqrt(max(1.0 + 4.0 * L2, 0.0))),
            first_excited_J_gap_eV=float(rel[deg0]),
        )

    def reduced_subspaces(self, n_keep: int = 64):
        Hf = (self.H_coul + self.H_soc).toarray()
        Hf = 0.5 * (Hf + Hf.conj().T)
        ev, vec = eigh(Hf)
        cut = min(self.dim, n_keep)
        while cut < self.dim and (ev[cut] - ev[cut - 1]) < 1e-4:
            cut += 1
        deg0 = int(np.sum((ev - ev[0]) < 1e-7))
        return vec[:, :cut], vec[:, :deg0]

    def free_energy_eV(self, B_vec_T: np.ndarray, temps_K: list[float], U_proj: np.ndarray | None = None) -> dict[float, float]:
        H = self.H_static + B_vec_T[0] * self.ex_ops[0] + B_vec_T[1] * self.ex_ops[1] + B_vec_T[2] * self.ex_ops[2]
        if U_proj is not None:
            H = U_proj.conj().T @ H @ U_proj
        ev = eigh(0.5 * (H + H.conj().T), eigvals_only=True)
        e0 = float(ev[0])
        out = {}
        for T in temps_K:
            if T <= 1e-6:
                out[float(T)] = e0
            else:
                kt = KB_EV * T
                out[float(T)] = e0 - kt * float(np.log(np.sum(np.exp(-(ev - e0) / kt))))
        return out


# Standard free-ion Slater & SOC parameters (eV) from Carnall / Wybourne / Richter
ION_PRESETS = {
    "Sm3+": dict(n_elec=5, F2=10.02, F4=7.03, F6=5.06, zeta_4f=0.145, T_C=1000.0),
    "Nd3+": dict(n_elec=3, F2=9.05, F4=6.37, F6=4.58, zeta_4f=0.109, T_C=585.0),
}


def compute_multisite_anisotropy(
    site_results: list[dict[str, Any]],
    ion_name: str,
    vol_bohr3_per_fu: float,
    n_re_per_fu: int,
    *,
    B_ex_0_T: float | None = None,
    K1_3d_per_fu_meV: float = 0.0,
    temps_K: list[float] = (10, 40, 80, 110, 135, 160, 200, 300, 450),
    phi_deg: float = 0.0,
    n_angles: int = 19,
    n_keep: int = 64,
) -> dict[str, Any]:
    p = ION_PRESETS[ion_name]
    b_ex_use = float(B_ex_0_T) if B_ex_0_T is not None else float(np.mean([s["B_ex_open_core_mag_Tesla"] for s in site_results]))
    ions = [Multiplet4fIon(s["label"], p["n_elec"], p["F2"], p["F4"], p["F6"], p["zeta_4f"], s["V_cf_7x7_eV"]) for s in site_results]
    subs = [ion.reduced_subspaces(n_keep=n_keep) for ion in ions]
    u_jm = [s[0] for s in subs]
    u_j0 = [s[1] for s in subs]
    n_fu = len(ions) / float(n_re_per_fu)
    meV_to_MJm3 = (1.0e-3 * EV_TO_J) / (vol_bohr3_per_fu * (BOHR_TO_M ** 3)) * 1.0e-6

    def m3d(T: float) -> float:
        tau = min(max(T / p["T_C"], 0.0), 0.999)
        return float((1.0 - 0.35 * (tau ** 1.5) - 0.65 * (tau ** 2.5)) ** (1.0 / 3.0))

    phi = np.deg2rad(phi_deg)
    thetas = np.linspace(0.0, 0.5 * pi, n_angles)
    dth = np.deg2rad(0.5)
    rows = []
    for T in temps_K:
        mf = m3d(T)
        B_T = b_ex_use * mf
        k1_3d_T = float(K1_3d_per_fu_meV) * (mf ** 3)
        F_th = np.zeros(len(thetas))
        F_j0 = np.zeros(len(thetas))
        for it, th in enumerate(thetas):
            Bv = np.array([B_T * np.sin(th) * np.cos(phi), B_T * np.sin(th) * np.sin(phi), B_T * np.cos(th)])
            F_th[it] = sum(ion.free_energy_eV(Bv, [T], U_proj=uj)[float(T)] for ion, uj in zip(ions, u_jm)) / n_fu
            F_j0[it] = sum(ion.free_energy_eV(Bv, [T], U_proj=u0)[float(T)] for ion, u0 in zip(ions, u_j0)) / n_fu
        dF_4f = (F_th - F_th[0]) * 1000.0
        dF_tot = dF_4f + k1_3d_T * (np.sin(thetas) ** 2)
        fp = sum(ion.free_energy_eV(np.array([B_T * np.sin(dth) * np.cos(phi), B_T * np.sin(dth) * np.sin(phi), B_T * np.cos(dth)]), [T], U_proj=uj)[float(T)] for ion, uj in zip(ions, u_jm)) / n_fu
        fm = sum(ion.free_energy_eV(np.array([-B_T * np.sin(dth) * np.cos(phi), -B_T * np.sin(dth) * np.sin(phi), B_T * np.cos(dth)]), [T], U_proj=uj)[float(T)] for ion, uj in zip(ions, u_jm)) / n_fu
        K1_4f = 0.5 * ((fp + fm - 2.0 * F_th[0]) / (dth ** 2)) * 1000.0
        K1_tot = K1_4f + k1_3d_T
        s2 = np.sin(thetas) ** 2
        c_tot, *_ = np.linalg.lstsq(np.column_stack([s2, s2 ** 2, s2 ** 3]), dF_tot, rcond=None)
        rows.append(dict(
            T_K=float(T),
            m_3d=mf,
            B_ex_T=B_T,
            K1_3d_meV=k1_3d_T,
            K1_4f_meV=float(K1_4f),
            K1_total_meV=float(K1_tot),
            K1_total_MJm3=float(K1_tot * meV_to_MJm3),
            K2_total_meV=float(c_tot[1]),
            MAE_total_meV=float(dF_tot[-1]),
            MAE_total_MJm3=float(dF_tot[-1] * meV_to_MJm3),
            single_J_MAE_4f_meV=float((F_j0[-1] - F_j0[0]) * 1000.0),
            theta_eq_deg=float(np.degrees(thetas[int(np.argmin(dF_tot))])),
        ))
    T_sr = None
    for r1, r2 in zip(rows[:-1], rows[1:]):
        if r1["K1_total_meV"] < 0.0 and r2["K1_total_meV"] > 0.0:
            t1, t2 = r1["T_K"], r2["T_K"]
            k1, k2 = r1["K1_total_meV"], r2["K1_total_meV"]
            T_sr = float(t1 - k1 * (t2 - t1) / (k2 - k1))
            break
    return dict(
        ion=ion_name,
        free_ion_audit=ions[0].free_ion_audit(),
        B_ex_0_T=b_ex_use,
        K1_3d_per_fu_meV=float(K1_3d_per_fu_meV),
        meV_to_MJm3=meV_to_MJm3,
        T_SR_K=T_sr,
        curve=rows,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta_json", type=Path, help="QE open-core export metadata JSON")
    ap.add_argument("--ion", required=True, choices=list(ION_PRESETS.keys()))
    ap.add_argument("--n-re-per-fu", type=int, default=1)
    ap.add_argument("--b-ex-t", type=float, default=0.0, help="Override B_ex(0K) in Tesla (0 = use ab initio B_ex^OC)")
    ap.add_argument("--k1-3d-mev", type=float, default=0.0, help="3d sublattice K1 per f.u. in meV (from QE K1 DFPT)")
    ap.add_argument("--phi-deg", type=float, default=0.0)
    ap.add_argument("--skip-rs-check", action="store_true", help="Skip slow real-space quadrature cross-check")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data = load_qe_opencore_export(args.meta_json)
    radial = {
        sp: (np.asarray(d["r_bohr"], dtype=float), np.asarray(d["R_4f"], dtype=float))
        for sp, d in data["radial_4f"].items()
    }
    sites = extract_crystal_and_exchange_fields(
        data["cell_bohr"], data["v_grid"], data["re_sites"], radial,
        ecutrho_ry=data.get("ecutrho_ry"), verify_pw_matrix=(not args.skip_rs_check),
    )
    vol = abs(float(np.linalg.det(data["cell_bohr"])))
    n_fu = len(sites) / float(args.n_re_per_fu)
    ci = compute_multisite_anisotropy(
        sites, args.ion, vol / n_fu, args.n_re_per_fu,
        B_ex_0_T=(args.b_ex_t if args.b_ex_t > 0 else None),
        K1_3d_per_fu_meV=args.k1_3d_mev, phi_deg=args.phi_deg,
    )
    out_obj = dict(
        meta_source=str(args.meta_json),
        sites=[{k: v for k, v in s.items() if k != "V_cf_7x7_eV"} for s in sites],
        ci=ci,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"Wrote open-core 4f CI report -> {args.out}")
    for s in sites:
        w = s["wybourne_meV"]
        rs_s = f"{s['rs_vs_fb_max_err_meV']:.4f} meV" if s["rs_vs_fb_max_err_meV"] is not None else "skipped"
        print(
            f"  {s['label']}: B20={w['B20']:+.2f} B40={w['B40']:+.2f} B60={w['B60']:+.2f} "
            f"B22_re={w['B22_re']:+.2f} meV | B_ex^OC={s['B_ex_open_core_mag_Tesla']:.2f} T | "
            f"rs_vs_fb={rs_s}"
        )
    c300 = [r for r in ci["curve"] if abs(r["T_K"] - 300.0) < 1e-3]
    if c300:
        r = c300[0]
        print(f"  300 K: K1={r['K1_total_meV']:+.3f} meV/f.u. ({r['K1_total_MJm3']:+.2f} MJ/m^3), T_SR={ci['T_SR_K']}")


if __name__ == "__main__":
    main()
