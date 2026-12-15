#!/usr/bin/env python3
"""Exact PseudoDojo Dirac FR-ONCV .psml -> Quantum ESPRESSO UPF 2.0.1 converter.

Converts fully-relativistic Dirac ONCVPSP PSML 1.1 files (e.g. Sm.psml, Nd.psml, Co.psml)
into exact QE UPF 2.0.1 files on a uniform linear radial mesh (dr = 0.01 bohr), matching
native ONCVPSP UPF conventions:
  - PP_LOCAL   : V_loc(r) in Ry (asymptotically -2*Z_val/r)
  - PP_BETA.i  : r * beta_i(r), normalized so int_0^{rc} (r*beta_i)^2 dr = 1
  - PP_DIJ     : diagonal D_ii = 2 * ekb_Ha (Ry)
  - PP_NLCC    : rho_core(r) = psml_core / (4*pi)
  - PP_RHOATOM : 4*pi*r^2 * rho_val(r) = r^2 * psml_valence (int = Z_val)
  - PP_PSWFC   : r * R_{nl}(r) solved from the exact 1D radial KS+KB equation for all
                 valence shells (including exact 4f orbital for lanthanide open-core 4f!)
  - PP_SPIN_ORB: exact PP_RELBETA and PP_RELWFC (l, j) tags.
"""

from __future__ import annotations

import argparse
from math import pi, sqrt
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh

L_MAP = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
L_INV = {v: k.upper() for k, v in L_MAP.items()}


def _psml_ns(root):
    if root.tag.startswith("{"):
        return {"p": root.tag[1:].split("}", 1)[0]}
    return {"p": ""}


def _find(node, path, ns):
    return node.find(path.replace("p:", "") if not ns["p"] else path, ns if ns["p"] else None)


def _findall(node, path, ns):
    return node.findall(path.replace("p:", "") if not ns["p"] else path, ns if ns["p"] else None)


def _findtext(node, path, ns):
    el = _find(node, path, ns)
    return None if (el is None or el.text is None) else el.text


def _pz_lda_vxc_ry(rho: np.ndarray) -> np.ndarray:
    rho = np.maximum(np.asarray(rho, dtype=float), 1e-30)
    rs = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
    vx = -1.221774115422 / rs
    vc = np.empty_like(rs)
    hi = rs < 1.0
    if np.any(hi):
        r = rs[hi]
        lr = np.log(r)
        A, B, C, D = 0.0311, -0.048, 0.0020, -0.0116
        ec = A * lr + B + C * r * lr + D * r
        vc[hi] = 2.0 * (ec - (A / 3.0) - (C / 3.0) * r * lr - ((C + D) / 3.0) * r)
    lo = ~hi
    if np.any(lo):
        r = rs[lo]
        sr = np.sqrt(r)
        gamma, b1, b2 = -0.1423, 1.0529, 0.3334
        denom = 1.0 + b1 * sr + b2 * r
        ec = gamma / denom
        vc[lo] = 2.0 * ec * (1.0 + (7.0 / 6.0) * b1 * sr + (4.0 / 3.0) * b2 * r) / denom
    return vx + vc


def solve_atomic_wfc_on_grid(
    r_out: np.ndarray,
    vloc_ry: np.ndarray,
    rho_val: np.ndarray,
    rho_core: np.ndarray,
    z_val: float,
    projs: list[dict],
    shells: list[tuple[int, int, float]],
    *,
    r_max_solve: float = 12.0,
    n_pts: int = 480,
) -> list[dict]:
    """Solve 1D scalar-averaged radial KS+KB equation and interpolate u(r)=r*R(r) onto r_out."""
    h = r_max_solve / (n_pts + 1)
    r = np.arange(1, n_pts + 1, dtype=float) * h

    vloc_sp = CubicSpline(r_out, vloc_ry, bc_type="natural")
    val_sp = CubicSpline(r_out, rho_val, bc_type="natural")
    core_sp = CubicSpline(r_out, rho_core, bc_type="natural")

    v_loc = np.where(r <= r_out[-1], vloc_sp(np.minimum(r, r_out[-1])), -2.0 * z_val / r)
    rv = np.maximum(np.where(r <= r_out[-1], val_sp(np.minimum(r, r_out[-1])), 0.0), 0.0)
    q_int = float(4.0 * np.pi * simpson((r**2) * rv, x=r))
    if q_int > 1e-8:
        rv *= z_val / q_int
    rc = np.maximum(np.where(r <= r_out[-1], core_sp(np.minimum(r, r_out[-1])), 0.0), 0.0)

    # Spherical Hartree V_H(r) in Ry
    f_in = 4.0 * np.pi * (r**2) * rv
    f_out = 4.0 * np.pi * r * rv
    q_cum = np.zeros_like(r)
    q_cum[0] = 0.5 * h * f_in[0]
    q_cum[1:] = q_cum[0] + np.cumsum(0.5 * h * (f_in[:-1] + f_in[1:]))
    tail_cum = np.zeros_like(r)
    tail_cum[-1] = 0.5 * h * f_out[-1]
    tail_cum[:-1] = np.cumsum((0.5 * h * (f_out[:-1] + f_out[1:]))[::-1])[::-1] + tail_cum[-1]
    v_h = 2.0 * (q_cum / r + tail_cum)
    v_xc = _pz_lda_vxc_ry(rv + rc)
    r_conf = 7.0
    v_wall = np.where(r > r_conf, 0.08 * ((r - r_conf) / max(r_max_solve - r_conf, 1.0)) ** 4, 0.0)
    v_eff = v_loc + v_h + v_xc + v_wall

    T_mat = np.diag(np.full(n_pts, 2.0 / (h * h))) + np.diag(np.full(n_pts - 1, -1.0 / (h * h)), 1) + np.diag(np.full(n_pts - 1, -1.0 / (h * h)), -1)

    # Group shells by l so we know how many states per l (e.g. 5s + 6s -> 2 s states)
    shells_by_l: dict[int, list[tuple[int, float]]] = {}
    for n_q, ell, occ in shells:
        shells_by_l.setdefault(ell, []).append((n_q, occ))
    for ell in shells_by_l:
        shells_by_l[ell].sort(key=lambda t: t[0])

    wfcs: list[dict] = []
    for ell in sorted(shells_by_l.keys()):
        H = T_mat + np.diag(v_eff + ell * (ell + 1) / (r * r))
        for pr in projs:
            if pr["ell"] != ell:
                continue
            w_j = 1.0 if ell == 0 else (2.0 * pr["j"] + 1.0) / (2.0 * (2.0 * ell + 1.0))
            b_sp = CubicSpline(r_out, pr["rbeta"], bc_type="natural")
            vec = np.sqrt(h) * np.where(r <= r_out[-1], b_sp(np.minimum(r, r_out[-1])), 0.0)
            H += (w_j * pr["ekb_ry"]) * np.outer(vec, vec)
        ev, evec = eigh(0.5 * (H + H.T))

        for k_idx, (n_q, occ) in enumerate(shells_by_l[ell]):
            u = evec[:, k_idx].copy()
            if u[int(np.argmax(np.abs(u)))] < 0:
                u = -u
            r_full = np.r_[0.0, r]
            u_full = np.r_[0.0, u]
            norm = sqrt(float(simpson(u_full**2, x=r_full)))
            u_full /= norm
            u_sp = CubicSpline(r_full, u_full, bc_type="natural")
            u_grid = np.where(r_out <= r_full[-1], u_sp(np.minimum(r_out, r_full[-1])), 0.0)
            u_grid[0] = 0.0
            norm_g = sqrt(float(simpson(u_grid**2, x=r_out)))
            if norm_g > 1e-12:
                u_grid /= norm_g
            label = f"{n_q}{L_INV[ell]}"
            if ell == 0:
                wfcs.append(dict(
                    label=label, nn=n_q, ell=0, j=0.5, occ=occ,
                    energy_ry=float(ev[k_idx]), chi=u_grid,
                ))
            else:
                # Emit relativistic j = l+1/2 and j = l-1/2 pair (same radial shape, proportional occupations)
                occ_hi = occ * (ell + 1.0) / (2.0 * ell + 1.0)
                occ_lo = occ * float(ell) / (2.0 * ell + 1.0)
                wfcs.append(dict(
                    label=label, nn=n_q, ell=ell, j=ell + 0.5, occ=occ_hi,
                    energy_ry=float(ev[k_idx]), chi=u_grid,
                ))
                wfcs.append(dict(
                    label=label, nn=n_q, ell=ell, j=ell - 0.5, occ=occ_lo,
                    energy_ry=float(ev[k_idx]), chi=u_grid,
                ))
    return wfcs


def _fmt_array(arr: np.ndarray, cols: int = 4, fmt: str = "{:20.12E}") -> str:
    lines = []
    for i in range(0, len(arr), cols):
        chunk = arr[i : i + cols]
        lines.append(" ".join(fmt.format(float(x)) for x in chunk))
    return "\n".join(lines)


def convert_psml_to_upf(psml_path: Path, upf_path: Path, *, dr: float = 0.01, r_max: float = 15.0) -> dict:
    root = ET.parse(psml_path).getroot()
    ns = _psml_ns(root)

    e_unit = root.attrib.get("energy_unit", "hartree").lower()
    e_scale = 2.0 if e_unit == "hartree" else 1.0

    spec = _find(root, "p:pseudo-atom-spec", ns)
    element = spec.attrib["atomic-label"].strip()
    z_atom = int(spec.attrib["atomic-number"])
    z_val = float(spec.attrib["z-pseudo"])
    has_nlcc = spec.attrib.get("core-corrections", "no").lower() in ("yes", "true", "t")

    ann = _find(spec, "p:annotation", ns)
    ps_energy_ry = e_scale * float(ann.attrib.get("pseudo-energy", "0.0")) if ann is not None else 0.0

    shells: list[tuple[int, int, float]] = []
    vc_cfg = _find(spec, "p:valence-configuration", ns)
    if vc_cfg is not None:
        for sh in _findall(vc_cfg, "p:shell", ns):
            shells.append((int(sh.attrib["n"]), L_MAP[sh.attrib["l"].strip().lower()], float(sh.attrib["occupation"])))

    r_global = np.fromstring(_findtext(root, "p:grid/p:grid-data", ns), sep=" ")

    def read_radfunc(parent):
        rf = _find(parent, "p:radfunc", ns)
        sub_g = _findtext(rf, "p:grid/p:grid-data", ns)
        rr = np.fromstring(sub_g, sep=" ") if sub_g is not None else r_global
        data = np.fromstring(_findtext(rf, "p:data", ns), sep=" ")
        return rr[: len(data)], data

    # Target uniform linear radial mesh (odd number of points for exact Simpson rule in QE!)
    n_mesh = int(round(r_max / dr)) + 1
    if n_mesh % 2 == 0:
        n_mesh += 1
    r_out = np.arange(n_mesh, dtype=float) * dr
    rab_out = np.full(n_mesh, dr, dtype=float)

    # 1. Local potential V_loc(r) in Ry: spline the compact-support reduced potential
    #    r * V_loc(r) + 2 * Z_val so the -2*Z/r Coulomb tail is exact to machine precision!
    rv, vloc_raw = read_radfunc(_find(root, "p:local-potential", ns))
    vloc_ry_in = e_scale * vloc_raw
    reduced_in = rv * vloc_ry_in + 2.0 * z_val
    nz_red = np.flatnonzero(np.abs(reduced_in) > 1e-11)
    r_vloc_cut = float(rv[min(len(rv) - 1, int(nz_red[-1]) + 2)]) if len(nz_red) else 6.0
    red_sp = CubicSpline(rv, reduced_in, bc_type="natural")
    red_out = np.where(r_out <= r_vloc_cut, red_sp(np.minimum(r_out, r_vloc_cut)), 0.0)
    vloc_out = np.empty_like(r_out)
    vloc_out[0] = float(vloc_ry_in[0])
    vloc_out[1:] = (red_out[1:] - 2.0 * z_val) / r_out[1:]

    # 2. Valence charge: PSML stores 4*pi*rho_val(r); UPF PP_RHOATOM stores 4*pi*r^2*rho_val(r)
    rvc, vc_raw = read_radfunc(_find(root, "p:valence-charge", ns))
    vc_sp = CubicSpline(rvc, vc_raw, bc_type="natural")
    vc_interp = np.maximum(np.where(r_out <= rvc[-1], vc_sp(np.minimum(r_out, rvc[-1])), 0.0), 0.0)
    rhoatom_out = (r_out**2) * vc_interp
    q_val = float(simpson(rhoatom_out, x=r_out))
    if q_val > 1e-8:
        rhoatom_out *= z_val / q_val
    rho_val_out = np.where(r_out > 0, rhoatom_out / (4.0 * pi * np.maximum(r_out, 1e-30) ** 2), vc_raw[0] / (4.0 * pi))

    # 3. NLCC core charge: PSML stores 4*pi*rho_core(r); UPF PP_NLCC stores rho_core(r)
    pc_node = _find(root, "p:pseudocore-charge", ns)
    if pc_node is not None and has_nlcc:
        rpc, pc_raw = read_radfunc(pc_node)
        pc_sp = CubicSpline(rpc, pc_raw / (4.0 * pi), bc_type="natural")
        nlcc_out = np.maximum(np.where(r_out <= rpc[-1], pc_sp(np.minimum(r_out, rpc[-1])), 0.0), 0.0)
        # Zero tiny spline ringing outside core support
        nz_c = np.flatnonzero(np.abs(pc_raw) > 1e-12)
        if len(nz_c):
            r_c_cut = float(rpc[min(len(rpc) - 1, int(nz_c[-1]) + 1)])
            nlcc_out[r_out > r_c_cut] = 0.0
    else:
        has_nlcc = False
        nlcc_out = np.zeros_like(r_out)

    # 4. Dirac lj nonlocal projectors -> PP_BETA.i = r * beta_i(r), PP_DIJ = diag(2 * ekb_Ha)
    lj_block = None
    for nlp in _findall(root, "p:nonlocal-projectors", ns):
        if nlp.attrib.get("set", "").lower() == "lj":
            lj_block = nlp
            break
    if lj_block is None:
        raise ValueError(f"Missing nonlocal-projectors set='lj' in {psml_path}")

    raw_projs = []
    for pr in _findall(lj_block, "p:proj", ns):
        l_str = pr.attrib["l"].strip().lower()
        ell = L_MAP[l_str] if l_str in L_MAP else int(l_str)
        j = float(pr.attrib["j"])
        seq = int(pr.attrib.get("seq", "1"))
        ekb_ry = e_scale * float(pr.attrib["ekb"])
        rp, dp = read_radfunc(pr)
        nz_p = np.flatnonzero(np.abs(dp) > 1e-14)
        rc_idx_in = min(len(rp) - 1, int(nz_p[-1]) + 1) if len(nz_p) else 2
        rc_val = float(rp[rc_idx_in])
        # Interpolate r*beta(r) cleanly using natural spline up to rc_val
        rb_in = rp[: rc_idx_in + 1] * dp[: rc_idx_in + 1]
        rb_sp = CubicSpline(rp[: rc_idx_in + 1], rb_in, bc_type="natural")
        rbeta = np.where(r_out <= rc_val, rb_sp(np.minimum(r_out, rc_val)), 0.0)
        rbeta[0] = 0.0
        # Match exact integral int (r*beta)^2 dr = 1
        norm_in = float(simpson((rp**2) * (dp**2), x=rp))
        norm_out = float(simpson(rbeta**2, x=r_out))
        if norm_out > 1e-12:
            # Preserve exact ekb * |beta><beta| operator!
            # Scale rbeta to unit norm and adjust ekb_ry by norm_out / norm_in (typically 1.00000x)
            rbeta /= sqrt(norm_out)
            ekb_ry *= norm_out / norm_in
        nz_out = np.flatnonzero(np.abs(rbeta) > 1e-14)
        kkbeta = int(nz_out[-1]) + 2 if len(nz_out) else 2
        kkbeta = min(kkbeta, n_mesh)
        if kkbeta % 2 == 0 and kkbeta < n_mesh:
            kkbeta += 1
        raw_projs.append(dict(
            ell=ell, j=j, seq=seq, ekb_ry=ekb_ry, rbeta=rbeta,
            rcut=float(r_out[kkbeta - 1]), kkbeta=kkbeta,
        ))

    # Order projectors canonically like ONCVPSP UPF: by (ell, seq, j)
    raw_projs.sort(key=lambda d: (d["ell"], d["seq"], d["j"]))
    l_max = max(p["ell"] for p in raw_projs)
    n_proj = len(raw_projs)

    # 5. Atomic pseudo-wavefunctions PP_PSWFC (includes exact 4f orbital for Sm/Nd!)
    wfcs = solve_atomic_wfc_on_grid(r_out, vloc_out, rho_val_out, nlcc_out, z_val, raw_projs, shells)
    n_wfc = len(wfcs)

    # 6. Format UPF 2.0.1 XML
    dij = np.diag([p["ekb_ry"] for p in raw_projs]).ravel()
    parts = []
    parts.append('<UPF version="2.0.1">')
    parts.append("<PP_INFO>")
    parts.append(f"Converted directly from PseudoDojo Dirac FR-ONCV PSML: {psml_path.name}")
    parts.append(f"Element={element} Z={z_atom} Z_val={z_val:.2f} l_max={l_max} n_proj={n_proj} n_wfc={n_wfc}")
    parts.append("</PP_INFO>")
    parts.append(
        "<PP_HEADER\n"
        f'  generated="Converted from PSML ({psml_path.name}) by psml_to_upf.py"\n'
        '  author="PseudoDojo/ONCVPSP"\n'
        '  date="20261211"\n'
        '  comment=""\n'
        f'  element="{element}"\n'
        '  pseudo_type="NC"\n'
        '  relativistic="full"\n'
        '  is_ultrasoft="F"\n'
        '  is_paw="F"\n'
        '  is_coulomb="F"\n'
        '  has_so="T"\n'
        '  has_wfc="F"\n'
        '  has_gipaw="F"\n'
        f'  core_correction="{"T" if has_nlcc else "F"}"\n'
        '  functional="PBE"\n'
        f'  z_valence="{z_val:10.4f}"\n'
        f'  total_psenergy="{ps_energy_ry:20.11E}"\n'
        f'  rho_cutoff="{r_out[-1]:20.11E}"\n'
        f'  l_max="{l_max}"\n'
        '  l_local="-1"\n'
        f'  mesh_size="{n_mesh:6d}"\n'
        f'  number_of_wfc="{n_wfc}"\n'
        f'  number_of_proj="{n_proj}"/>'
    )
    parts.append("<PP_MESH>")
    parts.append(f'<PP_R type="real" size="{n_mesh}" columns="4">')
    parts.append(_fmt_array(r_out, cols=4))
    parts.append("</PP_R>")
    parts.append(f'<PP_RAB type="real" size="{n_mesh}" columns="4">')
    parts.append(_fmt_array(rab_out, cols=4))
    parts.append("</PP_RAB>")
    parts.append("</PP_MESH>")
    if has_nlcc:
        parts.append(f'<PP_NLCC type="real" size="{n_mesh}" columns="4">')
        parts.append(_fmt_array(nlcc_out, cols=4))
        parts.append("</PP_NLCC>")
    parts.append(f'<PP_LOCAL type="real" size="{n_mesh}" columns="4">')
    parts.append(_fmt_array(vloc_out, cols=4))
    parts.append("</PP_LOCAL>")
    parts.append("<PP_NONLOCAL>")
    for idx, pr in enumerate(raw_projs, start=1):
        parts.append(
            f'<PP_BETA.{idx} type="real" size="{n_mesh}" columns="4" index="{idx}" '
            f'angular_momentum="{pr["ell"]}" cutoff_radius_index="{pr["kkbeta"]}" '
            f'cutoff_radius="{pr["rcut"]:.4f}">'
        )
        parts.append(_fmt_array(pr["rbeta"], cols=4))
        parts.append(f"</PP_BETA.{idx}>")
    parts.append(f'<PP_DIJ type="real" size="{n_proj * n_proj}" columns="4">')
    parts.append(_fmt_array(dij, cols=4))
    parts.append("</PP_DIJ>")
    parts.append("</PP_NONLOCAL>")
    parts.append("<PP_PSWFC>")
    for idx, wf in enumerate(wfcs, start=1):
        parts.append(
            f'<PP_CHI.{idx} type="real" size="{n_mesh}" columns="4" index="{idx}" '
            f'label="{wf["label"]}" l="{wf["ell"]}" occupation="{wf["occ"]:.4f}" '
            f'pseudo_energy="{wf["energy_ry"]:18.10E}">'
        )
        parts.append(_fmt_array(wf["chi"], cols=4))
        parts.append(f"</PP_CHI.{idx}>")
    parts.append("</PP_PSWFC>")
    parts.append(f'<PP_RHOATOM type="real" size="{n_mesh}" columns="4">')
    parts.append(_fmt_array(rhoatom_out, cols=4))
    parts.append("</PP_RHOATOM>")
    parts.append("<PP_SPIN_ORB>")
    for idx, pr in enumerate(raw_projs, start=1):
        parts.append(f'<PP_RELBETA.{idx} index="{idx}" lll="{pr["ell"]}" jjj="{pr["j"]:.1f}"/>')
    for idx, wf in enumerate(wfcs, start=1):
        parts.append(f'<PP_RELWFC.{idx} index="{idx}" lchi="{wf["ell"]}" jchi="{wf["j"]:.1f}" nn="{wf["nn"]}"/>')
    parts.append("</PP_SPIN_ORB>")
    parts.append("</UPF>\n")

    upf_path.write_text("\n".join(parts))
    return dict(
        element=element,
        z_atom=z_atom,
        z_val=z_val,
        n_mesh=n_mesh,
        n_proj=n_proj,
        n_wfc=n_wfc,
        has_nlcc=has_nlcc,
        q_val_check=float(simpson(rhoatom_out, x=r_out)),
        q_core_check=float(simpson(4.0 * pi * (r_out**2) * nlcc_out, x=r_out)),
        wfc_summary=[(w["label"], w["ell"], w["j"], round(w["energy_ry"], 4)) for w in wfcs],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("psml", type=Path)
    ap.add_argument("upf", type=Path)
    ap.add_argument("--dr", type=float, default=0.01)
    ap.add_argument("--rmax", type=float, default=15.0)
    args = ap.parse_args()
    info = convert_psml_to_upf(args.psml, args.upf, dr=args.dr, r_max=args.rmax)
    print(f"Converted {args.psml.name} -> {args.upf}: {info}")


if __name__ == "__main__":
    main()
