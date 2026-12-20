"""Physics-based GPU VRAM & compute-cost estimator for QE inputs.

Analogous to TorchSim's memory scaling estimation, but specialized for plane-wave
DFT: estimates plane-wave basis size, FFT grid dimensions, band subspace, k-point
count, EXX pair-density buffers, and noncollinear/SOC spinor doubling directly
from the QE input deck so the batcher packs GPUs tightly without OOMs.
"""

from __future__ import annotations

import math
import re

from vyvanse_sim.types import DFTSystem, ResourceEstimate

_FLOAT_RE = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[dDeE][+-]?\d+)?"


def _parse_float(text: str, key: str, default: float) -> float:
    m = re.search(rf"\b{key}\s*=\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if not m:
        return default
    return float(m.group(1).replace("d", "e").replace("D", "e"))


def _parse_int(text: str, key: str, default: int) -> int:
    m = re.search(rf"\b{key}\s*=\s*(\d+)", text, re.IGNORECASE)
    return int(m.group(1)) if m else default


def _parse_bool(text: str, key: str, default: bool = False) -> bool:
    m = re.search(rf"\b{key}\s*=\s*\.(true|false)\.", text, re.IGNORECASE)
    if not m:
        return default
    return m.group(1).lower() == "true"


def _parse_kmesh(text: str) -> tuple[int, int, int]:
    m = re.search(
        r"K_POINTS\s+(?:\{?\s*automatic\s*\}?)\s*\n\s*(\d+)\s+(\d+)\s+(\d+)",
        text,
        re.IGNORECASE,
    )
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    if re.search(r"K_POINTS\s+(?:\{?\s*gamma\s*\}?)", text, re.IGNORECASE):
        return (1, 1, 1)
    return (2, 2, 2)


def _estimate_cell_volume_bohr3(text: str, nat: int) -> float:
    ibrav = _parse_int(text, "ibrav", 0)
    celldm1 = _parse_float(text, r"celldm\(1\)", 0.0)
    if celldm1 <= 0.0:
        a_ang = _parse_float(text, "A", 0.0)
        if a_ang > 0.0:
            celldm1 = a_ang * 1.8897261246257702

    if ibrav == 2 and celldm1 > 0.0:
        return 0.25 * celldm1**3
    if ibrav == 3 and celldm1 > 0.0:
        return 0.5 * celldm1**3
    if ibrav == 1 and celldm1 > 0.0:
        return celldm1**3
    if ibrav == 4 and celldm1 > 0.0:
        c_over_a = _parse_float(text, r"celldm\(3\)", 1.633)
        return (math.sqrt(3.0) / 2.0) * (celldm1**3) * c_over_a

    m_cell = re.search(
        r"CELL_PARAMETERS\s*(?:\{?\s*(\w+)\s*\}?)?\s*\n"
        rf"\s*({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*\n"
        rf"\s*({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*\n"
        rf"\s*({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})",
        text,
        re.IGNORECASE,
    )
    if m_cell:
        unit = (m_cell.group(1) or "bohr").lower()
        vals = [float(m_cell.group(i).replace("d", "e").replace("D", "e")) for i in range(2, 11)]
        scale = 1.8897261246257702 if "ang" in unit else (celldm1 if "alat" in unit and celldm1 > 0 else 1.0)
        a1 = [v * scale for v in vals[0:3]]
        a2 = [v * scale for v in vals[3:6]]
        a3 = [v * scale for v in vals[6:9]]
        det = (
            a1[0] * (a2[1] * a3[2] - a2[2] * a3[1])
            - a1[1] * (a2[0] * a3[2] - a2[2] * a3[0])
            + a1[2] * (a2[0] * a3[1] - a2[1] * a3[0])
        )
        if abs(det) > 1.0:
            return abs(det)
    return max(nat, 1) * 110.0


def estimate_resources(system: DFTSystem, *, multi_slots: int = 1) -> ResourceEstimate:
    """Estimate GPU VRAM (MiB) and relative wall-clock cost from a QE input deck."""
    text = system.input_text
    if system.program == "ph":
        is_gamma = bool(re.search(r"epsil\s*=\s*\.true\.", text, re.IGNORECASE))
        vram = system.estimated_vram_mb or (2400 if is_gamma else 3800)
        cost = system.estimated_cost or (4.0 if is_gamma else 6.0)
        return ResourceEstimate(
            estimated_vram_mb=vram,
            estimated_cost=cost,
            compute_slots=1,
            nat=2,
            ecutwfc=30.0,
            ecutrho=240.0,
            nk_est=10,
            nbnd_est=8,
            noncolin=False,
            is_hybrid=False,
            is_phonon=True,
        )

    nat = _parse_int(text, "nat", 2)
    ecutwfc = _parse_float(text, "ecutwfc", 50.0)
    ecutrho = _parse_float(text, "ecutrho", 4.0 * ecutwfc)
    noncolin = _parse_bool(text, "noncolin", False)
    lspinorb = _parse_bool(text, "lspinorb", False)
    nspin = _parse_int(text, "nspin", 1)
    npol = 2 if noncolin else 1
    is_hybrid = bool(re.search(r"input_dft\s*=\s*['\"]?(?:hse|pbe0|b3lyp|gaupbe)", text, re.IGNORECASE))

    k1, k2, k3 = _parse_kmesh(text)
    nk_full = k1 * k2 * k3
    nk_ibz_est = max(1, int(math.ceil(nk_full / (4.0 if noncolin else 8.0))))
    if nspin == 2 and not noncolin:
        nk_ibz_est *= 2

    nbnd_explicit = _parse_int(text, "nbnd", 0)
    if nbnd_explicit > 0:
        nbnd_est = nbnd_explicit
    else:
        nbnd_est = max(8, nat * (10 if noncolin else 5))

    vol = _estimate_cell_volume_bohr3(text, nat)
    # Plane-wave count N_pw ~ Vol * ecutwfc^(3/2) / (6 * pi^2)
    npw_est = max(500.0, vol * (ecutwfc**1.5) / (6.0 * math.pi**2))
    # Smooth FFT grid size N_r ~ 8 * N_pw
    nnr_est = 8.0 * npw_est * max(1.0, (ecutrho / (4.0 * ecutwfc)) ** 1.5)

    # Base CUDA context + cuBLAS + cuSOLVER + OpenACC runtime overhead per process
    base_mb = 1200.0 if multi_slots >= 4 else 1600.0

    # Davidson workspace: psi(npw * npol * 4 * nbnd) + hpsi + spsi (16 bytes / complex128)
    wfc_mb = (npw_est * npol * nbnd_est * 16.0) / (1024.0 * 1024.0)
    dav_mb = 10.0 * wfc_mb

    # Device evc cache across k-points (capped by multi-slot cache policy)
    evc_cache_cap = max(384.0, 5120.0 / max(1, multi_slots))
    evc_cache_mb = min(evc_cache_cap, wfc_mb * nk_ibz_est)

    # KStreamWorker overhead only applies when multi_slots < 4 and noncolin and nbnd <= 256
    kstream_mb = 0.0
    if noncolin and not is_hybrid and nbnd_est <= 256 and nk_ibz_est >= 4 and multi_slots < 4:
        n_streams = 6 if multi_slots == 1 else 2
        kstream_mb = n_streams * (2.5 * wfc_mb + 250.0)

    # EXX pair-density & orbital buffer overhead
    exx_mb = 0.0
    if is_hybrid:
        nq1 = _parse_int(text, "nqx1", k1)
        nq2 = _parse_int(text, "nqx2", k2)
        nq3 = _parse_int(text, "nqx3", k3)
        nq_tot = max(1, nq1 * nq2 * nq3)
        is_uspp = ecutrho > 4.5 * ecutwfc
        exx_mb = 1200.0 + 0.00018 * nnr_est * min(nbnd_est, 64) + (2800.0 if is_uspp else 600.0)
        exx_mb += 15.0 * nq_tot

    # Charge/potential + projector scratch
    grid_mb = (nnr_est * 8.0 * 24.0) / (1024.0 * 1024.0)

    vram_est = int(math.ceil((base_mb + dav_mb + evc_cache_mb + kstream_mb + exx_mb + grid_mb) * 1.15))
    vram_est = max(1800, vram_est)
    if system.estimated_vram_mb is not None:
        vram_est = system.estimated_vram_mb

    # Relative wall-clock cost model (used for LPT / critical-path scheduling!)
    # Scales with N_k * (N_pw * N_bnd^2 + N_r * N_bnd * log(N_r))
    pw_work = nk_ibz_est * npw_est * npol * (nbnd_est**1.65) * 1.0e-9
    if is_hybrid:
        nq1 = _parse_int(text, "nqx1", k1)
        nq2 = _parse_int(text, "nqx2", k2)
        nq3 = _parse_int(text, "nqx3", k3)
        pw_work *= 2.5 + 0.4 * (nq1 * nq2 * nq3)
    if lspinorb and nat >= 12:
        pw_work *= 1.8
    cost_est = max(1.0, pw_work)
    if system.estimated_cost is not None:
        cost_est = system.estimated_cost

    # Compute-slot weight for dual-budget (VRAM + SM/L2) scheduling:
    # Only giant GPU-saturating supercells (>=48 atoms or >=800 bands) reserve 2
    # compute slots so they don't starve medium jobs while moderating L2 pressure.
    if nat >= 48 or nbnd_est >= 800:
        compute_slots = 2
    else:
        compute_slots = 1

    return ResourceEstimate(
        estimated_vram_mb=vram_est,
        estimated_cost=round(cost_est, 3),
        compute_slots=compute_slots,
        nat=nat,
        ecutwfc=ecutwfc,
        ecutrho=ecutrho,
        nk_est=nk_ibz_est,
        nbnd_est=nbnd_est,
        noncolin=noncolin,
        is_hybrid=is_hybrid,
        is_phonon=False,
    )
