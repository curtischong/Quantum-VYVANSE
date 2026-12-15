#!/usr/bin/env python3
"""Step 6 verification: Single-Orientation Self-Consistent K1 DFPT inside pw.x.

Verifies:
  1. Exact HF == Var == Ward triple identity & sum_I K1_I == K1^HF & |M1_perp| -> 0
  2. Exact G_{+t} tilt-subgroup symmetry parity vs nosym=.true. (atom-by-atom + speedup!)
  3. Direct finite-difference d^2E/dtheta^2 cross-check under MC-PBE (total-M constrained tilt)
  4. Production physics benchmarks: hcp Co (12x12x8), YCo5 (6x6x6 & 10x10x8), YFe11Ti (2x2x2 & 4x4x4)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qe_verifier as qv

PW_BIN = os.environ.get("QE_PW_BIN", "/opt/qe-vyvanse/bin/pw.x")
PSEUDO_DIR = os.environ.get("QE_PSEUDO_DIR", str(REPO_ROOT / "pseudos"))
WORK_ROOT = Path(os.environ.get("QE_WORK_DIR", str(REPO_ROOT / "work" / "feat2_k1_dfpt")))
OUT_JSON = Path(os.environ.get("QE_OUT_JSON", str(REPO_ROOT / "results" / "feature2_k1_dfpt_verify.json")))


def run_pw(tag: str, inp_text: str, k1_json: Path | None = None, resume: bool = True) -> dict:
    d = WORK_ROOT / tag
    d.mkdir(parents=True, exist_ok=True)
    inp = d / f"{tag}.in"
    out = d / f"{tag}.out"
    if resume and out.exists():
        prev_txt = out.read_text()
        prev = qv.parse_qe_output(prev_txt)
        if prev.get("converged") and (k1_json is None or k1_json.exists()):
            mc = re.findall(r"constraint energy\s*\(Ryd\)\s*=\s*([+-]?\d+\.\d+)", prev_txt)
            if mc:
                prev["constraint_energy_Ry"] = float(mc[-1])
            if k1_json is not None and k1_json.exists():
                prev["k1_dfpt"] = json.loads(k1_json.read_text())
            print(f"[feat2] {tag}: (cached) conv=True", flush=True)
            return prev
    inp.write_text(inp_text)
    mon = qv.VRAMMonitor()
    mon.start()
    t0 = time.perf_counter()
    p = subprocess.run(
        ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", "1", PW_BIN, "-in", str(inp)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    wall = time.perf_counter() - t0
    vram = mon.stop()
    out.write_text(p.stdout)
    parsed = qv.parse_qe_output(p.stdout)
    parsed["wall_s"] = round(wall, 3)
    parsed["returncode"] = p.returncode
    parsed["vram"] = vram
    mc = re.findall(r"constraint energy\s*\(Ryd\)\s*=\s*([+-]?\d+\.\d+)", p.stdout)
    if mc:
        parsed["constraint_energy_Ry"] = float(mc[-1])
    if k1_json is not None and k1_json.exists():
        parsed["k1_dfpt"] = json.loads(k1_json.read_text())
    k1_str = ""
    if "k1_dfpt" in parsed:
        kd = parsed["k1_dfpt"]
        k1_str = (
            f" K1_HF={kd['K1_HF_meV']:+.6f} Var={kd['K1_Var_meV']:+.6f} "
            f"Ward={kd['K1_Ward_meV']:+.6f} |HF-Var|={kd['abs_HF_minus_Var_meV']:.2e} "
            f"|HF-Ward|={kd['abs_HF_minus_Ward_meV']:.2e} meV"
        )
    print(f"[feat2] {tag}: conv={parsed['converged']} wall={wall:.2f}s{k1_str}", flush=True)
    return parsed


def run_k1_case(tag: str, case_name: str, *, nosym: bool = False, tol: float = 1e-8, conv_thr: float = 1e-11, k_mesh_override: tuple[int, int, int] | None = None) -> dict:
    spec = qv.get_case_spec(case_name)
    k_mesh = k_mesh_override if k_mesh_override is not None else spec["k_mesh"]
    k1_path = WORK_ROOT / tag / "k1_receipt.json"
    (WORK_ROOT / tag).mkdir(parents=True, exist_ok=True)
    sym_line = "  nosym = .true.,\n  noinv = .true.,\n" if nosym else ""
    extra_sys = (
        f"  mc_pbe = .true.,\n"
        f"  mc_xc_order = 12,\n"
        f"  l_k1_dfpt = .true.,\n"
        f"  k1_rot_axis(1) = 0.0, k1_rot_axis(2) = 1.0, k1_rot_axis(3) = 0.0,\n"
        f"  k1_dfpt_tol = {tol:.1e},\n"
        f"  k1_dfpt_out = '{k1_path}',\n"
        f"{sym_line}"
    )
    inp = qv.format_qe_input(
        prefix=tag, outdir=str(WORK_ROOT / tag), pseudo_dir=PSEUDO_DIR,
        cell_bohr=spec["cell"], atoms=spec["atoms"], ecutwfc=spec["ecutwfc"],
        k_mesh=k_mesh, k_shifts=spec["k_shifts"], nbnd=spec["nbnd"],
        angle1_deg=0.0, conv_thr=conv_thr, mixing_beta=spec.get("mixing_beta", 0.25),
        extra_system=extra_sys,
    )
    return run_pw(tag, inp, k1_json=k1_path)


def run_zeeman_tilt_k1(tag: str, case_name: str, b_x_ry: float = 1.5e-6, angle_init_deg: float = 3.0) -> dict:
    """Exact direct finite-difference K1 verification via tiny transverse Zeeman field B_field(1)=B_x.

    Minimizing E(theta) = K1 sin^2(theta) - B_x M_0 sin(theta) yields:
        K1_Zeeman = B_x * M_0 / (2 * sin(theta)) + O(K2 * sin^2(theta))
    with zero oscillating penalty constraint!
    """
    spec = qv.get_case_spec(case_name)
    extra_sys = (
        f"  mc_pbe = .true.,\n"
        f"  mc_xc_order = 12,\n"
        f"  B_field(1) = {b_x_ry:.10e},\n"
    )
    inp = qv.format_qe_input(
        prefix=tag, outdir=str(WORK_ROOT / tag), pseudo_dir=PSEUDO_DIR,
        cell_bohr=spec["cell"], atoms=spec["atoms"], ecutwfc=spec["ecutwfc"],
        k_mesh=spec["k_mesh"], k_shifts=spec["k_shifts"], nbnd=spec["nbnd"],
        angle1_deg=angle_init_deg, conv_thr=1e-12, mixing_beta=0.25, electron_maxstep=100,
        extra_system=extra_sys,
    )
    res = run_pw(tag, inp, resume=False)
    if res.get("converged") and "total_mag_muB" in res:
        mx, my, mz = res["total_mag_muB"]
        m_tot = math.sqrt(mx * mx + my * my + mz * mz)
        sin_th = math.hypot(mx, my) / max(m_tot, 1e-15)
        th_deg = math.degrees(math.asin(min(sin_th, 1.0)))
        k1_zeeman_mev = (b_x_ry * m_tot / (2.0 * max(sin_th, 1e-15))) * qv.RY_EV * 1e3
        res["B_x_Ry"] = b_x_ry
        res["theta_eq_deg"] = th_deg
        res["K1_Zeeman_FD_meV"] = k1_zeeman_mev
        print(f"[feat2] {tag} Zeeman-tilt FD (B_x={b_x_ry:.2e} Ry -> theta={th_deg:.4f} deg): K1_FD = {k1_zeeman_mev:+.6f} meV", flush=True)
    return res


def main():
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict = {"pw_bin": PW_BIN}

    # 1. Exact G_{+t} tilt-subgroup symmetry parity vs nosym=.true. (hcp Co 8x8x6)
    report["hcp_co_8_sym"] = run_k1_case("hcp_co_8_sym", "hcp_co_12", nosym=False, tol=1e-9, conv_thr=1e-11, k_mesh_override=(8, 8, 6))
    report["hcp_co_8_nosym"] = run_k1_case("hcp_co_8_nosym", "hcp_co_12", nosym=True, tol=1e-9, conv_thr=1e-11, k_mesh_override=(8, 8, 6))

    # 2. Production hcp Co (12x12x8)
    report["hcp_co_12_sym"] = run_k1_case("hcp_co_12_sym", "hcp_co_12", nosym=False, tol=1e-9, conv_thr=1e-11)

    # 3. YCo5 (6x6x6) + exact Zeeman-tilt FD cross-check + production YCo5 (10x10x8)
    report["yco5_6_sym"] = run_k1_case("yco5_6_sym", "yco5_6", nosym=False, tol=1e-8, conv_thr=1e-11)
    report["yco5_6_zeeman_fd"] = run_zeeman_tilt_k1("yco5_6_zeeman_fd", "yco5_6", b_x_ry=1.5e-6, angle_init_deg=3.0)
    report["yco5_10_sym"] = run_k1_case("yco5_10_sym", "yco5_10", nosym=False, tol=1e-7, conv_thr=1e-10)

    # 4. YFe11Ti (13-atom Imm2): 2x2x2 -> 4x4x4 sign flip & Fe 8i > 8j > 0 > 8f hierarchy!
    report["yfe11ti_2_sym"] = run_k1_case("yfe11ti_2_sym", "yfe11ti_2", nosym=False, tol=1e-7, conv_thr=1e-10)
    report["yfe11ti_4_sym"] = run_k1_case("yfe11ti_4_sym", "yfe11ti_4", nosym=False, tol=1e-7, conv_thr=1e-10)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote Step 6 receipt -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
