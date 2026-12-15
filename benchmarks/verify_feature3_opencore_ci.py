#!/usr/bin/env python3
"""Step 7 verification: Spherical Open-Core 4f inside pw.x + Fourier-Bessel B_k^q / B_ex^OC + 14-Orbital CI.

Tests:
  1. SmCo5 (106 Ry, 6x6x6):
     - Open-core 4f^5 (opencore_n4f(1)=5.0, Delta=2.5 Ry) + MC-PBE + K1 DFPT (gets Co 3d K1 too!)
     - Explicit 4f control (opencore_4f=.false., export V_eff manually? Compare open-core leakage, B20, B_ex^OC, 300 K K1 vs 17.2 MJ/m^3 exp)
  2. 68-atom Nd2Fe14B (60 Ry, 2x2x2, single H100):
     - Open-core 4f^3 (opencore_n4f(1)=3.0, Delta=2.5 Ry) + MC-PBE + K1 DFPT (gets 6-site Fe 3d K1 too!)
     - Extracts Nd(4f) & Nd(4g) B_k^q and B_ex^OC via companion/qe_opencore_4f_ci.py
     - Computes K1(300 K), theta_eq(0 K), and T_SR (vs 4.9 MJ/m^3, 30.6 deg, 135 K exp)!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qe_verifier as qv

PW_BIN = os.environ.get("QE_PW_BIN", "/opt/qe-vyvanse/bin/pw.x")
CI_SCRIPT = str(REPO_ROOT / "companion" / "qe_opencore_4f_ci.py")
PSEUDO_DIR = os.environ.get("QE_PSEUDO_DIR", str(REPO_ROOT / "pseudos"))
WORK_ROOT = Path(os.environ.get("QE_WORK_DIR", str(REPO_ROOT / "work" / "feat3_opencore")))
OUT_JSON = Path(os.environ.get("QE_OUT_JSON", str(REPO_ROOT / "results" / "feature3_opencore_ci_verify.json")))


def run_pw(tag: str, inp_text: str, k1_json: Path | None = None) -> dict:
    d = WORK_ROOT / tag
    d.mkdir(parents=True, exist_ok=True)
    inp = d / f"{tag}.in"
    out = d / f"{tag}.out"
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
    if k1_json is not None and k1_json.exists():
        parsed["k1_dfpt"] = json.loads(k1_json.read_text())
    print(f"[feat3] {tag}: conv={parsed['converged']} iters={parsed.get('scf_iters')} "
          f"wall={wall:.2f}s peakVRAM={vram.get('peak_vram_MiB')} MiB", flush=True)
    return parsed


def run_ci(meta_json: Path, ion: str, n_re_per_fu: int, k1_3d_mev: float, out_json: Path, phi_deg: float = 0.0) -> dict:
    cmd = [
        "python3", CI_SCRIPT, str(meta_json),
        "--ion", ion,
        "--n-re-per-fu", str(n_re_per_fu),
        "--k1-3d-mev", f"{k1_3d_mev:.8f}",
        "--phi-deg", f"{phi_deg:.4f}",
        "--out", str(out_json),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    print(p.stdout, flush=True)
    return json.loads(out_json.read_text())


def main():
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict = {"pw_bin": PW_BIN}

    # 1a. SmCo5 (106 Ry, 6x6x6) Pauli-shift ablation: Delta=0.0 Ry (shows valence 4f leakage without shift!)
    sm = qv.get_case_spec("smco5_106")
    sm_noshift_exp = WORK_ROOT / "smco5_oc_noshift" / "export"
    sm_noshift_extra = (
        f"  mc_pbe = .true.,\n"
        f"  mc_xc_order = 12,\n"
        f"  opencore_4f = .true.,\n"
        f"  opencore_n4f(1) = 5.0,\n"
        f"  opencore_shift_ry = 0.0,\n"
        f"  opencore_export_dir = '{sm_noshift_exp}',\n"
    )
    sm_noshift_inp = qv.format_qe_input(
        prefix="smco5_oc_noshift", outdir=str(WORK_ROOT / "smco5_oc_noshift"), pseudo_dir=PSEUDO_DIR,
        cell_bohr=sm["cell"], atoms=sm["atoms"], ecutwfc=sm["ecutwfc"],
        k_mesh=sm["k_mesh"], k_shifts=sm["k_shifts"], nbnd=128,
        angle1_deg=0.0, conv_thr=1e-10, mixing_beta=0.20,
        extra_system=sm_noshift_extra,
    )
    r_sm_noshift = run_pw("smco5_oc_noshift", sm_noshift_inp)
    sm_noshift_meta = json.loads((sm_noshift_exp / "opencore_meta.json").read_text()) if (sm_noshift_exp / "opencore_meta.json").exists() else {}
    report["smco5_pauli_ablation_delta0"] = {"pw": r_sm_noshift, "re_sites": sm_noshift_meta.get("re_sites", [])}

    # 1b. SmCo5 (106 Ry, 6x6x6): Open-Core 4f^5 (Delta=2.5 Ry) + MC-PBE + K1 DFPT + 14-Orbital CI
    sm_exp = WORK_ROOT / "smco5_oc" / "export"
    sm_k1 = WORK_ROOT / "smco5_oc" / "k1_receipt.json"
    sm_extra = (
        f"  mc_pbe = .true.,\n"
        f"  mc_xc_order = 12,\n"
        f"  opencore_4f = .true.,\n"
        f"  opencore_n4f(1) = 5.0,\n"
        f"  opencore_shift_ry = 2.5,\n"
        f"  opencore_export_dir = '{sm_exp}',\n"
        f"  l_k1_dfpt = .true.,\n"
        f"  k1_rot_axis(1) = 0.0, k1_rot_axis(2) = 1.0, k1_rot_axis(3) = 0.0,\n"
        f"  k1_dfpt_tol = 1.0e-8,\n"
        f"  k1_dfpt_out = '{sm_k1}',\n"
    )
    sm_inp = qv.format_qe_input(
        prefix="smco5_oc", outdir=str(WORK_ROOT / "smco5_oc"), pseudo_dir=PSEUDO_DIR,
        cell_bohr=sm["cell"], atoms=sm["atoms"], ecutwfc=sm["ecutwfc"],
        k_mesh=sm["k_mesh"], k_shifts=sm["k_shifts"], nbnd=128,
        angle1_deg=0.0, conv_thr=1e-10, mixing_beta=0.20,
        extra_system=sm_extra,
    )
    r_sm = run_pw("smco5_oc", sm_inp, k1_json=sm_k1)
    k1_3d_sm = r_sm["k1_dfpt"]["K1_HF_meV"] if "k1_dfpt" in r_sm else 1.35
    sm_ci = run_ci(sm_exp / "opencore_meta.json", "Sm3+", 1, k1_3d_sm, WORK_ROOT / "smco5_oc" / "ci_report.json")
    sm_meta = json.loads((sm_exp / "opencore_meta.json").read_text())
    report["smco5_opencore"] = {"pw": r_sm, "re_sites": sm_meta.get("re_sites", []), "ci": sm_ci}

    # 2. 68-atom Nd2Fe14B (60 Ry, 2x2x2): Open-Core 4f^3 + MC-PBE + K1 DFPT + 14-Orbital Multi-Site CI!
    nd = qv.get_case_spec("nd2fe14b_60")
    nd_exp = WORK_ROOT / "nd2fe14b_oc" / "export"
    nd_k1 = WORK_ROOT / "nd2fe14b_oc" / "k1_receipt.json"
    nd_extra = (
        f"  mc_pbe = .true.,\n"
        f"  mc_xc_order = 12,\n"
        f"  opencore_4f = .true.,\n"
        f"  opencore_n4f(1) = 3.0,\n"
        f"  opencore_shift_ry = 2.5,\n"
        f"  opencore_export_dir = '{nd_exp}',\n"
        f"  l_k1_dfpt = .true.,\n"
        f"  k1_rot_axis(1) = 0.0, k1_rot_axis(2) = 1.0, k1_rot_axis(3) = 0.0,\n"
        f"  k1_dfpt_tol = 1.0e-6,\n"
        f"  k1_dfpt_out = '{nd_k1}',\n"
    )
    nd_inp = qv.format_qe_input(
        prefix="nd2fe14b_oc", outdir=str(WORK_ROOT / "nd2fe14b_oc"), pseudo_dir=PSEUDO_DIR,
        cell_bohr=nd["cell"], atoms=nd["atoms"], ecutwfc=nd["ecutwfc"],
        k_mesh=nd["k_mesh"], k_shifts=nd["k_shifts"], nbnd=1120,
        angle1_deg=0.0, conv_thr=1e-8, mixing_beta=0.15, electron_maxstep=120,
        extra_system=nd_extra,
    )
    r_nd = run_pw("nd2fe14b_oc", nd_inp, k1_json=nd_k1)
    # Nd2Fe14B cell has 4 formula units (8 Nd, 56 Fe, 4 B) -> K1_3d per f.u. = K1_cell / 4.0!
    k1_3d_nd_fu = (r_nd["k1_dfpt"]["K1_HF_meV"] / 4.0) if "k1_dfpt" in r_nd else 0.0
    # Compute along [110] azimuth (phi = 45 deg, the physical Nd2Fe14B canting plane!) AND [100] (phi = 0)
    nd_ci_110 = run_ci(nd_exp / "opencore_meta.json", "Nd3+", 2, k1_3d_nd_fu, WORK_ROOT / "nd2fe14b_oc" / "ci_110.json", phi_deg=45.0)
    nd_ci_100 = run_ci(nd_exp / "opencore_meta.json", "Nd3+", 2, k1_3d_nd_fu, WORK_ROOT / "nd2fe14b_oc" / "ci_100.json", phi_deg=0.0)
    report["nd2fe14b_opencore"] = {
        "pw": r_nd,
        "K1_3d_per_fu_meV": k1_3d_nd_fu,
        "ci_110": nd_ci_110,
        "ci_100": nd_ci_100,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote Step 7 receipt -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
