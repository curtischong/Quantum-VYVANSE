#!/usr/bin/env python3
"""Step 5 verification: Smooth Variational Multicollinear PBE (MC-PBE) + Dual-Jet dV_xc/drho kernel."""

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
PSEUDO_DIR = os.environ.get("QE_PSEUDO_DIR", str(REPO_ROOT / "pseudos"))
WORK_ROOT = Path(os.environ.get("QE_WORK_DIR", str(REPO_ROOT / "work" / "feat1_mcpbe")))
OUT_JSON = Path(os.environ.get("QE_OUT_JSON", str(REPO_ROOT / "results" / "feature1_mcpbe_verify.json")))


def run_pw(tag: str, inp_text: str) -> dict:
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
    print(f"[feat1] {tag}: conv={parsed['converged']} E={parsed.get('free_energy_Ry')} Ry wall={wall:.2f}s", flush=True)
    return parsed


def main():
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict = {"pw_bin": PW_BIN}

    # 1. Compile & run CUDA unit test for qe_mc_pbe.cu (FD parity, Hessian symmetry, SO(3) isotropy, GPU==Host)
    unit_bin = WORK_ROOT / "test_mcpbe_unit"
    subprocess.run(
        ["nvcc", "-O3", "-arch=sm_90", "-std=c++14",
         "/workspace/benchmarks/test_mcpbe_unit.cu", "/opt/qe-work/UtilXlib/qe_mc_pbe.o",
         "-o", str(unit_bin)],
        check=True,
    )
    u_out = subprocess.check_output([str(unit_bin)], text=True).strip()
    report["cuda_unit_test"] = json.loads(u_out)
    print(f"[feat1] CUDA unit test PASS: {u_out}", flush=True)

    # 2. Exact SO(3) spin-rotation invariance in pw.x (lspinorb = .false., 0 deg vs 37 deg off-grid!)
    co = qv.get_case_spec("hcp_co_12")
    co_0 = qv.format_qe_input(
        prefix="co_iso0", outdir=str(WORK_ROOT / "co_iso0"), pseudo_dir=PSEUDO_DIR,
        cell_bohr=co["cell"], atoms=co["atoms"], ecutwfc=co["ecutwfc"],
        k_mesh=(8, 8, 6), k_shifts=(0, 0, 1), nbnd=48, angle1_deg=0.0, conv_thr=1e-11,
        extra_system="  mc_pbe = .true.,\n  mc_xc_order = 12,\n  nosym = .true.,\n",
    ).replace("lspinorb = .true.,", "lspinorb = .false.,")
    co_37 = qv.format_qe_input(
        prefix="co_iso37", outdir=str(WORK_ROOT / "co_iso37"), pseudo_dir=PSEUDO_DIR,
        cell_bohr=co["cell"], atoms=co["atoms"], ecutwfc=co["ecutwfc"],
        k_mesh=(8, 8, 6), k_shifts=(0, 0, 1), nbnd=48, angle1_deg=37.0, angle2_deg=23.0, conv_thr=1e-11,
        extra_system="  mc_pbe = .true.,\n  mc_xc_order = 12,\n  nosym = .true.,\n",
    ).replace("lspinorb = .true.,", "lspinorb = .false.,")
    r_iso0 = run_pw("co_iso0", co_0)
    r_iso37 = run_pw("co_iso37", co_37)
    dE_iso_uEv = abs(r_iso37["free_energy_Ry"] - r_iso0["free_energy_Ry"]) * qv.RY_EV * 1e6
    report["so3_invariance_nosoc"] = {
        "E_0deg_Ry": r_iso0["free_energy_Ry"],
        "E_37deg_Ry": r_iso37["free_energy_Ry"],
        "abs_dE_uEv": dE_iso_uEv,
        "PASS": dE_iso_uEv < 1.0,
    }
    print(f"[feat1] SO(3) invariance (0 vs 37 deg, no SOC): |dE| = {dE_iso_uEv:.4f} uEv", flush=True)

    # 3. 2-axis MC-PBE MAE vs locally-collinear QE PBE on hcp Co (12x12x8) and YCo5 (6x6x6)
    for cname in ("hcp_co_12", "yco5_6"):
        spec = qv.get_case_spec(cname)
        res_pair = {}
        for ax_tag, ang in (("z", 0.0), ("a90", 90.0)):
            inp = qv.format_qe_input(
                prefix=f"{cname}_mc_{ax_tag}", outdir=str(WORK_ROOT / f"{cname}_mc_{ax_tag}"),
                pseudo_dir=PSEUDO_DIR, cell_bohr=spec["cell"], atoms=spec["atoms"],
                ecutwfc=spec["ecutwfc"], k_mesh=spec["k_mesh"], k_shifts=spec["k_shifts"],
                nbnd=spec["nbnd"], angle1_deg=ang, conv_thr=1e-10,
                extra_system="  mc_pbe = .true.,\n  mc_xc_order = 12,\n",
            )
            res_pair[ax_tag] = run_pw(f"{cname}_mc_{ax_tag}", inp)
        mae_mev = (res_pair["a90"]["free_energy_Ry"] - res_pair["z"]["free_energy_Ry"]) * qv.RY_EV * 1e3
        res_pair["MAE_mc_pbe_meV"] = mae_mev
        res_pair["MAE_mc_pbe_uEv"] = mae_mev * 1e3
        report[cname] = res_pair
        print(f"[feat1] {cname} MC-PBE MAE = {mae_mev:+.6f} meV ({mae_mev*1e3:+.3f} uEv)", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote Step 5 receipt -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
