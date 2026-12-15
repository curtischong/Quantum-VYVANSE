#!/usr/bin/env python3
"""Uncached K1 DFPT benchmark harness matching verify_feature2_k1_dfpt.py specs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qe_verifier as qv

CASE_CONFIG = {
    "hcp_co_12": {"tol": 1e-9, "conv_thr": 1e-11},
    "yco5_6": {"tol": 1e-8, "conv_thr": 1e-11},
    "yfe11ti_2": {"tol": 1e-7, "conv_thr": 1e-10},
    "yco5_10": {"tol": 1e-7, "conv_thr": 1e-10},
    "yfe11ti_4": {"tol": 1e-7, "conv_thr": 1e-10},
}


def run_one(
    case_name: str,
    tag: str,
    pw_bin: str,
    work_root: Path,
    extra_env: dict[str, str],
) -> dict:
    spec = qv.get_case_spec(case_name)
    cfg = CASE_CONFIG[case_name]
    d = work_root / tag / case_name
    d.mkdir(parents=True, exist_ok=True)
    k1_path = d / "k1_receipt.json"
    if k1_path.exists():
        k1_path.unlink()
    extra_sys = (
        f"  mc_pbe = .true.,\n"
        f"  mc_xc_order = 12,\n"
        f"  l_k1_dfpt = .true.,\n"
        f"  k1_rot_axis(1) = 0.0, k1_rot_axis(2) = 1.0, k1_rot_axis(3) = 0.0,\n"
        f"  k1_dfpt_tol = {cfg['tol']:.1e},\n"
        f"  k1_dfpt_out = '{k1_path}',\n"
    )
    inp_text = qv.format_qe_input(
        prefix=case_name,
        outdir=str(d),
        pseudo_dir="/workspace/pseudos",
        cell_bohr=spec["cell"],
        atoms=spec["atoms"],
        ecutwfc=spec["ecutwfc"],
        k_mesh=spec["k_mesh"],
        k_shifts=spec["k_shifts"],
        nbnd=spec["nbnd"],
        angle1_deg=0.0,
        conv_thr=cfg["conv_thr"],
        mixing_beta=spec.get("mixing_beta", 0.25),
        extra_system=extra_sys,
    )
    inp = d / f"{case_name}.in"
    out = d / f"{case_name}.out"
    inp.write_text(inp_text)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.update(extra_env)

    mon = qv.VRAMMonitor()
    mon.start()
    t0 = time.perf_counter()
    p = subprocess.run(
        ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", "1", pw_bin, "-in", str(inp)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    wall = time.perf_counter() - t0
    vram = mon.stop()
    out.write_text(p.stdout)

    k1 = json.loads(k1_path.read_text()) if k1_path.exists() else None
    k1_wall = k1["k1_wall_sec"] if k1 else None
    scf_wall = round(wall - k1_wall, 4) if k1_wall is not None else None

    passed = False
    if p.returncode == 0 and k1 is not None:
        passed = (
            k1["abs_HF_minus_Var_meV"] < 1e-8
            and k1["abs_HF_minus_Ward_meV"] < 1e-3
            and k1["abs_site_sum_minus_HF_meV"] < 1e-12
            and abs(k1["M1_perp_muB"]) < 1e-10
        )

    rec = {
        "returncode": p.returncode,
        "wall_s": round(wall, 3),
        "k1_dfpt_wall_s": k1_wall,
        "scf_wall_s": scf_wall,
        "vram": vram,
        "k1": k1,
        "PASS": passed,
    }
    if k1 is not None:
        hf = k1["K1_HF_meV"]
        dv = k1["abs_HF_minus_Var_meV"]
        dw = k1["abs_HF_minus_Ward_meV"]
        ds = k1["abs_site_sum_minus_HF_meV"]
        m1 = k1["M1_perp_muB"]
        it = k1["fgmres_iters"]
        print(
            f"[{tag}] {case_name}: wall={wall:.2f}s (k1={k1_wall:.2f}s, scf={scf_wall:.2f}s) "
            f"fgmres={it} K1_HF={hf:+.6f} |HF-Var|={dv:.2e} |HF-Ward|={dw:.2e} "
            f"|sum-HF|={ds:.2e} M1p={m1:.2e} PASS={passed}",
            flush=True,
        )
    else:
        print(f"[{tag}] {case_name}: FAILED rc={p.returncode} wall={wall:.2f}s", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cases", default="hcp_co_12,yco5_6,yfe11ti_2")
    ap.add_argument("--pw", default="/opt/qe-work/bin/pw.x")
    ap.add_argument("--work-root", default="/workspace/work/k1_bench")
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL")
    args = ap.parse_args()

    extra_env: dict[str, str] = {}
    for item in args.env:
        k, v = item.split("=", 1)
        extra_env[k] = v

    res: dict = {
        "pw_bin": args.pw,
        "np": 1,
        "omp": 1,
        "env": extra_env,
    }
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    all_ok = True
    for c in cases:
        rec = run_one(c, args.tag, args.pw, Path(args.work_root), extra_env)
        res[c] = rec
        all_ok = all_ok and rec["PASS"]
    res["all_passed"] = all_ok
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Wrote {out_p} (all_passed={all_ok})", flush=True)


if __name__ == "__main__":
    main()
