#!/usr/bin/env python3
"""Castform H100 Quantum ESPRESSO GPU benchmark & oracle verification harness.

Runs unmodified upstream QE 7.6 GPU (/opt/qe-upstream/bin/pw.x) and candidate builds
(/opt/qe-work/bin/pw.x) sequentially on identical magnetic inputs, tracking:
  - End-to-end wall time and QE internal per-routine clock breakdown
  - Continuous peak GPU VRAM (MiB) via nvidia-smi polling + QE dynamical RAM estimate
  - Converged total/free energy, Fermi level, total/absolute magnetization, SCF iters,
    and two-axis MAE (when both z and x orientations are run)
  - Strict numerical parity against pinned upstream QE 7.6 oracle receipts
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

RY_EV = 13.605693122994
KB_EV = 8.617333262145179e-5
DEGAUSS_300K_RY = 300.0 * KB_EV / RY_EV  # 0.001900086985376 Ry
ANG_TO_BOHR = 1.8897261246257702


def _p42mnm_ops():
    gens = [
        (np.diag([-1, -1, 1]), np.array([0.0, 0.0, 0.0])),
        (np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([0.5, 0.5, 0.5])),
        (np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]), np.array([0.0, 0.0, 0.0])),
        (-np.eye(3, dtype=int), np.array([0.0, 0.0, 0.0])),
    ]
    ops = [(np.eye(3, dtype=int), np.zeros(3))]
    def _key(R, t):
        return tuple(R.ravel().tolist()) + tuple(np.round(t % 1.0, 6).tolist())
    seen = {_key(*ops[0])}
    queue = list(ops)
    while queue:
        R1, t1 = queue.pop(0)
        for R2, t2 in gens:
            Rn = R2 @ R1
            tn = (R2 @ t1 + t2) % 1.0
            k = _key(Rn, tn)
            if k not in seen:
                seen.add(k)
                ops.append((Rn, tn))
                queue.append((Rn, tn))
    assert len(ops) == 16
    return ops


def build_nd2fe14b_atoms():
    a = 8.804 * ANG_TO_BOHR
    c = 12.205 * ANG_TO_BOHR
    cell = np.diag([a, a, c])
    ops = _p42mnm_ops()
    wyckoff_gen = [
        ("Nd", [0.268,  0.268, 0.0]),
        ("Nd", [0.140, -0.140, 0.0]),
        ("Fe", [0.223,  0.567, 0.127]),
        ("Fe", [0.037,  0.360, 0.176]),
        ("Fe", [0.098,  0.098, 0.204]),
        ("Fe", [0.317,  0.317, 0.246]),
        ("Fe", [0.0,    0.0,   0.386]),
        ("Fe", [0.0,    0.5,   0.0]),
        ("B",  [0.371, -0.371, 0.0]),
    ]
    atoms = []
    for sym, pt in wyckoff_gen:
        orbit = []
        for R, t in ops:
            p = (R @ np.asarray(pt, dtype=float) + t) % 1.0
            if not any(np.max(np.abs((p - q + 0.5) % 1.0 - 0.5)) < 1e-5 for q in orbit):
                orbit.append(p)
        for p in orbit:
            atoms.append((sym, p))
    assert len(atoms) == 68
    return cell, atoms


def build_bcc_fe_supercell(nx: int, ny: int, nz: int):
    a_bohr = 2.8665 * ANG_TO_BOHR
    cell = np.diag([nx * a_bohr, ny * a_bohr, nz * a_bohr])
    atoms = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                atoms.append(("Fe", np.array([ix / nx, iy / ny, iz / nz])))
                atoms.append(("Fe", np.array([(ix + 0.5) / nx, (iy + 0.5) / ny, (iz + 0.5) / nz])))
    return cell, atoms


def build_yfe11ti_imm2_13at():
    """Exact 13-atom primitive body-centered orthorhombic Imm2 YFe11Ti cell (0.23 pm from 26-at P1)."""
    a = 8.52716517 * ANG_TO_BOHR
    b = 8.51641525 * ANG_TO_BOHR
    c = 4.82906472 * ANG_TO_BOHR
    # Primitive body-centered vectors
    cell = np.array([
        [-0.5 * a,  0.5 * b,  0.5 * c],
        [ 0.5 * a, -0.5 * b,  0.5 * c],
        [ 0.5 * a,  0.5 * b, -0.5 * c],
    ], dtype=float)
    conv_cell = np.diag([a, b, c])
    inv_prim = np.linalg.inv(cell)
    # 13 conventional fractional sites belonging to the primitive lattice (first of each I-pair, symmetrized to exact Imm2)
    conv_sites = [
        ("Y",  [0.00000000, 0.00000000, 0.00000000]),
        ("Ti", [0.37522223, 0.00000000, 0.00000000]),
        ("Fe", [0.65368078, 0.00000000, 0.00000000]),  # 8i-like
        ("Fe", [0.00847468, 0.35499199, 0.00000000]),  # 8j
        ("Fe", [0.00847468, 0.64500801, 0.00000000]),  # 8j
        ("Fe", [0.50383885, 0.28690581, 0.00000000]),  # 8i
        ("Fe", [0.50383885, 0.71309419, 0.00000000]),  # 8i
        ("Fe", [0.73442698, 0.50000000, 0.00000000]),  # 8j
        ("Fe", [0.26829463, 0.50000000, 0.00000000]),  # 8j
        ("Fe", [0.25257521, 0.74916312, 0.25076600]),  # 8f
        ("Fe", [0.25257521, 0.74916312, 0.74923400]),  # 8f
        ("Fe", [0.25257521, 0.25083688, 0.25076600]),  # 8f
        ("Fe", [0.25257521, 0.25083688, 0.74923400]),  # 8f
    ]
    atoms = []
    for sym, cf in conv_sites:
        cart = np.asarray(cf) @ conv_cell
        pf = (cart @ inv_prim) % 1.0
        atoms.append((sym, pf))
    return cell, atoms


SPECIES_META = {
    "Co": (58.93319, "Co.upf", 0.40),
    "Fe": (55.84500, "Fe.upf", 0.45),
    "Y":  (88.90585, "Y.upf", -0.05),
    "Ti": (47.86700, "Ti.upf", -0.10),
    "B":  (10.81100, "B.upf", -0.05),
    "Sm": (150.3600, "Sm.upf", -0.10),
    "Nd": (144.2420, "Nd.upf", -0.10),
}


def format_qe_input(
    *,
    prefix: str,
    outdir: str,
    pseudo_dir: str,
    cell_bohr: np.ndarray,
    atoms: list[tuple[str, np.ndarray]],
    ecutwfc: float,
    k_mesh: tuple[int, int, int],
    k_shifts: tuple[int, int, int] = (0, 0, 1),
    nbnd: int | None = None,
    angle1_deg: float = 0.0,
    angle2_deg: float = 0.0,
    conv_thr: float = 1.0e-9,
    mixing_beta: float = 0.25,
    diagonalization: str = "david",
    diago_david_ndim: int | None = None,
    electron_maxstep: int = 150,
    disk_io: str = "none",
    extra_control: str = "",
    extra_system: str = "",
    extra_electrons: str = "",
) -> str:
    species_order = []
    for sym, _ in atoms:
        if sym not in species_order:
            species_order.append(sym)
    ecutrho = 4.0 * ecutwfc
    spin_lines = ["  noncolin = .true.,", "  lspinorb = .true.,"]
    for idx, sym in enumerate(species_order, start=1):
        _, _, m0 = SPECIES_META[sym]
        spin_lines.append(f"  starting_magnetization({idx}) = {m0:.3f},")
        spin_lines.append(f"  angle1({idx}) = {angle1_deg:.6f},")
        spin_lines.append(f"  angle2({idx}) = {angle2_deg:.6f},")
    nbnd_line = f"  nbnd = {nbnd},\n" if nbnd is not None else ""
    dav_line = f"  diago_david_ndim = {diago_david_ndim},\n" if diago_david_ndim is not None else ""
    cell_lines = "\n".join(f"  {r[0]:18.15f} {r[1]:18.15f} {r[2]:18.15f}" for r in cell_bohr)
    atom_lines = "\n".join(f"  {sym:<3s} {p[0]:18.15f} {p[1]:18.15f} {p[2]:18.15f}" for sym, p in atoms)
    sp_lines = "\n".join(f"  {sym:<3s} {SPECIES_META[sym][0]:9.5f} {SPECIES_META[sym][1]}" for sym in species_order)
    n1, n2, n3 = k_mesh
    s1, s2, s3 = k_shifts
    return f"""&CONTROL
  calculation = 'scf',
  prefix = '{prefix}',
  outdir = '{outdir}',
  pseudo_dir = '{pseudo_dir}',
  disk_io = '{disk_io}',
  verbosity = 'low',
  tprnfor = .false.,
  tstress = .false.,
{extra_control}/
&SYSTEM
  ibrav = 0,
  nat = {len(atoms)},
  ntyp = {len(species_order)},
  ecutwfc = {ecutwfc:.1f},
  ecutrho = {ecutrho:.1f},
{nbnd_line}  occupations = 'smearing',
  smearing = 'fd',
  degauss = {DEGAUSS_300K_RY:.12f},
{chr(10).join(spin_lines)}
{extra_system}/
&ELECTRONS
  conv_thr = {conv_thr:.2e},
  electron_maxstep = {electron_maxstep},
  mixing_mode = 'plain',
  mixing_beta = {mixing_beta:.3f},
  diagonalization = '{diagonalization}',
{dav_line}  diago_thr_init = 1.0d-4,
{extra_electrons}/
ATOMIC_SPECIES
{sp_lines}
CELL_PARAMETERS bohr
{cell_lines}
ATOMIC_POSITIONS crystal
{atom_lines}
K_POINTS automatic
  {n1} {n2} {n3} {s1} {s2} {s3}
"""


def get_case_spec(case_name: str) -> dict[str, Any]:
    if case_name == "hcp_co_12":
        cell = np.array([
            [ 4.737732372211417, 0.0, 0.0],
            [-2.368866186105709, 4.102996591321452, 0.0],
            [ 0.0, 0.0, 7.690240459079092],
        ])
        atoms = [
            ("Co", np.array([1/3, 2/3, 0.25])),
            ("Co", np.array([2/3, 1/3, 0.75])),
        ]
        return dict(cell=cell, atoms=atoms, ecutwfc=100.0, k_mesh=(12, 12, 8), k_shifts=(0, 0, 1), nbnd=48, axes=[0.0, 90.0])
    if case_name == "hcp_co_24":
        s = get_case_spec("hcp_co_12")
        s["k_mesh"] = (24, 24, 16)
        s["axes"] = [0.0]
        return s
    if case_name == "yco5_6":
        cell = np.array([
            [ 9.350364860430438, 0.0, 0.0],
            [-4.675182430215219, 8.097653511668652, 0.0],
            [ 0.0, 0.0, 7.511661354581529],
        ])
        atoms = [
            ("Y",  np.array([0.0, 0.0, 0.0])),
            ("Co", np.array([1/3, 2/3, 0.0])),
            ("Co", np.array([2/3, 1/3, 0.0])),
            ("Co", np.array([0.5, 0.0, 0.5])),
            ("Co", np.array([0.0, 0.5, 0.5])),
            ("Co", np.array([0.5, 0.5, 0.5])),
        ]
        return dict(cell=cell, atoms=atoms, ecutwfc=100.0, k_mesh=(6, 6, 6), k_shifts=(0, 0, 1), nbnd=128, axes=[0.0, 90.0])
    if case_name == "yco5_10":
        s = get_case_spec("yco5_6")
        s["k_mesh"] = (10, 10, 8)
        s["axes"] = [0.0]
        return s
    if case_name == "yfe11ti_2":
        cell, atoms = build_yfe11ti_imm2_13at()
        return dict(cell=cell, atoms=atoms, ecutwfc=80.0, k_mesh=(2, 2, 2), k_shifts=(0, 0, 0), nbnd=256, axes=[0.0], mixing_beta=0.20)
    if case_name == "yfe11ti_4":
        cell, atoms = build_yfe11ti_imm2_13at()
        return dict(cell=cell, atoms=atoms, ecutwfc=80.0, k_mesh=(4, 4, 4), k_shifts=(0, 0, 0), nbnd=256, axes=[0.0], mixing_beta=0.20)
    if case_name == "fe32_soc":
        cell, atoms = build_bcc_fe_supercell(2, 2, 4)
        return dict(cell=cell, atoms=atoms, ecutwfc=80.0, k_mesh=(2, 2, 1), k_shifts=(0, 0, 0), nbnd=600, axes=[0.0], mixing_beta=0.20, conv_thr=1.0e-8)
    if case_name == "fe64_soc":
        cell, atoms = build_bcc_fe_supercell(4, 2, 4)
        return dict(cell=cell, atoms=atoms, ecutwfc=80.0, k_mesh=(1, 1, 2), k_shifts=(0, 0, 0), nbnd=1152, axes=[0.0], mixing_beta=0.20, conv_thr=1.0e-8)
    if case_name == "smco5_106":
        a = 4.997 * ANG_TO_BOHR
        c = 3.978 * ANG_TO_BOHR
        cell = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
        atoms = [
            ("Sm", np.array([0.0, 0.0, 0.0])),
            ("Co", np.array([1/3, 2/3, 0.0])),
            ("Co", np.array([2/3, 1/3, 0.0])),
            ("Co", np.array([0.5, 0.0, 0.5])),
            ("Co", np.array([0.0, 0.5, 0.5])),
            ("Co", np.array([0.5, 0.5, 0.5])),
        ]
        return dict(cell=cell, atoms=atoms, ecutwfc=106.0, k_mesh=(6, 6, 6), k_shifts=(0, 0, 1), nbnd=144, axes=[0.0], mixing_beta=0.20)
    if case_name == "nd2fe14b_60":
        cell, atoms = build_nd2fe14b_atoms()
        return dict(cell=cell, atoms=atoms, ecutwfc=60.0, k_mesh=(2, 2, 2), k_shifts=(0, 0, 0), nbnd=1152, axes=[0.0], mixing_beta=0.15, conv_thr=1.0e-7)
    if case_name == "nd2fe14b_106":
        cell, atoms = build_nd2fe14b_atoms()
        return dict(cell=cell, atoms=atoms, ecutwfc=106.0, k_mesh=(2, 2, 2), k_shifts=(0, 0, 0), nbnd=1152, axes=[0.0], mixing_beta=0.15, conv_thr=1.0e-7)
    raise ValueError(f"Unknown benchmark case: {case_name}")


class VRAMMonitor:
    """Samples GPU VRAM (MiB) at 50 ms intervals during a pw.x run."""
    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.stop_evt = threading.Event()
        self.samples: list[int] = []
        self.thread: threading.Thread | None = None

    def _run(self):
        while not self.stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=2.0,
                ).strip()
                if out:
                    val = int(out.splitlines()[0].strip())
                    self.samples.append(val)
            except Exception:
                pass
            self.stop_evt.wait(self.interval_s)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> dict[str, Any]:
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if not self.samples:
            return {"peak_vram_MiB": None, "baseline_vram_MiB": None, "n_samples": 0}
        return {
            "peak_vram_MiB": max(self.samples),
            "baseline_vram_MiB": self.samples[0],
            "delta_vram_MiB": max(self.samples) - min(self.samples),
            "n_samples": len(self.samples),
        }


def parse_qe_output(text: str) -> dict[str, Any]:
    res: dict[str, Any] = {
        "converged": "convergence has been achieved" in text,
        "job_done": "JOB DONE." in text,
    }
    m = re.search(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", text)
    if m:
        res["free_energy_Ry"] = float(m.group(1))
        res["free_energy_eV"] = float(m.group(1)) * RY_EV
    m = re.search(r"smearing contrib\.\s+\(-TS\)\s+=\s+([+-]?\d+\.\d+)\s+Ry", text)
    if m:
        res["minus_TS_Ry"] = float(m.group(1))
    m = re.search(r"the Fermi energy is\s+([+-]?\d+\.\d+)\s+ev", text, re.IGNORECASE)
    if m:
        res["fermi_eV"] = float(m.group(1))
    m = re.search(r"convergence has been achieved in\s+(\d+)\s+iterations", text)
    if m:
        res["scf_iters"] = int(m.group(1))
    mags = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)", text)
    if mags:
        res["total_mag_muB"] = [float(x) for x in mags[-1]]
    absm = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", text)
    if absm:
        res["abs_mag_muB"] = float(absm[-1])
    m = re.search(r"Estimated max dynamical RAM per process\s+>\s+([\d.]+)\s*(\w+)", text)
    if m:
        res["est_dyn_ram"] = f"{m.group(1)} {m.group(2)}"
    m = re.search(r"number of k points=\s*(\d+)", text)
    if m:
        res["nk_ibz"] = int(m.group(1))
    # Parse QE internal clock table
    clocks: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        mc = re.match(
            r"^\s*([A-Za-z0-9_:\-]+)\s*:\s*([\d.]+)s CPU\s+([\d.]+)s WALL\s+\(\s*(\d+)\s+calls\)",
            line,
        )
        if mc:
            clocks[mc.group(1)] = {
                "cpu_s": float(mc.group(2)),
                "wall_s": float(mc.group(3)),
                "calls": int(mc.group(4)),
            }
    res["clocks"] = clocks
    return res


def run_single_pw(
    pw_bin: str,
    inp_text: str,
    work_dir: Path,
    tag: str,
    *,
    np_ranks: int = 1,
    nk_pools: int = 1,
    omp_threads: int = 4,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    inp_path = work_dir / f"{tag}.in"
    out_path = work_dir / f"{tag}.out"
    inp_path.write_text(inp_text)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["NO_STOP_MESSAGE"] = "1"
    if extra_env:
        env.update(extra_env)

    cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(np_ranks), pw_bin]
    if nk_pools > 1:
        cmd += ["-nk", str(nk_pools)]
    cmd += ["-in", str(inp_path)]

    mon = VRAMMonitor(interval_s=0.05)
    mon.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    vram = mon.stop()

    out_path.write_text(proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""))
    parsed = parse_qe_output(proc.stdout)
    parsed["wall_s"] = round(wall_s, 4)
    parsed["returncode"] = proc.returncode
    parsed["vram"] = vram
    parsed["cmd"] = " ".join(cmd)
    parsed["out_path"] = str(out_path)
    return parsed


def compare_against_oracle(oracle: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    ok = True
    if not cand.get("converged") or cand.get("returncode") != 0:
        ok = False
        checks["converged"] = False
    else:
        checks["converged"] = True
    if "free_energy_Ry" in oracle and "free_energy_Ry" in cand:
        dE_Ry = cand["free_energy_Ry"] - oracle["free_energy_Ry"]
        checks["dE_Ry"] = dE_Ry
        checks["dE_uEv"] = dE_Ry * RY_EV * 1e6
        if abs(dE_Ry) > 1.0e-6:
            ok = False
    if "total_mag_muB" in oracle and "total_mag_muB" in cand:
        dM = [c - o for c, o in zip(cand["total_mag_muB"], oracle["total_mag_muB"])]
        checks["dM_muB"] = dM
        if max(abs(x) for x in dM) > 5.0e-3:
            ok = False
    if "abs_mag_muB" in oracle and "abs_mag_muB" in cand:
        dMa = cand["abs_mag_muB"] - oracle["abs_mag_muB"]
        checks["dM_abs_muB"] = dMa
        if abs(dMa) > 5.0e-3:
            ok = False
    o_w = oracle.get("wall_s")
    c_w = cand.get("wall_s")
    if o_w and c_w:
        checks["speedup"] = round(o_w / c_w, 4)
    o_v = (oracle.get("vram") or {}).get("peak_vram_MiB")
    c_v = (cand.get("vram") or {}).get("peak_vram_MiB")
    if o_v and c_v:
        checks["peak_vram_oracle_MiB"] = o_v
        checks["peak_vram_cand_MiB"] = c_v
        checks["vram_saved_MiB"] = o_v - c_v
        checks["vram_ratio"] = round(o_v / c_v, 4)
    checks["PASS"] = ok
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pw", required=True, help="Path to pw.x binary")
    ap.add_argument("--cases", default="hcp_co_12,yco5_6,yfe11ti_2", help="Comma-separated cases")
    ap.add_argument("--pseudo-dir", default="/workspace/pseudos")
    ap.add_argument("--work-dir", default="/workspace/work/bench")
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    ap.add_argument("--oracle", default="", help="Optional upstream oracle JSON to compare against")
    ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--nk", type=int, default=1)
    ap.add_argument("--omp", type=int, default=4)
    ap.add_argument("--diag", default="david")
    ap.add_argument("--david-ndim", type=int, default=0)
    ap.add_argument("--extra-system", default="")
    ap.add_argument("--extra-electrons", default="")
    ap.add_argument("--extra-env", default="", help="KEY=VAL,KEY2=VAL2")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    extra_env = {}
    if args.extra_env.strip():
        for kv in args.extra_env.split(","):
            k, v = kv.split("=", 1)
            extra_env[k.strip()] = v.strip()

    oracle_data = json.loads(Path(args.oracle).read_text()) if args.oracle else None
    receipt: dict[str, Any] = {
        "tag": args.tag,
        "pw_bin": args.pw,
        "np": args.np,
        "nk": args.nk,
        "omp": args.omp,
        "diag": args.diag,
        "david_ndim": args.david_ndim,
        "extra_env": extra_env,
        "cases": {},
    }

    work_root = Path(args.work_dir)
    for cname in [c.strip() for c in args.cases.split(",") if c.strip()]:
        spec = get_case_spec(cname)
        cdir = work_root / args.tag / cname
        case_res: dict[str, Any] = {"axes": {}}
        for ang in spec["axes"]:
            ax_tag = "z" if abs(ang) < 1e-6 else f"a{int(ang)}"
            inp = format_qe_input(
                prefix=f"{cname}_{ax_tag}",
                outdir=str(cdir / f"tmp_{ax_tag}"),
                pseudo_dir=args.pseudo_dir,
                cell_bohr=spec["cell"],
                atoms=spec["atoms"],
                ecutwfc=spec["ecutwfc"],
                k_mesh=spec["k_mesh"],
                k_shifts=spec.get("k_shifts", (0, 0, 1)),
                nbnd=spec.get("nbnd"),
                angle1_deg=ang,
                conv_thr=spec.get("conv_thr", 1.0e-9),
                mixing_beta=spec.get("mixing_beta", 0.25),
                diagonalization=args.diag,
                diago_david_ndim=(args.david_ndim if args.david_ndim > 0 else None),
                extra_system=args.extra_system,
                extra_electrons=args.extra_electrons,
            )
            r = run_single_pw(
                args.pw, inp, cdir, f"{cname}_{ax_tag}",
                np_ranks=args.np, nk_pools=args.nk, omp_threads=args.omp, extra_env=extra_env,
            )
            case_res["axes"][ax_tag] = r
            vpk = (r.get("vram") or {}).get("peak_vram_MiB")
            print(
                f"[{args.tag}] {cname}/{ax_tag}: conv={r['converged']} iters={r.get('scf_iters')} "
                f"E={r.get('free_energy_Ry')} Ry wall={r['wall_s']:.2f}s peakVRAM={vpk} MiB",
                flush=True,
            )
        if "z" in case_res["axes"] and "a90" in case_res["axes"]:
            ez = case_res["axes"]["z"].get("free_energy_eV")
            ex = case_res["axes"]["a90"].get("free_energy_eV")
            if ez is not None and ex is not None:
                case_res["mae_x_minus_z_meV"] = round((ex - ez) * 1000.0, 6)
                case_res["total_wall_s"] = round(case_res["axes"]["z"]["wall_s"] + case_res["axes"]["a90"]["wall_s"], 4)
        if oracle_data and cname in oracle_data.get("cases", {}):
            o_case = oracle_data["cases"][cname]
            case_res["verify"] = {}
            for ax_tag, r in case_res["axes"].items():
                if ax_tag in o_case.get("axes", {}):
                    case_res["verify"][ax_tag] = compare_against_oracle(o_case["axes"][ax_tag], r)
            if "mae_x_minus_z_meV" in o_case and "mae_x_minus_z_meV" in case_res:
                d_mae = case_res["mae_x_minus_z_meV"] - o_case["mae_x_minus_z_meV"]
                case_res["verify"]["dMAE_meV"] = round(d_mae, 6)
                case_res["verify"]["MAE_PASS"] = abs(d_mae) < 0.01
        receipt["cases"][cname] = case_res

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Wrote receipt -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
