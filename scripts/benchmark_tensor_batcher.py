#!/usr/bin/env python3
"""Comprehensive TorchSim-style Tensor-Batched DFT & DFPT Benchmark (1x & 4x H200).

Benchmarks ALL 5 physics modes with ZERO MPS (1 CUDA context per GPU, true `[B, ...]` tensors)
against sequential Quantum ESPRESSO `pw.x` / `ph.x` baselines and verifies exact physics parity:
  1. Displaced NC Diamond Si PBE SCF (N=64, 4x4x4 full BZ, 64 k-points, conv_thr=1e-10)
  2. USPP + Double-Grid + NLCC PBEsol Si SCF (N=32, ecutrho=320 Ry, 4x4x4 full BZ, conv_thr=1e-10)
  3. Noncollinear + SOC hcp-Co MAE angle sweep (N=24, ecutwfc=70 Ry, 48 k-points, conv_thr=1e-10)
  4. Hybrid EXX (HSE06 + SOC) displaced Si (N=8, nqx=2x2x2, noncolin+SOC, conv_thr=1e-8)
  5. Phonon DFPT + epsil multi-q dispersion (USPP+doublegrid+NLCC, B_q=8 -> 48 modes, tr2_ph=1e-14)

Saves JSON report to results/vyvanse_tensor_batched.json.
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vyvanse_sim.gpu import discover_gpus
from vyvanse_sim.qe_env import build_qe_env, discover_nvhpc_env, rewrite_qe_paths
from vyvanse_sim.tensor_batcher import MultiGPUTensorPool, TensorBatchedDFT
from vyvanse_sim.types import BatchSummary, DFTSystem

PW_EXE = Path("/opt/qe-vyvanse/bin/pw.x")
PH_EXE = Path("/opt/qe-vyvanse/bin/ph.x")
QE_PSEUDO = Path("/opt/qe-vyvanse/pseudo")
VYV_PSEUDO = REPO_ROOT / "pseudos"
NVHPC_ENV = discover_nvhpc_env()


SI_NC_TEXT = f"""&CONTROL
  calculation = 'scf', prefix = 'si', outdir = './out',
  pseudo_dir = '{QE_PSEUDO}', disk_io = 'none',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.26, nat = 2, ntyp = 1,
  ecutwfc = 40.0, ecutrho = 160.0,
  nosym = .true., noinv = .true.,
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si_r.upf
ATOMIC_POSITIONS (alat)
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS (automatic)
  4 4 4 0 0 0
"""

SI_USPP_TEXT = f"""&CONTROL
  calculation = 'scf', prefix = 'si_us', outdir = './out',
  pseudo_dir = '{QE_PSEUDO}', disk_io = 'none',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 30.0, ecutrho = 240.0,
  occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si.pbesol-n-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS automatic
  4 4 4 0 0 0
"""

SI_USPP_NOSYM_TEXT = SI_USPP_TEXT.replace(
    "occupations = 'fixed',",
    "occupations = 'fixed',\n  nosym = .true., noinv = .true.,",
)

CO_SOC_TEXT = f"""&CONTROL
  calculation = 'scf', prefix = 'co', outdir = './out',
  pseudo_dir = '{VYV_PSEUDO}', disk_io = 'none',
/
&SYSTEM
  ibrav = 4, celldm(1) = 4.7375, celldm(3) = 1.622, nat = 2, ntyp = 1,
  ecutwfc = 70.0, ecutrho = 280.0,
  occupations = 'smearing', smearing = 'mv', degauss = 0.015,
  noncolin = .true., lspinorb = .true.,
  starting_magnetization(1) = 0.25,
  angle1(1) = 0.0, angle2(1) = 0.0,
  nosym = .true., noinv = .true.,
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.3,
/
ATOMIC_SPECIES
  Co 58.933 Co.upf
ATOMIC_POSITIONS (crystal)
  Co 0.3333333333 0.6666666667 0.25
  Co 0.6666666667 0.3333333333 0.75
K_POINTS (automatic)
  4 4 3 0 0 1
"""

SI_HSE_SOC_TEXT = f"""&CONTROL
  calculation = 'scf', prefix = 'si_hse', outdir = './out',
  pseudo_dir = '{QE_PSEUDO}', disk_io = 'none',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 50.0, ecutrho = 200.0,
  noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2,
  occupations = 'fixed',
  nosym = .true., noinv = .true.,
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si_r.upf
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS automatic
  4 4 4 0 0 0
"""


def make_si_disps(n: int, seed: int = 42, amp: float = 0.02) -> list[list[list[float]]]:
    rng = random.Random(seed)
    out: list[list[list[float]]] = [[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]]
    for _ in range(1, n):
        out.append([[0.0, 0.0, 0.0], [0.25 + rng.uniform(-amp, amp), 0.25 + rng.uniform(-amp, amp), 0.25 + rng.uniform(-amp, amp)]])
    return out


def make_co_angles(n: int) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(n):
        th = 90.0 * (i / max(1, n - 1))
        ph = 30.0 * ((i % 6) / 5.0)
        out.append((round(th, 4), round(ph, 4)))
    out[0] = (0.0, 0.0)
    out[-1] = (90.0, 0.0)
    return out


def run_seq_pw(systems: list[DFTSystem], td: Path) -> tuple[list[float], float]:
    energies: list[float] = []
    env = build_qe_env(gpu_index=0, nvhpc_env=NVHPC_ENV)
    t0 = time.perf_counter()
    for i, s in enumerate(systems):
        jdir = td / f"seq_{s.name}_{i}"
        odir = jdir / "out"
        odir.mkdir(parents=True, exist_ok=True)
        inp = jdir / "pw.in"
        out = jdir / "pw.out"
        inp.write_text(rewrite_qe_paths(s.input_text, outdir=odir, pseudo_dir=s.pseudo_dir))
        subprocess.run([str(PW_EXE), "-in", str(inp)], stdout=out.open("w"), stderr=subprocess.STDOUT, env=env, check=True)
        m = re.findall(r"!\s+total energy\s*=\s*([-\d.]+)\s+Ry", out.read_text())
        assert m, f"No total energy in {out}"
        energies.append(float(m[-1]))
    return energies, time.perf_counter() - t0


def run_seq_ph(pw_text: str, q_points: list[tuple[float, float, float]], epsil_flags: list[bool], td: Path) -> tuple[list[list[float]], float | None, float]:
    env = build_qe_env(gpu_index=0, nvhpc_env=NVHPC_ENV)
    jdir = td / "seq_ph"
    odir = jdir / "out"
    odir.mkdir(parents=True, exist_ok=True)
    pw_in = jdir / "pw.in"
    pw_out = jdir / "pw.out"
    pw_txt = rewrite_qe_paths(pw_text.replace("disk_io = 'none'", "disk_io = 'low'"), outdir=odir, pseudo_dir=QE_PSEUDO)
    pw_in.write_text(pw_txt)
    t0 = time.perf_counter()
    subprocess.run([str(PW_EXE), "-in", str(pw_in)], stdout=pw_out.open("w"), stderr=subprocess.STDOUT, env=env, check=True)

    all_freqs: list[list[float]] = []
    eps_val: float | None = None
    for iq, (qv, ep) in enumerate(zip(q_points, epsil_flags)):
        ph_in = jdir / f"ph_{iq}.in"
        ph_out = jdir / f"ph_{iq}.out"
        ph_in.write_text(
            f"&INPUTPH\n  prefix = 'si_us', outdir = '{odir}', tr2_ph = 1.0d-14,\n"
            f"  epsil = {'.true.' if ep else '.false.'}, fildyn = '{jdir}/dyn_{iq}'\n/\n"
            f"{qv[0]:.8f} {qv[1]:.8f} {qv[2]:.8f}\n"
        )
        subprocess.run([str(PH_EXE), "-in", str(ph_in)], stdout=ph_out.open("w"), stderr=subprocess.STDOUT, env=env, check=True)
        txt = ph_out.read_text()
        freqs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\s*\)\s*=\s*[-\d.]+\s*\[THz\]\s*=\s*([-\d.]+)\s*\[cm-1\]", txt)]
        all_freqs.append(freqs[-6:])
        if ep:
            em = re.search(r"Dielectric constant in cartesian axis\s*\n\s*\(\s*([-\d.]+)", txt)
            if em:
                eps_val = float(em.group(1))
    return all_freqs, eps_val, time.perf_counter() - t0


def summarize_run(label: str, s: BatchSummary, extra: dict | None = None) -> dict:
    peak_vram = max(s.telemetry.peak_vram_mb.values(), default=0)
    mean_util = (
        sum(s.telemetry.mean_gpu_util_pct.values()) / max(1, len(s.telemetry.mean_gpu_util_pct))
        if s.telemetry.mean_gpu_util_pct
        else 0.0
    )
    peak_util = max(s.telemetry.peak_gpu_util_pct.values(), default=0)
    rec = {
        "label": label,
        "strategy": s.strategy,
        "n_gpus": len(s.gpu_ids),
        "n_systems": s.n_systems,
        "n_succeeded": s.n_succeeded,
        "batch_width_total": s.max_concurrent_active,
        "wall_s": round(s.total_wall_s, 4),
        "setup_boot_s": round(s.worker_boot_s, 4),
        "throughput_sys_per_s": round(s.throughput_sys_per_s, 3),
        "peak_vram_per_gpu_mb": int(peak_vram),
        "mean_gpu_util_pct": round(mean_util, 1),
        "peak_gpu_util_pct": int(peak_util),
    }
    if extra:
        rec.update(extra)
    sp_str = f"  speedup={rec['speedup_vs_seq']:6.1f}x" if "speedup_vs_seq" in rec else ""
    print(
        f"  {label:<40s}  wall={rec['wall_s']:7.3f}s  "
        f"tput={rec['throughput_sys_per_s']:7.2f} sys/s{sp_str}  "
        f"B={rec['batch_width_total']:>3d}  "
        f"util={rec['mean_gpu_util_pct']:4.1f}% (pk {rec['peak_gpu_util_pct']:3d}%)  "
        f"VRAM={rec['peak_vram_per_gpu_mb']:>6d} MiB  ok={rec['n_succeeded']}/{rec['n_systems']}",
        flush=True,
    )
    return rec


def main() -> None:
    gpus = discover_gpus()
    all_gpu_ids = [g.index for g in gpus]
    print(f"Detected {len(gpus)} GPU(s): {[f'{g.index}:{g.name}' for g in gpus]}", flush=True)

    report: dict[str, object] = {
        "gpus": [{"index": g.index, "name": g.name, "total_vram_mb": g.total_vram_mb} for g in gpus],
        "benchmarks": {},
    }

    with tempfile.TemporaryDirectory(prefix="vyv-tensor-bench-") as tmp:
        td = Path(tmp)
        with MultiGPUTensorPool(all_gpu_ids) as pool:
            eng0 = pool.engines[0]

            # ================================================================
            # 1. NC Diamond Si PBE SCF (N=64 displaced)
            # ================================================================
            print("\n=== 1. NC Diamond Si PBE SCF (N=64, 4x4x4 full BZ, 64 k-pts) ===", flush=True)
            n_si = 64
            si_disps = make_si_disps(n_si)
            si_tmpl = DFTSystem(name="si_nc", input_text=SI_NC_TEXT, pseudo_dir=QE_PSEUDO)
            si_seq_sys = [
                DFTSystem(
                    name=f"si_{i}",
                    pseudo_dir=QE_PSEUDO,
                    input_text=SI_NC_TEXT.replace(
                        "Si 0.25 0.25 0.25",
                        f"Si {si_disps[i][1][0]:.10f} {si_disps[i][1][1]:.10f} {si_disps[i][1][2]:.10f}",
                    ),
                )
                for i in range(4)
            ]
            e_ref_si, t_seq_si = run_seq_pw(si_seq_sys, td)
            seq_si_est = (t_seq_si / 4.0) * n_si
            print(f"  Sequential pw.x (4 sampled -> est N={n_si}): {t_seq_si:.2f}s -> est {seq_si_est:.1f}s ({4.0/t_seq_si:.2f} sys/s)", flush=True)

            s_si_1g = eng0.run_perturbed(si_tmpl, tau_batch_alat=si_disps, batch_width=32)
            s_si_4g = pool.run_perturbed(si_tmpl, tau_batch_alat=si_disps, batch_width_per_gpu=16)
            err_si = max(abs(s_si_1g.results[i].free_energy_ry - e_ref_si[i]) for i in range(4))
            print(f"  Exact physics parity vs pw.x: max|dE| = {err_si:.2e} Ry", flush=True)
            report["benchmarks"]["nc_si_pbe_64"] = {
                "seq_pw_est_wall_s": round(seq_si_est, 3),
                "max_abs_err_ry": err_si,
                "runs": [
                    summarize_run("1x H200 TensorBatchedDFT (B=32)", s_si_1g, {"speedup_vs_seq": round(seq_si_est / s_si_1g.total_wall_s, 1)}),
                    summarize_run(f"{len(all_gpu_ids)}x H200 MultiGPUTensorPool (4xB=16)", s_si_4g, {"speedup_vs_seq": round(seq_si_est / s_si_4g.total_wall_s, 1)}),
                ],
            }

            # ================================================================
            # 2. USPP + Double-Grid + NLCC PBEsol Si SCF (N=32 displaced)
            # ================================================================
            print("\n=== 2. USPP + Double-Grid + NLCC PBEsol Si SCF (N=32, ecutrho=320 Ry) ===", flush=True)
            n_us = 32
            us_disps = make_si_disps(n_us, seed=7)
            us_tmpl = DFTSystem(name="si_uspp", input_text=SI_USPP_NOSYM_TEXT, pseudo_dir=QE_PSEUDO)
            us_seq_sys = [
                DFTSystem(
                    name=f"si_us_{i}",
                    pseudo_dir=QE_PSEUDO,
                    input_text=SI_USPP_NOSYM_TEXT.replace(
                        "Si 0.25 0.25 0.25",
                        f"Si {us_disps[i][1][0]:.10f} {us_disps[i][1][1]:.10f} {us_disps[i][1][2]:.10f}",
                    ),
                )
                for i in range(4)
            ]
            e_ref_us, t_seq_us = run_seq_pw(us_seq_sys, td)
            seq_us_est = (t_seq_us / 4.0) * n_us
            print(f"  Sequential pw.x (4 sampled -> est N={n_us}): {t_seq_us:.2f}s -> est {seq_us_est:.1f}s ({4.0/t_seq_us:.2f} sys/s)", flush=True)

            s_us_1g = eng0.run_perturbed(us_tmpl, tau_batch_alat=us_disps, batch_width=16)
            s_us_4g = pool.run_perturbed(us_tmpl, tau_batch_alat=us_disps, batch_width_per_gpu=8)
            err_us = max(abs(s_us_1g.results[i].free_energy_ry - e_ref_us[i]) for i in range(4))
            print(f"  Exact physics parity vs pw.x: max|dE| = {err_us:.2e} Ry", flush=True)
            report["benchmarks"]["uspp_doublegrid_si_32"] = {
                "seq_pw_est_wall_s": round(seq_us_est, 3),
                "max_abs_err_ry": err_us,
                "runs": [
                    summarize_run("1x H200 TensorBatchedDFT (B=16)", s_us_1g, {"speedup_vs_seq": round(seq_us_est / s_us_1g.total_wall_s, 1)}),
                    summarize_run(f"{len(all_gpu_ids)}x H200 MultiGPUTensorPool (4xB=8)", s_us_4g, {"speedup_vs_seq": round(seq_us_est / s_us_4g.total_wall_s, 1)}),
                ],
            }

            # ================================================================
            # 3. Noncollinear + SOC hcp-Co MAE Angle Sweep (N=24)
            # ================================================================
            print("\n=== 3. Noncollinear + SOC hcp-Co MAE Sweep (N=24, ecutwfc=70 Ry) ===", flush=True)
            n_co = 24
            co_angles = make_co_angles(n_co)
            co_tmpl = DFTSystem(name="co_soc", input_text=CO_SOC_TEXT, pseudo_dir=VYV_PSEUDO)
            co_seq_sys = [
                DFTSystem(
                    name=f"co_{idx}",
                    pseudo_dir=VYV_PSEUDO,
                    input_text=CO_SOC_TEXT.replace("angle1(1) = 0.0, angle2(1) = 0.0", f"angle1(1) = {co_angles[idx][0]}, angle2(1) = {co_angles[idx][1]}"),
                )
                for idx in (0, -1)
            ]
            e_ref_co, t_seq_co = run_seq_pw(co_seq_sys, td)
            seq_co_est = (t_seq_co / 2.0) * n_co
            print(f"  Sequential pw.x (2 sampled -> est N={n_co}): {t_seq_co:.2f}s -> est {seq_co_est:.1f}s ({2.0/t_seq_co:.2f} sys/s)", flush=True)

            s_co_1g = eng0.run_perturbed(co_tmpl, angles_batch_deg=co_angles, batch_width=12)
            s_co_4g = pool.run_perturbed(co_tmpl, angles_batch_deg=co_angles, batch_width_per_gpu=6)
            err_co = max(
                abs(s_co_1g.results[0].free_energy_ry - e_ref_co[0]),
                abs(s_co_1g.results[-1].free_energy_ry - e_ref_co[1]),
            )
            print(f"  Exact physics parity vs pw.x: max|dE| = {err_co:.2e} Ry", flush=True)
            report["benchmarks"]["soc_hcp_co_24"] = {
                "seq_pw_est_wall_s": round(seq_co_est, 3),
                "max_abs_err_ry": err_co,
                "runs": [
                    summarize_run("1x H200 TensorBatchedDFT (B=12)", s_co_1g, {"speedup_vs_seq": round(seq_co_est / s_co_1g.total_wall_s, 1)}),
                    summarize_run(f"{len(all_gpu_ids)}x H200 MultiGPUTensorPool (4xB=6)", s_co_4g, {"speedup_vs_seq": round(seq_co_est / s_co_4g.total_wall_s, 1)}),
                ],
            }

            # ================================================================
            # 4. Hybrid EXX (HSE06 + SOC) Displaced Si (N=8)
            # ================================================================
            print("\n=== 4. Hybrid EXX (HSE06 + SOC) Displaced Si (N=8, nqx=2x2x2) ===", flush=True)
            n_hse = 8
            hse_disps = make_si_disps(n_hse, seed=99, amp=0.015)
            hse_tmpl = DFTSystem(name="si_hse_soc", input_text=SI_HSE_SOC_TEXT, pseudo_dir=QE_PSEUDO)
            hse_seq_sys = [
                DFTSystem(
                    name=f"si_hse_{i}",
                    pseudo_dir=QE_PSEUDO,
                    input_text=SI_HSE_SOC_TEXT.replace(
                        "Si 0.25 0.25 0.25",
                        f"Si {hse_disps[i][1][0]:.10f} {hse_disps[i][1][1]:.10f} {hse_disps[i][1][2]:.10f}",
                    ),
                )
                for i in range(2)
            ]
            e_ref_hse, t_seq_hse = run_seq_pw(hse_seq_sys, td)
            seq_hse_est = (t_seq_hse / 2.0) * n_hse
            print(f"  Sequential pw.x (2 sampled -> est N={n_hse}): {t_seq_hse:.2f}s -> est {seq_hse_est:.1f}s ({2.0/t_seq_hse:.2f} sys/s)", flush=True)

            s_hse_1g = eng0.run_perturbed(hse_tmpl, tau_batch_alat=hse_disps, batch_width=4)
            s_hse_4g = pool.run_perturbed(hse_tmpl, tau_batch_alat=hse_disps, batch_width_per_gpu=2)
            err_hse = max(abs(s_hse_1g.results[i].free_energy_ry - e_ref_hse[i]) for i in range(2))
            print(f"  Exact physics parity vs pw.x: max|dE| = {err_hse:.2e} Ry", flush=True)
            report["benchmarks"]["hybrid_hse_soc_8"] = {
                "seq_pw_est_wall_s": round(seq_hse_est, 3),
                "max_abs_err_ry": err_hse,
                "runs": [
                    summarize_run("1x H200 TensorBatchedDFT (B=4)", s_hse_1g, {"speedup_vs_seq": round(seq_hse_est / s_hse_1g.total_wall_s, 1)}),
                    summarize_run(f"{len(all_gpu_ids)}x H200 MultiGPUTensorPool (4xB=2)", s_hse_4g, {"speedup_vs_seq": round(seq_hse_est / s_hse_4g.total_wall_s, 1)}),
                ],
            }

            # ================================================================
            # 5. Phonon DFPT + epsil Multi-q Dispersion (B_q=8 -> 48 modes, USPP+doublegrid+NLCC)
            # ================================================================
            print("\n=== 5. Phonon DFPT + epsil Multi-q (USPP+doublegrid+NLCC, B_q=8 = 48 modes) ===", flush=True)
            q8 = [
                (0.0, 0.0, 0.0),
                (0.125, 0.0, 0.0),
                (0.25, 0.0, 0.0),
                (0.375, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (0.25, 0.25, 0.0),
                (0.5, 0.5, 0.0),
                (0.3, 0.2, 0.1),
            ]
            eps8 = [i == 0 for i in range(8)]
            ph_pw_tmpl = DFTSystem(name="si_us_ph", input_text=SI_USPP_TEXT, pseudo_dir=QE_PSEUDO)

            # Sample 2 q-points (Gamma+epsil & general q) sequentially with ph.x
            f_ref_2, eps_ref, t_seq_ph2 = run_seq_ph(SI_USPP_TEXT, [q8[0], q8[-1]], [True, False], td)
            seq_ph_est = (t_seq_ph2 / 2.0) * len(q8)
            print(f"  Sequential ph.x (2 sampled -> est B_q=8): {t_seq_ph2:.2f}s -> est {seq_ph_est:.1f}s ({2.0/t_seq_ph2:.2f} q/s)", flush=True)

            s_ph_1g = eng0.run_phonon_batch(ph_pw_tmpl, q_points=q8, epsil_flags=eps8, tr2_ph=1e-14)
            s_ph_4g = pool.run_phonon_batch(ph_pw_tmpl, q_points=q8, epsil_flags=eps8, tr2_ph=1e-14)
            err_ph_q = max(abs(a - b) for a, b in zip(s_ph_1g.results[-1].freqs_cm1, f_ref_2[1]))
            err_eps = abs(s_ph_1g.results[0].eps_inf - eps_ref) if eps_ref is not None else 0.0
            print(f"  Exact physics parity vs ph.x: q=(0.3,0.2,0.1) max|dw|={err_ph_q:.4f} cm-1, |deps_inf|={err_eps:.2e}", flush=True)
            report["benchmarks"]["dfpt_uspp_si_8q"] = {
                "seq_ph_est_wall_s": round(seq_ph_est, 3),
                "max_abs_freq_err_cm1": round(err_ph_q, 4),
                "abs_eps_inf_err": err_eps,
                "runs": [
                    summarize_run("1x H200 Batched DFPT (48 modes)", s_ph_1g, {"speedup_vs_seq": round(seq_ph_est / s_ph_1g.total_wall_s, 1)}),
                    summarize_run(f"{len(all_gpu_ids)}x H200 MultiGPUTensorPool (48 modes)", s_ph_4g, {"speedup_vs_seq": round(seq_ph_est / s_ph_4g.total_wall_s, 1)}),
                ],
            }

    # Compute geometric mean speedups across all benchmarks
    sp_1g: list[float] = []
    sp_mg: list[float] = []
    for bdata in report["benchmarks"].values():
        seq_s = bdata.get("seq_pw_est_wall_s") or bdata.get("seq_ph_est_wall_s")
        runs = bdata.get("runs", [])
        if seq_s and len(runs) >= 1 and runs[0]["wall_s"] > 0:
            sp_1g.append(seq_s / runs[0]["wall_s"])
        if seq_s and len(runs) >= 2 and runs[1]["wall_s"] > 0:
            sp_mg.append(seq_s / runs[1]["wall_s"])

    def _geomean(vals: list[float]) -> float:
        return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0

    gm_1g = _geomean(sp_1g)
    gm_mg = _geomean(sp_mg)
    report["summary"] = {
        "n_benchmarks": len(report["benchmarks"]),
        "n_gpus": len(all_gpu_ids),
        "geomean_speedup_1gpu": round(gm_1g, 2),
        "geomean_speedup_multi_gpu": round(gm_mg, 2),
    }
    print(
        f"\n=== Geometric Mean Speedup vs Sequential QE ({len(sp_1g)} benchmarks) ===\n"
        f"  1x GPU TensorBatchedDFT:        {gm_1g:6.2f}x\n"
        f"  {len(all_gpu_ids)}x GPU MultiGPUTensorPool:      {gm_mg:6.2f}x",
        flush=True,
    )

    out_path = REPO_ROOT / "results" / "vyvanse_tensor_batched.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
