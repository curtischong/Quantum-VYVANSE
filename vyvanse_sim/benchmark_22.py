"""The 22-system Quantum-VYVANSE benchmark suite & sequential-vs-parallel verifier.

Covers all 22 benchmark systems documented in README.md:
  - Group 1 (9 systems): Noncollinear + SOC SCF (hcp-Co, YCo5, YFe11Ti, Fe32, Fe64)
  - Group 2 (6 systems): Noncollinear + SOC HSE06+SOC hybrids (Si, Au, MoS2, hcp-Co)
  - Group 3 (7 systems): Collinear HSE06, Collinear Fe16 PBE, & Si ph.x DFPT (Gamma + q)
    (with si_pw automatically scheduled as the DAG prerequisite for both ph.x runs)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import qe_verifier as qv

from vyvanse_sim.batcher import InFlightDFTBatcher
from vyvanse_sim.runners import run_batch, run_sequential, summary_to_dict
from vyvanse_sim.types import BatchConfig, BatchSummary, DFTResult, DFTSystem


def _build_fe16_col_pbe(pseudo_dir: Path) -> str:
    cell, atoms = qv.build_bcc_fe_supercell(2, 2, 2)
    cell_lines = "\n".join(f"  {r[0]:18.15f} {r[1]:18.15f} {r[2]:18.15f}" for r in cell)
    atom_lines = "\n".join(f"  {sym:<3s} {p[0]:18.15f} {p[1]:18.15f} {p[2]:18.15f}" for sym, p in atoms)
    return f"""&CONTROL
  calculation = 'scf',
  prefix = 'fe16_col',
  outdir = './out',
  pseudo_dir = '{pseudo_dir}',
  disk_io = 'none',
  verbosity = 'low',
/
&SYSTEM
  ibrav = 0,
  nat = {len(atoms)},
  ntyp = 1,
  ecutwfc = 80.0,
  ecutrho = 320.0,
  nspin = 2,
  starting_magnetization(1) = 0.45,
  occupations = 'smearing',
  smearing = 'fd',
  degauss = {qv.DEGAUSS_300K_RY:.12f},
/
&ELECTRONS
  conv_thr = 1.0d-8,
  electron_maxstep = 150,
  mixing_mode = 'plain',
  mixing_beta = 0.25,
/
ATOMIC_SPECIES
  Fe 55.84500 Fe.upf
CELL_PARAMETERS bohr
{cell_lines}
ATOMIC_POSITIONS crystal
{atom_lines}
K_POINTS automatic
  4 4 4 0 0 0
"""


def _build_si8_hse_us(pseudo_dir: Path) -> str:
    return f"""&CONTROL
  calculation = 'scf',
  prefix = 'si8_hse_us',
  outdir = './out',
  pseudo_dir = '{pseudo_dir}',
  disk_io = 'none',
  verbosity = 'low',
/
&SYSTEM
  ibrav = 1,
  celldm(1) = 10.261213,
  nat = 8,
  ntyp = 1,
  ecutwfc = 35.0,
  ecutrho = 280.0,
  input_dft = 'hse',
  nqx1 = 2,
  nqx2 = 2,
  nqx3 = 2,
  occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-8,
  mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si.pbesol-n-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
  Si 0.00 0.00 0.00
  Si 0.50 0.50 0.00
  Si 0.50 0.00 0.50
  Si 0.00 0.50 0.50
  Si 0.25 0.25 0.25
  Si 0.75 0.75 0.25
  Si 0.75 0.25 0.75
  Si 0.25 0.75 0.75
K_POINTS automatic
  4 4 4 0 0 0
"""


def build_22_systems(
    *,
    vyvanse_pseudo_dir: Path | None = None,
    qe_pseudo_dir: Path | None = None,
) -> list[DFTSystem]:
    """Construct all 22 Quantum-VYVANSE benchmark systems (plus si_pw prerequisite)."""
    v_pseudo = vyvanse_pseudo_dir or (REPO_ROOT / "pseudos")
    q_pseudo = qe_pseudo_dir or Path("/opt/qe-vyvanse/pseudo")

    systems: list[DFTSystem] = []

    # ------------------------------------------------------------------
    # Group 1: 9 Noncollinear + Spin-Orbit Coupling SCF systems
    # ------------------------------------------------------------------
    soc_specs: list[tuple[str, float, float]] = [
        ("hcp_co_12", 0.0, 5.0),
        ("hcp_co_12", 90.0, 6.5),
        ("yco5_6", 0.0, 9.0),
        ("yco5_6", 90.0, 12.5),
        ("yfe11ti_2", 0.0, 12.0),
        ("yco5_10", 0.0, 15.0),
        ("yfe11ti_4", 0.0, 26.0),
        ("fe32_soc", 0.0, 18.0),
        ("fe64_soc", 0.0, 82.0),
    ]
    for cname, ang, est_cost in soc_specs:
        spec = qv.get_case_spec(cname)
        ax_tag = "z" if abs(ang) < 1e-6 else f"a{int(ang)}"
        sys_name = f"{cname}_{ax_tag}"
        inp = qv.format_qe_input(
            prefix=sys_name,
            outdir="./out",
            pseudo_dir=str(v_pseudo),
            cell_bohr=spec["cell"],
            atoms=spec["atoms"],
            ecutwfc=spec["ecutwfc"],
            k_mesh=spec["k_mesh"],
            k_shifts=spec.get("k_shifts", (0, 0, 1)),
            nbnd=spec.get("nbnd"),
            angle1_deg=ang,
            conv_thr=spec.get("conv_thr", 1.0e-9),
            mixing_beta=spec.get("mixing_beta", 0.25),
        )
        systems.append(
            DFTSystem(
                name=sys_name,
                input_text=inp,
                program="pw",
                pseudo_dir=v_pseudo,
                estimated_cost=est_cost,
                group="soc_scf",
            )
        )

    # ------------------------------------------------------------------
    # Group 2: 6 Noncollinear + SOC Hybrid Functionals (HSE06 + SOC)
    # ------------------------------------------------------------------
    systems.append(
        DFTSystem(
            name="si_hse_soc_4k",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=4.5,
            group="nc_exx_soc",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'si_soc4', outdir = './out',
  pseudo_dir = '{q_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 50.0, ecutrho = 200.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2, occupations = 'fixed',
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
""",
        )
    )

    systems.append(
        DFTSystem(
            name="si_hse_soc_6k",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=5.2,
            group="nc_exx_soc",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'si_soc6', outdir = './out',
  pseudo_dir = '{q_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 50.0, ecutrho = 200.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2, occupations = 'fixed',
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
  6 6 6 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="au_hse_soc_4k",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=7.1,
            group="nc_exx_soc",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'au_soc', outdir = './out',
  pseudo_dir = '{q_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 7.71, nat = 1, ntyp = 1,
  ecutwfc = 60.0, ecutrho = 240.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2,
  occupations = 'smearing', smearing = 'mv', degauss = 0.01,
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.5,
/
ATOMIC_SPECIES
  Au 196.96657 Au_ONCV_PBE_FR_.upf
ATOMIC_POSITIONS alat
  Au 0.00 0.00 0.00
K_POINTS automatic
  4 4 4 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="mos2_1l_hse_soc",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=15.6,
            group="nc_exx_soc",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'mos2_soc', outdir = './out',
  pseudo_dir = '{q_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 4, celldm(1) = 6.017, celldm(3) = 4.40, nat = 3, ntyp = 2,
  ecutwfc = 50.0, ecutrho = 200.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 1, occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.5,
/
ATOMIC_SPECIES
  Mo 95.95 Mo-PBE.upf
  S  32.06 S-PBE.upf
ATOMIC_POSITIONS crystal
  Mo 0.3333333333 0.6666666667 0.5000000000
  S  0.6666666667 0.3333333333 0.3885000000
  S  0.6666666667 0.3333333333 0.6115000000
K_POINTS automatic
  6 6 1 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="co_hse_soc_mag",
            program="pw",
            pseudo_dir=v_pseudo,
            estimated_cost=17.7,
            group="nc_exx_soc",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'co_soc_mag', outdir = './out',
  pseudo_dir = '{v_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 0, nat = 2, ntyp = 1,
  ecutwfc = 60.0, ecutrho = 240.0, nbnd = 40,
  noncolin = .true., lspinorb = .true.,
  starting_magnetization(1) = 0.40, angle1(1) = 0.0, angle2(1) = 0.0,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 1,
  occupations = 'smearing', smearing = 'fd', degauss = 0.005,
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.25, electron_maxstep = 100,
/
ATOMIC_SPECIES
  Co 58.93319 Co.upf
CELL_PARAMETERS bohr
  4.737732372211417  0.000000000000000  0.000000000000000
 -2.368866186105709  4.102996591321452  0.000000000000000
  0.000000000000000  0.000000000000000  7.690240459079092
ATOMIC_POSITIONS crystal
  Co 0.333333333333333 0.666666666666667 0.25
  Co 0.666666666666667 0.333333333333333 0.75
K_POINTS automatic
  4 4 2 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="co_hse_soc_mag_q1",
            program="pw",
            pseudo_dir=v_pseudo,
            estimated_cost=5.6,
            group="nc_exx_soc",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'co_soc_mag_q1', outdir = './out',
  pseudo_dir = '{v_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 0, nat = 2, ntyp = 1,
  ecutwfc = 60.0, ecutrho = 240.0, nbnd = 40,
  noncolin = .true., lspinorb = .true.,
  starting_magnetization(1) = 0.40, angle1(1) = 0.0, angle2(1) = 0.0,
  input_dft = 'hse', nqx1 = 1, nqx2 = 1, nqx3 = 1,
  occupations = 'smearing', smearing = 'fd', degauss = 0.005,
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.25, electron_maxstep = 100,
/
ATOMIC_SPECIES
  Co 58.93319 Co.upf
CELL_PARAMETERS bohr
  4.737732372211417  0.000000000000000  0.000000000000000
 -2.368866186105709  4.102996591321452  0.000000000000000
  0.000000000000000  0.000000000000000  7.690240459079092
ATOMIC_POSITIONS crystal
  Co 0.333333333333333 0.666666666666667 0.25
  Co 0.666666666666667 0.333333333333333 0.75
K_POINTS automatic
  2 2 1 0 0 0
""",
        )
    )

    # ------------------------------------------------------------------
    # Group 3: 7 Collinear HSE06, Collinear Fe16 PBE, & Si ph.x DFPT
    # (+ si_pw prerequisite SCF for the two ph.x calculations)
    # ------------------------------------------------------------------
    systems.append(
        DFTSystem(
            name="si_hse_us_col",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=4.5,
            group="col_exx_pbe_ph",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'si_hse_us', outdir = './out',
  pseudo_dir = '{q_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 35.0, ecutrho = 280.0,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2, occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si.pbesol-n-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS automatic
  6 6 6 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="si8_hse_us_4k",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=21.0,
            group="col_exx_pbe_ph",
            input_text=_build_si8_hse_us(q_pseudo),
        )
    )

    systems.append(
        DFTSystem(
            name="si_hse_nc_10k",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=6.0,
            group="col_exx_pbe_ph",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'si_hse_nc10', outdir = './out',
  pseudo_dir = '{q_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 60.0, ecutrho = 240.0,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2, occupations = 'fixed',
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
  10 10 10 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="mos2_1l_hse_col",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=6.6,
            group="col_exx_pbe_ph",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'mos2_col', outdir = './out',
  pseudo_dir = '{q_pseudo}', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 4, celldm(1) = 6.017, celldm(3) = 4.40, nat = 3, ntyp = 2,
  ecutwfc = 50.0, ecutrho = 200.0,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 1, occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.5,
/
ATOMIC_SPECIES
  Mo 95.95 Mo-PBE.upf
  S  32.06 S-PBE.upf
ATOMIC_POSITIONS crystal
  Mo 0.3333333333 0.6666666667 0.5000000000
  S  0.6666666667 0.3333333333 0.3885000000
  S  0.6666666667 0.3333333333 0.6115000000
K_POINTS automatic
  6 6 1 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="fe16_col_pbe",
            program="pw",
            pseudo_dir=v_pseudo,
            estimated_cost=14.5,
            group="col_exx_pbe_ph",
            input_text=_build_fe16_col_pbe(v_pseudo),
        )
    )

    # Prerequisite SCF for the two Si ph.x DFPT runs
    systems.append(
        DFTSystem(
            name="si_pw_prereq",
            program="pw",
            pseudo_dir=q_pseudo,
            estimated_cost=2.4,
            group="prereq",
            input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'si', outdir = './out',
  pseudo_dir = '{q_pseudo}', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 30.0, ecutrho = 240.0, occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-12, mixing_beta = 0.7, electron_maxstep = 200,
/
ATOMIC_SPECIES
  Si 28.08550 Si.pbesol-n-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS automatic
  4 4 4 0 0 0
""",
        )
    )

    systems.append(
        DFTSystem(
            name="si_ph_gamma",
            program="ph",
            depends_on="si_pw_prereq",
            copy_outdir_from="si_pw_prereq",
            estimated_cost=3.5,
            group="col_exx_pbe_ph",
            input_text="""Si Gamma
&INPUTPH
  prefix = 'si'
  outdir = './out'
  fildyn = 'dyn'
  tr2_ph = 1.0d-14
  epsil = .true.
/
0.0000000000 0.0000000000 0.0000000000
""",
        )
    )

    systems.append(
        DFTSystem(
            name="si_ph_q",
            program="ph",
            depends_on="si_pw_prereq",
            copy_outdir_from="si_pw_prereq",
            estimated_cost=5.0,
            group="col_exx_pbe_ph",
            input_text="""Si q
&INPUTPH
  prefix = 'si'
  outdir = './out'
  fildyn = 'dyn'
  tr2_ph = 1.0d-14
/
0.3000000000 0.2000000000 0.1000000000
""",
        )
    )

    return systems


def geometric_mean(values: list[float]) -> float:
    """Compute geometric mean of positive finite floats (returns 0.0 if none)."""
    pos = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def verify_parity(
    seq_summary: BatchSummary,
    par_summary: BatchSummary,
    *,
    energy_tol_ry: float = 1.0e-6,
    freq_tol_cm1: float = 0.1,
) -> dict[str, object]:
    """Compare parallel multi-system results against sequential baseline for exact physics parity."""
    seq_map: dict[str, DFTResult] = {r.name: r for r in seq_summary.results}
    par_map: dict[str, DFTResult] = {r.name: r for r in par_summary.results}

    per_system: dict[str, dict[str, object]] = {}
    all_pass = True
    max_dE_ry = 0.0
    max_dfreq = 0.0
    seq_walls: list[float] = []
    par_walls: list[float] = []
    eff_speedups: list[float] = []
    eff_par = par_summary.effective_parallelism if par_summary.effective_parallelism > 0 else 1.0

    for name, sr in seq_map.items():
        pr = par_map[name]
        ok = sr.converged and pr.converged
        if sr.wall_s > 0.0 and pr.wall_s > 0.0:
            seq_walls.append(sr.wall_s)
            par_walls.append(pr.wall_s)
            eff_speedups.append(sr.wall_s / (pr.wall_s / eff_par))
        entry: dict[str, object] = {
            "seq_converged": sr.converged,
            "par_converged": pr.converged,
            "seq_wall_s": sr.wall_s,
            "par_wall_s": pr.wall_s,
        }
        if sr.free_energy_ry is not None and pr.free_energy_ry is not None:
            dE = abs(pr.free_energy_ry - sr.free_energy_ry)
            max_dE_ry = max(max_dE_ry, dE)
            entry["seq_energy_ry"] = sr.free_energy_ry
            entry["par_energy_ry"] = pr.free_energy_ry
            entry["abs_dE_ry"] = dE
            if dE > energy_tol_ry:
                ok = False
        if sr.freqs_cm1 is not None and pr.freqs_cm1 is not None:
            df = max(abs(a - b) for a, b in zip(sr.freqs_cm1, pr.freqs_cm1))
            max_dfreq = max(max_dfreq, df)
            entry["max_dfreq_cm1"] = round(df, 6)
            if df > freq_tol_cm1:
                ok = False
        if sr.eps_inf is not None and pr.eps_inf is not None:
            deps = abs(pr.eps_inf - sr.eps_inf)
            entry["abs_deps_inf"] = round(deps, 8)
            if deps > 1.0e-3:
                ok = False
        entry["pass"] = ok
        if not ok:
            all_pass = False
        per_system[name] = entry

    speedup = round(seq_summary.total_wall_s / par_summary.total_wall_s, 4) if par_summary.total_wall_s > 0 else 0.0
    return {
        "all_pass": all_pass,
        "speedup_vs_sequential": speedup,
        "geomean_effective_speedup": round(geometric_mean(eff_speedups), 4),
        "geomean_seq_wall_s": round(geometric_mean(seq_walls), 4),
        "geomean_par_wall_s": round(geometric_mean(par_walls), 4),
        "seq_total_wall_s": seq_summary.total_wall_s,
        "par_total_wall_s": par_summary.total_wall_s,
        "max_abs_dE_ry": max_dE_ry,
        "max_abs_dfreq_cm1": round(max_dfreq, 6),
        "per_system": per_system,
    }


def build_throughput_suite(
    n_systems: int = 64,
    *,
    vyvanse_pseudo_dir: Path | None = None,
    qe_pseudo_dir: Path | None = None,
) -> list[DFTSystem]:
    """Build a TorchSim-style high-throughput multi-material DFT screening batch."""
    all_22 = {
        s.name: s
        for s in build_22_systems(
            vyvanse_pseudo_dir=vyvanse_pseudo_dir,
            qe_pseudo_dir=qe_pseudo_dir,
        )
    }
    templates = [
        all_22["si_hse_soc_4k"],
        all_22["au_hse_soc_4k"],
        all_22["hcp_co_12_z"],
        all_22["hcp_co_12_a90"],
        all_22["co_hse_soc_mag_q1"],
        all_22["si_hse_soc_6k"],
        all_22["si_hse_us_col"],
        all_22["yco5_6_z"],
    ]
    batch: list[DFTSystem] = []
    for i in range(n_systems):
        t = templates[i % len(templates)]
        batch.append(
            DFTSystem(
                name=f"{t.name}_b{i:03d}",
                input_text=t.input_text,
                program=t.program,
                pseudo_dir=t.pseudo_dir,
                estimated_cost=t.estimated_cost,
                group=t.group,
                metadata={"template": t.name, "batch_idx": i},
            )
        )
    return batch


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Quantum-VYVANSE multi-system GPU batching.")
    ap.add_argument("--qe-bin-dir", type=Path, default=Path("/opt/qe-vyvanse/bin"))
    ap.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work" / "bench_22")
    ap.add_argument("--suite", choices=("22", "throughput"), default="22")
    ap.add_argument("--n-systems", type=int, default=64, help="System count for --suite throughput")
    ap.add_argument("--mode", choices=("sequential", "inflight", "binning", "both"), default="both")
    ap.add_argument("--gpus", default="", help="Optional comma-separated GPU indices (default: all GPUs)")
    ap.add_argument("--max-concurrent", type=int, default=None, help="Per-GPU concurrency cap (default: TorchSim auto)")
    ap.add_argument("--max-vram-frac", type=float, default=0.85)
    ap.add_argument("--no-mps", action="store_true")
    ap.add_argument("--no-direct-launch", action="store_true")
    ap.add_argument("--no-persistent", action="store_true")
    ap.add_argument("--warmup", action="store_true", help="Pre-warm persistent worker pool before timing batch")
    ap.add_argument("--no-tail-boost", action="store_true")
    ap.add_argument("--only", default="", help="Optional comma-separated subset of system names")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "vyvanse_multi_system_22.json")
    args = ap.parse_args()

    if args.suite == "throughput":
        systems = build_throughput_suite(args.n_systems)
    else:
        systems = build_22_systems()
        if args.only.strip():
            wanted = {x.strip() for x in args.only.split(",") if x.strip()}
            deps = {s.depends_on for s in systems if s.name in wanted and s.depends_on}
            wanted |= deps
            systems = [s for s in systems if s.name in wanted]

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()] if args.gpus.strip() else None

    base_cfg = BatchConfig(
        qe_bin_dir=args.qe_bin_dir,
        work_dir=args.work_dir,
        gpu_ids=gpu_ids,
        max_concurrent_per_gpu=args.max_concurrent,
        max_vram_fraction=args.max_vram_frac,
        use_mps=not args.no_mps,
        direct_launch=not args.no_direct_launch,
        persistent_workers=not args.no_persistent,
        enable_tail_boost=not args.no_tail_boost,
        verbose=True,
    )

    report: dict[str, object] = {
        "suite": args.suite,
        "n_benchmark_systems": sum(1 for s in systems if s.group != "prereq"),
        "n_total_jobs_with_prereq": len(systems),
        "system_names": [s.name for s in systems],
    }

    seq_summary: BatchSummary | None = None
    par_summary: BatchSummary | None = None

    if args.mode in ("sequential", "both"):
        print(f"\n=== Running SEQUENTIAL baseline ({len(systems)} jobs) ===", flush=True)
        seq_cfg = BatchConfig(
            qe_bin_dir=base_cfg.qe_bin_dir,
            work_dir=args.work_dir / "sequential",
            gpu_ids=gpu_ids[:1] if gpu_ids else None,
            max_concurrent_per_gpu=1,
            use_mps=False,
            direct_launch=False,
            persistent_workers=False,
            enable_tail_boost=False,
            verbose=True,
        )
        seq_summary = run_sequential(systems, seq_cfg)
        report["sequential"] = summary_to_dict(seq_summary)
        print(
            f"SEQUENTIAL DONE: {seq_summary.n_succeeded}/{seq_summary.n_systems} converged in "
            f"{seq_summary.total_wall_s:.2f}s | mean GPU util={seq_summary.telemetry.mean_gpu_util_pct} | "
            f"peak VRAM={seq_summary.telemetry.peak_vram_mb} MiB",
            flush=True,
        )

    if args.mode in ("inflight", "binning", "both"):
        strat = "binning" if args.mode == "binning" else "inflight"
        conc_label = str(args.max_concurrent) if args.max_concurrent is not None else "auto"
        print(
            f"\n=== Running MULTI-SYSTEM {strat.upper()} ({len(systems)} jobs, max_conc={conc_label}, "
            f"persistent={base_cfg.persistent_workers}, gpus={gpu_ids or 'all'}) ===",
            flush=True,
        )
        par_cfg = BatchConfig(
            qe_bin_dir=base_cfg.qe_bin_dir,
            work_dir=args.work_dir / strat,
            gpu_ids=gpu_ids,
            max_concurrent_per_gpu=args.max_concurrent,
            max_vram_fraction=args.max_vram_frac,
            use_mps=not args.no_mps,
            direct_launch=not args.no_direct_launch,
            persistent_workers=not args.no_persistent,
            enable_tail_boost=not args.no_tail_boost,
            strategy=strat,
            verbose=True,
        )
        if args.warmup and strat == "inflight":
            with InFlightDFTBatcher(par_cfg) as batcher:
                boot_s = batcher.warmup(systems=systems)
                print(f"Pre-warmed persistent GPU worker pool in {boot_s:.2f}s", flush=True)
                par_summary = batcher.run(systems)
                par_summary.worker_boot_s = round(boot_s, 4)
        else:
            par_summary = run_batch(systems, par_cfg)
        report[strat] = summary_to_dict(par_summary)
        print(
            f"{strat.upper()} DONE: {par_summary.n_succeeded}/{par_summary.n_systems} converged in "
            f"{par_summary.total_wall_s:.2f}s (max_active={par_summary.max_concurrent_active}, "
            f"{par_summary.throughput_sys_per_s:.2f} sys/s) | "
            f"mean GPU util={par_summary.telemetry.mean_gpu_util_pct} | "
            f"peak VRAM={par_summary.telemetry.peak_vram_mb} MiB",
            flush=True,
        )

    if seq_summary is not None and par_summary is not None:
        parity = verify_parity(seq_summary, par_summary)
        report["comparison"] = parity
        print(
            f"\n=== COMPARISON ===\n"
            f"  Sequential wall: {parity['seq_total_wall_s']:.2f} s "
            f"(geomean/sys={parity['geomean_seq_wall_s']:.2f} s)\n"
            f"  Parallel wall:   {parity['par_total_wall_s']:.2f} s "
            f"(geomean/sys={parity['geomean_par_wall_s']:.2f} s)\n"
            f"  End-to-end speedup: {parity['speedup_vs_sequential']:.2f}x | "
            f"Geomean effective speedup: {parity['geomean_effective_speedup']:.2f}x\n"
            f"  All converged & parity PASS: {parity['all_pass']} "
            f"(max |dE| = {parity['max_abs_dE_ry']:.2e} Ry, max |dfreq| = {parity['max_abs_dfreq_cm1']:.4f} cm^-1)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
