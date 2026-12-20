"""Unit tests for vyvanse_sim multi-system DFT scheduler, parser, and memory estimator."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vyvanse_sim.batcher import _QueuedJob, _compute_priorities, to_constant_volume_bins
from vyvanse_sim.benchmark_22 import build_22_systems
from vyvanse_sim.memory import estimate_resources
from vyvanse_sim.parser import detect_oom, parse_qe_duration, parse_qe_output
from vyvanse_sim.types import DFTSystem


def test_build_22_systems_structure() -> None:
    systems = build_22_systems()
    bench = [s for s in systems if s.group != "prereq"]
    assert len(bench) == 22
    assert len({s.name for s in systems}) == len(systems)

    by_name = {s.name: s for s in systems}
    assert by_name["si_ph_gamma"].depends_on == "si_pw_prereq"
    assert by_name["si_ph_q"].depends_on == "si_pw_prereq"
    assert by_name["si_ph_gamma"].program == "ph"
    assert by_name["si_ph_q"].program == "ph"


def test_memory_estimator_scales_with_system_size() -> None:
    systems = {s.name: s for s in build_22_systems()}
    est_si = estimate_resources(systems["si_hse_soc_4k"], multi_slots=4)
    est_co = estimate_resources(systems["hcp_co_12_z"], multi_slots=4)
    est_fe64 = estimate_resources(systems["fe64_soc_z"], multi_slots=1)

    assert est_si.is_hybrid and est_si.noncolin
    assert est_co.noncolin and not est_co.is_hybrid
    assert est_fe64.estimated_vram_mb > est_co.estimated_vram_mb
    assert est_fe64.estimated_cost > est_si.estimated_cost
    assert est_fe64.compute_slots == 2
    assert est_si.compute_slots == 1
    assert est_co.compute_slots == 1


def test_critical_path_priorities_and_cycle_detection() -> None:
    s_pre = DFTSystem(name="pre", input_text="&SYSTEM\n nat=2\n/", estimated_cost=2.0)
    s_dep = DFTSystem(name="dep", input_text="&INPUTPH\n/", program="ph", depends_on="pre", estimated_cost=5.0)
    s_big = DFTSystem(name="big", input_text="&SYSTEM\n nat=64\n/", estimated_cost=80.0)

    systems = [s_pre, s_dep, s_big]
    ests = {s.name: estimate_resources(s) for s in systems}
    prios = _compute_priorities(systems, ests)

    assert prios["pre"] > prios["big"] > prios["dep"]

    cyc_a = DFTSystem(name="a", input_text="&SYSTEM\n/", depends_on="b")
    cyc_b = DFTSystem(name="b", input_text="&SYSTEM\n/", depends_on="a")
    with pytest.raises(ValueError, match="cycle"):
        _compute_priorities([cyc_a, cyc_b], {s.name: estimate_resources(s) for s in (cyc_a, cyc_b)})


def test_constant_volume_bin_packing() -> None:
    jobs = [
        _QueuedJob(i, DFTSystem(name=f"s{i}", input_text=""), estimate_resources(DFTSystem(name=f"s{i}", input_text="")), float(i), v)
        for i, v in enumerate([6000, 5000, 4000, 3000, 2000])
    ]
    bins = to_constant_volume_bins(jobs, max_volume=10000, max_items_per_bin=3)
    assert len(bins) == 2
    for b in bins:
        assert sum(j.vram_mb for j in b) <= 10000
        assert len(b) <= 3


def test_parsers_pw_ph_and_oom() -> None:
    assert parse_qe_duration("1m24.42s") == 84.42
    assert parse_qe_duration("3.42s") == 3.42
    assert detect_oom("terminate called: cudaErrorMemoryAllocation")

    pw_sample = """
!    total energy              =    -612.06571122 Ry
     the Fermi energy is    18.7513 ev
     total magnetization       =    -0.00     0.00     3.35 Bohr mag/cell
     absolute magnetization    =     3.71 Bohr mag/cell
     convergence has been achieved in  10 iterations
     PWSCF        :      7.32s CPU      3.20s WALL
   JOB DONE.
"""
    r_pw = parse_qe_output(pw_sample, name="co", program="pw", returncode=0, wall_s=4.5)
    assert r_pw.converged
    assert r_pw.free_energy_ry == -612.06571122
    assert r_pw.scf_iters == 10
    assert r_pw.qe_wall_s == 3.2
    assert r_pw.total_mag_mub == [0.0, 0.0, 3.35]

    ph_sample = """
          Dielectric constant in cartesian axis

          (      24.832658948       0.000000000       0.000000000 )
     freq (    1) =      -0.583780 [THz] =     -19.472786 [cm-1]
     freq (    6) =      15.568541 [THz] =     519.310602 [cm-1]
     PHONON       :       2.10s CPU       2.41s WALL
   JOB DONE.
"""
    r_ph = parse_qe_output(ph_sample, name="si_ph", program="ph", returncode=0, wall_s=3.3)
    assert r_ph.converged
    assert r_ph.eps_inf == 24.832658948
    assert r_ph.freqs_cm1 == [-19.472786, 519.310602]
    assert r_ph.qe_wall_s == 2.41
