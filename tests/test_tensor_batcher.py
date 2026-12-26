"""Unit and GPU integration tests for TorchSim-style TensorBatchedDFT & MultiGPUTensorPool.

Covers ALL physics modes natively in true `[B, ...]` GPU tensors (ZERO MPS):
  1. NC LDA/PBE SCF (displaced batch + 1-GPU vs multi-GPU parity)
  2. USPP + Double-Grid + NLCC SCF (equilibrium + displaced batch + QE reference parity)
  3. Noncollinear + SOC SCF (spin-angle sweep)
  4. Hybrid EXX (HSE06 + PBE0, NC & USPP+double-grid + QE reference parity)
  5. Phonon DFPT + macroscopic dielectric tensor epsil (NC & USPP, Gamma + q + multi-q 4-GPU parity)
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:
    pytest = None


def _skip(reason: str) -> None:
    if pytest is not None:
        pytest.skip(reason)
    raise RuntimeError(f"SKIP: {reason}")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vyvanse_sim.gpu import discover_gpus
from vyvanse_sim.relax import run_relax_batch
from vyvanse_sim.runners import run_perturbed_batch, run_phonon_batch, run_tensor_batch
from vyvanse_sim.tensor_batcher import (
    MAX_FFT_GROWTH,
    ExportedSystem,
    MultiGPUTensorPool,
    SystemBucket,
    TensorBatchedDFT,
    VYV1Header,
    _fast_check_pw_eligible,
    choose_batch_width,
    make_buckets,
    padded_header,
    shard_buckets,
)
from vyvanse_sim.types import DFTSystem

QE_PSEUDO = Path("/opt/qe-vyvanse/pseudo")
VYV_PSEUDO = REPO_ROOT / "pseudos"


def _make_si_nc_template(k_mesh: tuple[int, int, int] = (3, 3, 3)) -> DFTSystem:
    k1, k2, k3 = k_mesh
    return DFTSystem(
        name="si_nc_tmpl",
        pseudo_dir=QE_PSEUDO,
        input_text=f"""&CONTROL
  calculation = 'scf',
  prefix = 'si',
  outdir = './out',
  pseudo_dir = '{QE_PSEUDO}',
  disk_io = 'none',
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
  {k1} {k2} {k3} 0 0 0
""",
    )


def _make_si_uspp_template() -> DFTSystem:
    """USPP + double-grid + NLCC + PBEsol diamond Si (exact QE si_pw_prereq)."""
    return DFTSystem(
        name="si_pw_prereq",
        pseudo_dir=QE_PSEUDO,
        input_text=f"""&CONTROL
  calculation = 'scf',
  prefix = 'si_ph',
  outdir = './out',
  pseudo_dir = '{QE_PSEUDO}',
  disk_io = 'none',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 30.0, ecutrho = 240.0,
  occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-12, mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si.pbesol-n-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS automatic
  4 4 4 0 0 0
""",
    )


def _make_si_hse_soc_template() -> DFTSystem:
    """Noncollinear + SOC HSE06 hybrid Si (exact QE si_hse_soc_4k)."""
    return DFTSystem(
        name="si_hse_soc_4k",
        pseudo_dir=QE_PSEUDO,
        input_text=f"""&CONTROL
  calculation = 'scf',
  prefix = 'si_soc4',
  outdir = './out',
  pseudo_dir = '{QE_PSEUDO}',
  disk_io = 'none',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 50.0, ecutrho = 200.0,
  noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2,
  occupations = 'fixed',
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


def _make_co_soc_template() -> DFTSystem:
    """Noncollinear + SOC ferromagnetic hcp-Co."""
    return DFTSystem(
        name="co_soc_tmpl",
        pseudo_dir=VYV_PSEUDO,
        input_text=f"""&CONTROL
  calculation = 'scf',
  prefix = 'co',
  outdir = './out',
  pseudo_dir = '{VYV_PSEUDO}',
  disk_io = 'none',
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
  conv_thr = 1.0d-9, mixing_beta = 0.3,
/
ATOMIC_SPECIES
  Co 58.933 Co.upf
ATOMIC_POSITIONS (crystal)
  Co 0.3333333333 0.6666666667 0.25
  Co 0.6666666667 0.3333333333 0.75
K_POINTS (automatic)
  4 4 3 0 0 1
""",
    )


def _make_header() -> VYV1Header:
    return VYV1Header(
        nr1=24, nr2=24, nr3=24, nnr=13824,
        nr1s=24, nr2s=24, nr3s=24, nnr_s=13824,
        ngm=4500, ngms=4500, gstart=2, ngl=400,
        nat=2, nsp=1, nspin=1, npol=1,
        domag=0, noncolin=0, lspinorb=0, okvan=0,
        gamma_only=0, doublegrid=0,
        nks=27, npwx=350, nbnd=8, nkb=16, nhm=8,
        lgauss=0, ngauss=0, niter=100, nmix=8,
        nsym=1, iexch=1, icorr=4, igcx=3, igcc=4,
        is_hybrid=0, colin_mag=0, lsign=0,
        alat=10.26, omega=270.0, nelec=8.0, conv_thr=1e-10,
        ecutwfc=40.0, ecutrho=160.0,
        at=(-0.5, 0.0, 0.5, 0.0, 0.5, 0.5, -0.5, 0.5, 0.0),
        ityp=(0, 0),
    )


def test_header_bucket_key_and_auto_batch_width() -> None:
    hdr = _make_header()
    assert hdr.is_supported
    assert hdr.unsupported_reason == ""
    assert hdr.estimate_per_slot_bytes() > 0
    b = choose_batch_width(hdr, n_total=256, gpu_total_vram_mb=143771)
    assert 32 <= b <= 128

    # USPP + double-grid and Hybrid EXX (HSE06, igcx=12) are both natively supported!
    hdr_uspp = VYV1Header(**{**hdr.__dict__, "okvan": 1, "doublegrid": 1})
    assert hdr_uspp.is_supported
    hdr_hse = VYV1Header(**{**hdr.__dict__, "is_hybrid": 1, "igcx": 12})
    assert hdr_hse.is_supported
    # gamma_only remains rejected
    hdr_gam = VYV1Header(**{**hdr.__dict__, "gamma_only": 1})
    assert not hdr_gam.is_supported
    assert "gamma_only" in hdr_gam.unsupported_reason

    # PZ correlation has no kernel; HF (no correlation) does
    assert "icorr=1" in replace(hdr, icorr=1, igcx=0, igcc=0).unsupported_reason
    assert replace(hdr, is_hybrid=1, iexch=5, icorr=0, igcx=0, igcc=0).is_supported
    # Hybrids share a bucket only when their whole EXX setup matches
    assert replace(hdr_hse, exx_digest="a").bucket_key != replace(hdr_hse, exx_digest="b").bucket_key

    # Strained cells share a bucket (padded to the largest extents) unless they are hybrid
    strain = {"alat": 10.4, "ngm": 4700, "npwx": 365, "nks": 8, "nsym": 48}
    hdr_strained = replace(hdr, **strain)
    assert hdr_strained.bucket_key == hdr.bucket_key
    assert replace(hdr_hse, **strain).bucket_key != hdr_hse.bucket_key
    pad = padded_header([hdr, hdr_strained])
    assert (pad.ngm, pad.npwx, pad.nks, pad.nsym) == (4700, 365, 27, 48)


def test_common_fft_box_bucketing() -> None:
    def cells(n: int, nr: int, text: str = "") -> list[ExportedSystem]:
        box = {f"nr{i}{s}": nr for i in (1, 2, 3) for s in ("", "s")}
        hdr = replace(_make_header(), **box)
        return [ExportedSystem(i, DFTSystem(name=f"{nr}_{i}", input_text=text), Path("x"), hdr) for i in range(n)]

    def layout(entries: list[ExportedSystem], growth: float = MAX_FFT_GROWTH) -> list[tuple[int, int]]:
        return [(b.header.nr1, len(b.entries)) for b in make_buckets(entries, growth)]

    assert layout(cells(2, 24) + cells(1, 27)) == [(27, 3)]
    assert layout(cells(2, 24) + cells(1, 27), growth=1.0) == [(27, 1), (24, 2)]
    assert layout(cells(2, 24) + cells(1, 36)) == [(36, 1), (24, 2)]
    # A well-filled box stays put, and so does a deck that sets its own grid
    assert layout(cells(16, 24) + cells(1, 27)) == [(27, 1), (24, 16)]
    assert layout(cells(1, 24, "nr1 = 24") + cells(1, 27)) == [(24, 1), (27, 1)]


def test_shard_buckets_covers_every_system_once() -> None:
    def bucket(ids: range, hdr: VYV1Header) -> SystemBucket:
        return SystemBucket(hdr, tuple(ExportedSystem(i, DFTSystem(name=str(i), input_text=""), Path("x"), hdr) for i in ids))

    small = _make_header()
    shards = shard_buckets([bucket(range(2), small), bucket(range(2, 11), replace(small, nbnd=80))], n_gpus=4)
    assert [len(s.entries) for s in shards] == [3, 2, 2, 2, 2]
    assert sorted(e.index for s in shards for e in s.entries) == list(range(11))


def test_fast_pw_eligibility_filter() -> None:
    assert _fast_check_pw_eligible(_make_si_nc_template())
    assert _fast_check_pw_eligible(_make_si_uspp_template())
    assert _fast_check_pw_eligible(_make_si_hse_soc_template())
    assert not _fast_check_pw_eligible(DFTSystem(name="ph", input_text="&INPUTPH\n/", program="ph"))
    assert not _fast_check_pw_eligible(
        DFTSystem(name="relax", input_text="&CONTROL\n calculation='relax'\n/")
    )


def test_nc_scf_single_and_multi_gpu_parity() -> None:
    """Verify 1-GPU TensorBatchedDFT and MultiGPUTensorPool bit-parity on NC SCF."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    tmpl = _make_si_nc_template()
    disps = [
        [[0.0, 0.0, 0.0], [0.25 + 0.005 * i, 0.25 - 0.004 * i, 0.25 + 0.003 * (i % 3)]]
        for i in range(8)
    ]

    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        sum_1g = eng.run_perturbed(tmpl, tau_batch_alat=disps, batch_width=4)

    assert sum_1g.n_systems == 8
    assert sum_1g.n_succeeded == 8
    assert all(r.converged and r.free_energy_ry is not None for r in sum_1g.results)
    e0 = sum_1g.results[0].free_energy_ry
    assert e0 is not None
    assert all(r.free_energy_ry > e0 for r in sum_1g.results[1:])

    pool_ids = [g.index for g in gpus[:4]]
    sum_mg = run_perturbed_batch(tmpl, tau_batch_alat=disps, gpu_ids=pool_ids, batch_width_per_gpu=2)
    assert sum_mg.n_succeeded == 8
    for r1, rm in zip(sum_1g.results, sum_mg.results):
        assert r1.free_energy_ry is not None and rm.free_energy_ry is not None
        assert abs(r1.free_energy_ry - rm.free_energy_ry) < 1e-10

    sys_list = [
        DFTSystem(
            name=f"si_s{i}",
            pseudo_dir=QE_PSEUDO,
            input_text=tmpl.input_text.replace(
                "Si 0.25 0.25 0.25",
                f"Si {disps[i][1][0]:.8f} {disps[i][1][1]:.8f} {disps[i][1][2]:.8f}",
            ),
        )
        for i in range(4)
    ]
    sum_sys = run_tensor_batch(sys_list, gpu_ids=pool_ids[:2], batch_width_per_gpu=2)
    assert sum_sys.n_succeeded == 4
    for r_ref, r_sys in zip(sum_1g.results[:4], sum_sys.results):
        assert r_ref.free_energy_ry is not None and r_sys.free_energy_ry is not None
        assert abs(r_ref.free_energy_ry - r_sys.free_energy_ry) < 1e-8


def test_mixed_lattice_batch_parity() -> None:
    """Cells with different lattices, k-meshes and FFT boxes share one batch and match solo runs."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    systems = [
        DFTSystem(
            name=f"si_{alat}",
            pseudo_dir=QE_PSEUDO,
            input_text=_make_si_nc_template((k, k, k)).input_text.replace("10.26,", f"{alat},"),
        )
        for alat, k in [(9.8, 3), (10.26, 2), (10.4, 3)]  # 9.8 has a smaller FFT box
    ]
    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        batched = eng.run_systems(systems)
        solo = [eng.run_systems([s]).results[0] for s in systems]
    assert batched.strategy == "tensor_batched_B3"
    for rb, rs in zip(batched.results, solo):
        assert rb.converged and rs.converged
        assert abs(rb.free_energy_ry - rs.free_energy_ry) < 1e-8


def test_uspp_doublegrid_and_soc_batched() -> None:
    """Verify batched USPP+double-grid+NLCC parity against QE and SOC angle sweep."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    si_us = _make_si_uspp_template()
    # 1. Exact symmetric equilibrium QE reference parity (-22.66315051 Ry)
    s_eq = run_tensor_batch([si_us], gpu_ids=[gpus[0].index])
    assert s_eq.n_succeeded == 1
    e_eq_sym = s_eq.results[0].free_energy_ry
    assert e_eq_sym is not None
    assert abs(e_eq_sym - (-22.66315051)) < 1e-6

    # 2. Displaced USPP+double-grid+NLCC batch (full-BZ nosym template)
    si_us_nosym = DFTSystem(
        name="si_us_nosym",
        pseudo_dir=QE_PSEUDO,
        input_text=si_us.input_text.replace(
            "occupations = 'fixed',",
            "occupations = 'fixed',\n  nosym = .true., noinv = .true.,",
        ),
    )
    disps = [
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        [[0.0, 0.0, 0.0], [0.26, 0.25, 0.25]],
        [[0.0, 0.0, 0.0], [0.25, 0.265, 0.25]],
        [[0.0, 0.0, 0.0], [0.255, 0.245, 0.255]],
    ]
    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        s_us = eng.run_perturbed(si_us_nosym, tau_batch_alat=disps, batch_width=4)
        assert s_us.n_succeeded == 4
        e_eq = s_us.results[0].free_energy_ry
        assert e_eq is not None
        assert abs(e_eq - (-22.66315051)) < 1e-6
        assert all(r.free_energy_ry > e_eq for r in s_us.results[1:])

        # Noncollinear + SOC spin-angle batch
        if (VYV_PSEUDO / "Co.upf").is_file():
            co_tmpl = _make_co_soc_template()
            s_co = eng.run_perturbed(
                co_tmpl,
                angles_batch_deg=[(0.0, 0.0), (45.0, 0.0), (90.0, 0.0), (90.0, 30.0)],
                batch_width=4,
            )
            assert s_co.n_succeeded == 4
            assert all(r.free_energy_ry is not None for r in s_co.results)


def test_hybrid_exx_batched_parity() -> None:
    """Verify batched HSE06+SOC Hybrid EXX parity against unmodified QE reference."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    si_hse = _make_si_hse_soc_template()
    si_hse_nosym = DFTSystem(
        name="si_hse_soc_nosym",
        pseudo_dir=QE_PSEUDO,
        input_text=si_hse.input_text.replace(
            "occupations = 'fixed',",
            "occupations = 'fixed',\n  nosym = .true., noinv = .true.,",
        ),
    )
    disps = [
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        [[0.0, 0.0, 0.0], [0.255, 0.25, 0.25]],
    ]
    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        s_hse = eng.run_perturbed(si_hse_nosym, tau_batch_alat=disps, batch_width=2)
    assert s_hse.n_succeeded == 2
    e_eq = s_hse.results[0].free_energy_ry
    e_disp = s_hse.results[1].free_energy_ry
    assert e_eq is not None and e_disp is not None
    # Exact QE pw.x reference for si_hse_soc_4k: -16.66001881 Ry
    assert abs(e_eq - (-16.66001881)) < 1e-6
    assert e_disp > e_eq


def test_mixed_functional_batch_matches_pw() -> None:
    """Hybrids with different EXX settings, HF and PBE in one call each match a standalone pw.x run."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    q1 = "nqx1 = 1, nqx2 = 1, nqx3 = 1,"
    q2 = "nqx1 = 2, nqx2 = 2, nqx3 = 2,"
    pw_ref = {  # settings -> pw.x total energy (Ry)
        f"input_dft = 'hse', {q1}": -16.54530969,
        f"input_dft = 'hse', exx_fraction = 0.10, {q1}": -16.65813696,
        f"input_dft = 'hse', screening_parameter = 0.20, {q1}": -16.55051701,
        f"input_dft = 'hse', {q2}": -16.48320279,
        f"input_dft = 'pbe0', {q1}": -16.50928777,
        f"input_dft = 'hf', {q1}": -15.11979149,
        "": -16.73415223,
    }
    base = _make_si_nc_template((2, 2, 2)).input_text.replace(
        "ecutwfc = 40.0, ecutrho = 160.0,", "ecutwfc = 20.0, ecutrho = 80.0, occupations = 'fixed',"
    )
    systems = [
        DFTSystem(
            name=f"s{i}", pseudo_dir=QE_PSEUDO,
            input_text=base.replace("nosym = .true., noinv = .true.,", settings),
        )
        for i, settings in enumerate(pw_ref)
    ]
    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        results = eng.run_systems(systems).results
    for r, e_ref in zip(results, pw_ref.values()):
        assert abs(r.free_energy_ry - e_ref) < 1e-6


def test_ultrasoft_noncollinear_matches_pw() -> None:
    """A tilted 4 muB ultrasoft O2 moment reaches the pw.x energy (needs deeq_nc rebuilt each iteration)."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    o2 = DFTSystem(
        name="o2_us_nc",
        pseudo_dir=QE_PSEUDO,
        input_text=f"""&CONTROL
  calculation = 'scf', prefix = 'o2', outdir = './out', pseudo_dir = '{QE_PSEUDO}', disk_io = 'none',
/
&SYSTEM
  ibrav = 1, celldm(1) = 7.0, nat = 2, ntyp = 1, input_dft = 'sla+pw', ecutwfc = 25.0, ecutrho = 200.0,
  noncolin = .true., starting_magnetization(1) = 0.6, angle1(1) = 40.0, angle2(1) = 25.0,
  occupations = 'smearing', smearing = 'mv', degauss = 0.02, nbnd = 24,
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.3,
/
ATOMIC_SPECIES
  O 16.0 O_US.van
ATOMIC_POSITIONS alat
  O 0.00 0.00 0.00
  O 0.52 0.47 0.50
K_POINTS automatic
  2 2 2 0 0 0
""",
    )
    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        res = eng.run_systems([o2]).results[0]
    assert abs(res.free_energy_ry - (-63.11234363)) < 1e-6


def _force_decks() -> tuple[DFTSystem, list[list[list[float]]], list[DFTSystem]]:
    """Displaced NC template with its positions, then USPP (symmetric) and two other NC lattices."""
    nc = _make_si_nc_template()
    disps = [[[0.0, 0.0, 0.0], tau2] for tau2 in ([0.27, 0.24, 0.26], [0.26, 0.25, 0.24], [0.25, 0.26, 0.27])]
    displaced = nc.input_text.replace("Si 0.25 0.25 0.25", "Si 0.27 0.24 0.26")
    systems = [
        replace(_make_si_uspp_template(), name="uspp",
                input_text=_make_si_uspp_template().input_text.replace("Si 0.25 0.25 0.25", "Si 0.25 0.25 0.27")),
        DFTSystem(name="nc_9.8", pseudo_dir=QE_PSEUDO, input_text=displaced.replace("10.26,", "9.8,")),
        DFTSystem(name="nc_10.4", pseudo_dir=QE_PSEUDO, input_text=displaced.replace("10.26,", "10.4,")),
    ]
    return nc, disps, systems


def test_batched_forces_match_pw() -> None:
    """Forces of perturbed, ultrasoft and mixed-lattice batches match pw.x with tprnfor (atom 1, Ry/bohr)."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    pw_ref = [
        (+0.06734506, -0.04064723, +0.04064732),
        (+0.03159926, +0.00427753, -0.03159931),
        (-0.00857645, +0.03192882, +0.06280062),
        (+0.00000000, +0.00000000, +0.05836048),
        (+0.08372799, -0.05109458, +0.05109457),
        (+0.06315538, -0.03795774, +0.03795766),
    ]
    nc, disps, systems = _force_decks()
    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        results = eng.run_perturbed(nc, tau_batch_alat=disps, batch_width=2, forces=True).results
        results += eng.run_systems(systems, forces=True).results
    for r, f_ref in zip(results, pw_ref):
        assert r.forces_ry_bohr is not None
        assert max(abs(a - b) for a, b in zip(r.forces_ry_bohr[0], f_ref)) < 5e-6
        assert max(abs(a + b) for a, b in zip(r.forces_ry_bohr[0], r.forces_ry_bohr[1])) < 1e-12


def test_batched_relax_recovers_diamond() -> None:
    """Displaced cells with different lattices relax together back to the diamond geometry."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    base = _make_si_nc_template().input_text.replace("calculation = 'scf',", "calculation = 'relax', forc_conv_thr = 1.0d-4,")
    systems = [
        DFTSystem(
            name=f"relax_{alat}", pseudo_dir=QE_PSEUDO,
            input_text=base.replace("10.26,", f"{alat},").replace("Si 0.25 0.25 0.25", f"Si {tau2}"),
        )
        for alat, tau2 in [(10.26, "0.27 0.24 0.26"), (10.4, "0.22 0.26 0.25")]
    ]
    with TensorBatchedDFT(gpu_id=gpus[0].index) as eng:
        results = run_relax_batch(systems, eng)
    for r in results:
        assert r.converged and r.positions_alat is not None
        assert max(abs(b - a - 0.25) for a, b in zip(*r.positions_alat)) < 1e-3


def test_phonon_dfpt_and_multi_gpu_parity() -> None:
    """Verify batched USPP+double-grid+NLCC phonon DFPT + epsil parity & 4-GPU scaling."""
    gpus = discover_gpus()
    if not gpus:
        _skip("No NVIDIA GPUs available")

    si_us = _make_si_uspp_template()
    ph_gamma = DFTSystem(
        name="si_ph_gamma",
        program="ph",
        depends_on="si_pw_prereq",
        input_text="&INPUTPH\n  prefix='si_ph', tr2_ph=1.0d-14, epsil=.true.\n/\n0.0 0.0 0.0\n",
    )
    ph_q = DFTSystem(
        name="si_ph_q",
        program="ph",
        depends_on="si_pw_prereq",
        input_text="&INPUTPH\n  prefix='si_ph', tr2_ph=1.0d-14, epsil=.false.\n/\n0.3 0.2 0.1\n",
    )

    # Test unified run_tensor_batch handling PW + grouped PH together on multi-GPU pool!
    pool_ids = [g.index for g in gpus[:2]]
    s_dag = run_tensor_batch([si_us, ph_gamma, ph_q], gpu_ids=pool_ids)
    assert s_dag.n_succeeded == 3
    res_map = {r.name: r for r in s_dag.results}

    # ph.x references converged with tr2_ph = 1e-22 (at 1e-14 ph.x is still 0.05 cm^-1 off at Gamma)
    r_g = res_map["si_ph_gamma"]
    assert r_g.eps_inf is not None
    assert abs(r_g.eps_inf - 24.832636434) < 1e-3
    assert r_g.freqs_cm1 is not None
    assert max(abs(w - 519.35943) for w in r_g.freqs_cm1[3:]) < 0.01

    qe_q = [106.70908, 122.82175, 192.65830, 484.28515, 490.70983, 496.43376]
    r_q = res_map["si_ph_q"]
    assert r_q.freqs_cm1 is not None
    assert max(abs(a - b) for a, b in zip(r_q.freqs_cm1, qe_q)) < 0.01

    # Also test run_phonon_batch on multi-GPU pool
    q4 = [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.5, 0.0, 0.0), (0.3, 0.2, 0.1)]
    s_ph4 = run_phonon_batch(
        si_us, q4, epsil_flags=[True, False, False, False], tr2_ph=1e-14, gpu_ids=[g.index for g in gpus[:4]]
    )
    assert s_ph4.n_succeeded == 4
    assert abs(s_ph4.results[3].freqs_cm1[0] - r_q.freqs_cm1[0]) < 1e-3


if __name__ == "__main__":
    import time

    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            fn()
            print(f"PASS  {name:<45s} ({time.perf_counter() - t0:.2f}s)", flush=True)
    print("ALL TESTS PASSED!")
