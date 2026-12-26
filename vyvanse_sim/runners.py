"""High-level TorchSim-style entry points for tensor-batched GPU DFT & DFPT."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from vyvanse_sim.gpu import discover_gpus
from vyvanse_sim.tensor_batcher import MAX_FFT_GROWTH, MultiGPUTensorPool, TensorBatchedDFT
from vyvanse_sim.types import BatchSummary, DFTSystem


def run_tensor_batch(
    systems: Sequence[DFTSystem],
    *,
    gpu_ids: Sequence[int] | None = None,
    batch_width_per_gpu: int | None = None,
    max_scf_iter: int = 100,
    max_fft_growth: float = MAX_FFT_GROWTH,
    qe_bin_dir: Path = Path("/opt/qe-vyvanse/bin"),
    forces: bool = False,
) -> BatchSummary:
    """Run DFT / Hybrid EXX / Phonon DFPT systems via true `[B, ...]` GPU tensor batching.

    Uses ONE CUDA context per GPU (ZERO MPS). When multiple GPUs are specified or
    auto-discovered, shards shape-compatible SCF buckets and phonon q-points across all GPUs.

    Cells whose FFT grids differ slightly are solved on one common, larger grid, so an energy can shift
    by the usual FFT-grid error depending on its batch partners. `max_fft_growth` caps the growth in
    grid points; set it to 1.0 (or `nr1`... in the deck) to keep each cell's own grid.
    """
    ids = list(gpu_ids) if gpu_ids is not None else [g.index for g in discover_gpus()]
    if len(ids) <= 1:
        gid = ids[0] if ids else 0
        with TensorBatchedDFT(gid, qe_bin_dir=qe_bin_dir) as eng:
            return eng.run_systems(
                systems,
                batch_width=batch_width_per_gpu,
                max_scf_iter=max_scf_iter,
                max_fft_growth=max_fft_growth,
                forces=forces,
            )
    with MultiGPUTensorPool(ids, qe_bin_dir=qe_bin_dir) as pool:
        return pool.run_systems(
            systems,
            batch_width_per_gpu=batch_width_per_gpu,
            max_scf_iter=max_scf_iter,
            max_fft_growth=max_fft_growth,
            forces=forces,
        )


def run_perturbed_batch(
    template: DFTSystem | Path | str,
    *,
    n_total: int | None = None,
    tau_batch_alat: Sequence[Sequence[Sequence[float]]] | Sequence[float] | None = None,
    angles_batch_deg: Sequence[tuple[float, float]] | None = None,
    gpu_ids: Sequence[int] | None = None,
    batch_width_per_gpu: int | None = None,
    max_scf_iter: int = 100,
    disable_sym_on_disp: bool = True,
    qe_bin_dir: Path = Path("/opt/qe-vyvanse/bin"),
    names: Sequence[str] | None = None,
    forces: bool = False,
) -> BatchSummary:
    """Solve N displaced structures and/or spin rotations from ONE template via `[B, ...]` tensors."""
    ids = list(gpu_ids) if gpu_ids is not None else [g.index for g in discover_gpus()]
    if len(ids) <= 1:
        gid = ids[0] if ids else 0
        with TensorBatchedDFT(gid, qe_bin_dir=qe_bin_dir) as eng:
            return eng.run_perturbed(
                template,
                n_total=n_total,
                tau_batch_alat=tau_batch_alat,
                angles_batch_deg=angles_batch_deg,
                batch_width=batch_width_per_gpu,
                max_scf_iter=max_scf_iter,
                disable_sym_on_disp=disable_sym_on_disp,
                names=names,
                forces=forces,
            )
    with MultiGPUTensorPool(ids, qe_bin_dir=qe_bin_dir) as pool:
        return pool.run_perturbed(
            template,
            n_total=n_total,
            tau_batch_alat=tau_batch_alat,
            angles_batch_deg=angles_batch_deg,
            batch_width_per_gpu=batch_width_per_gpu,
            max_scf_iter=max_scf_iter,
            disable_sym_on_disp=disable_sym_on_disp,
            names=names,
            forces=forces,
        )


def run_phonon_batch(
    pw_template: DFTSystem | Path | str,
    q_points: Sequence[tuple[float, float, float]],
    *,
    epsil_flags: Sequence[bool] | None = None,
    tr2_ph: float = 1.0e-14,
    gpu_ids: Sequence[int] | None = None,
    qe_bin_dir: Path = Path("/opt/qe-vyvanse/bin"),
    names: Sequence[str] | None = None,
) -> BatchSummary:
    """Solve B_q phonon q-points (B_q * 3 * nat modes) via true batched GPU DFPT."""
    ids = list(gpu_ids) if gpu_ids is not None else [g.index for g in discover_gpus()]
    if len(ids) <= 1 or len(q_points) <= 1:
        gid = ids[0] if ids else 0
        with TensorBatchedDFT(gid, qe_bin_dir=qe_bin_dir) as eng:
            return eng.run_phonon_batch(
                pw_template,
                q_points,
                epsil_flags=epsil_flags,
                tr2_ph=tr2_ph,
                names=names,
            )
    with MultiGPUTensorPool(ids, qe_bin_dir=qe_bin_dir) as pool:
        return pool.run_phonon_batch(
            pw_template,
            q_points,
            epsil_flags=epsil_flags,
            tr2_ph=tr2_ph,
            names=names,
        )


def summary_to_dict(summary: BatchSummary) -> dict[str, object]:
    """Serialize a BatchSummary into a JSON-compatible dictionary."""
    return asdict(summary)
