"""High-level TorchSim-style entry points for multi-system GPU-parallel DFT."""

from __future__ import annotations

from dataclasses import asdict

from vyvanse_sim.batcher import BinningDFTBatcher, InFlightDFTBatcher
from vyvanse_sim.gpu import discover_gpus
from vyvanse_sim.types import BatchConfig, BatchSummary, DFTSystem


def run_batch(
    systems: list[DFTSystem],
    config: BatchConfig | None = None,
) -> BatchSummary:
    """Run multiple DFT systems concurrently across all available GPUs.

    Uses InFlightDFTBatcher (zero-barrier hot-swapping) by default, or
    BinningDFTBatcher when config.strategy == "binning".
    """
    cfg = config or BatchConfig()
    if cfg.strategy == "binning":
        return BinningDFTBatcher(cfg).run(systems)
    return InFlightDFTBatcher(cfg).run(systems)


def run_sequential(
    systems: list[DFTSystem],
    config: BatchConfig | None = None,
) -> BatchSummary:
    """Run multiple DFT systems strictly sequentially (1 at a time on 1 GPU) as a baseline."""
    base = config or BatchConfig()
    if base.gpu_ids:
        single_gpu = [base.gpu_ids[0]]
    else:
        single_gpu = [discover_gpus()[0].index]
    seq_cfg = BatchConfig(
        qe_bin_dir=base.qe_bin_dir,
        work_dir=base.work_dir,
        gpu_ids=single_gpu,
        max_vram_fraction=base.max_vram_fraction,
        max_concurrent_per_gpu=1,
        use_mps=False,
        direct_launch=base.direct_launch,
        persistent_workers=False,
        enable_tail_boost=False,
        max_oom_retries=base.max_oom_retries,
        telemetry_interval_s=base.telemetry_interval_s,
        pin_cpu_cores=base.pin_cpu_cores,
        strategy="inflight",
        extra_env=dict(base.extra_env),
        verbose=base.verbose,
    )
    summary = InFlightDFTBatcher(seq_cfg).run(systems)
    summary.strategy = "sequential"
    summary.mps_enabled = False
    return summary


def summary_to_dict(summary: BatchSummary) -> dict[str, object]:
    """Serialize a BatchSummary into a JSON-compatible dictionary."""
    return asdict(summary)
