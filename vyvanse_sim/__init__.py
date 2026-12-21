"""Quantum-VYVANSE Multi-System GPU-Parallel DFT Engine (TorchSim-style)."""

from vyvanse_sim.batcher import BinningDFTBatcher, InFlightDFTBatcher, to_constant_volume_bins
from vyvanse_sim.gpu import (
    CPUCoreAllocator,
    GPUTelemetryMonitor,
    discover_gpu_numa_cores,
    discover_gpus,
)
from vyvanse_sim.memory import (
    compute_auto_concurrency,
    determine_max_batch_size,
    estimate_resources,
)
from vyvanse_sim.mps import CUDAMPSManager, PerGPUMPSPool
from vyvanse_sim.parser import parse_qe_output
from vyvanse_sim.runners import run_batch, run_sequential, summary_to_dict
from vyvanse_sim.types import (
    BatchConfig,
    BatchSummary,
    DFTResult,
    DFTSystem,
    GPUDevice,
    ResourceEstimate,
    ResourcePlan,
    TelemetrySample,
    TelemetrySummary,
)
from vyvanse_sim.worker import PersistentPWPool, PersistentPWWorker

__all__ = [
    "BatchConfig",
    "BatchSummary",
    "BinningDFTBatcher",
    "CPUCoreAllocator",
    "CUDAMPSManager",
    "DFTResult",
    "DFTSystem",
    "GPUDevice",
    "GPUTelemetryMonitor",
    "InFlightDFTBatcher",
    "PerGPUMPSPool",
    "PersistentPWPool",
    "PersistentPWWorker",
    "ResourceEstimate",
    "ResourcePlan",
    "TelemetrySample",
    "TelemetrySummary",
    "compute_auto_concurrency",
    "determine_max_batch_size",
    "discover_gpu_numa_cores",
    "discover_gpus",
    "estimate_resources",
    "parse_qe_output",
    "run_batch",
    "run_sequential",
    "summary_to_dict",
    "to_constant_volume_bins",
]
