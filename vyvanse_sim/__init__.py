"""Quantum-VYVANSE TorchSim-style Tensor-Batched GPU DFT & DFPT Engine."""

from vyvanse_sim.gpu import (
    CPUCoreAllocator,
    GPUTelemetryMonitor,
    discover_gpu_numa_cores,
    discover_gpus,
)
from vyvanse_sim.parser import parse_qe_output
from vyvanse_sim.qe_env import build_qe_env, discover_nvhpc_env, rewrite_qe_paths
from vyvanse_sim.runners import (
    run_perturbed_batch,
    run_phonon_batch,
    run_tensor_batch,
    summary_to_dict,
)
from vyvanse_sim.tensor_batcher import (
    MultiGPUTensorPool,
    QEStateExporter,
    TensorBatchedDFT,
    VYV1Header,
    choose_batch_width,
    read_vyv1_header,
)
from vyvanse_sim.types import (
    BatchSummary,
    DFTResult,
    DFTSystem,
    GPUDevice,
    TelemetrySample,
    TelemetrySummary,
)

__all__ = [
    "BatchSummary",
    "CPUCoreAllocator",
    "DFTResult",
    "DFTSystem",
    "GPUDevice",
    "GPUTelemetryMonitor",
    "MultiGPUTensorPool",
    "QEStateExporter",
    "TelemetrySample",
    "TelemetrySummary",
    "TensorBatchedDFT",
    "VYV1Header",
    "build_qe_env",
    "choose_batch_width",
    "discover_gpu_numa_cores",
    "discover_gpus",
    "discover_nvhpc_env",
    "parse_qe_output",
    "read_vyv1_header",
    "rewrite_qe_paths",
    "run_perturbed_batch",
    "run_phonon_batch",
    "run_tensor_batch",
    "summary_to_dict",
]
