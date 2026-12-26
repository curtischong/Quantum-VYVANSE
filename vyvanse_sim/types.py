"""Core data models for Quantum-VYVANSE TorchSim-style Tensor-Batched DFT."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ProgramKind = Literal["pw", "ph"]


@dataclass(frozen=True)
class GPUDevice:
    """Physical GPU device discovered via NVML / nvidia-smi."""

    index: int
    name: str
    total_vram_mb: int
    free_vram_mb: int


@dataclass
class DFTSystem:
    """Specification of a single DFT calculation (pw.x SCF or ph.x DFPT) in a batch."""

    name: str
    input_text: str
    program: ProgramKind = "pw"
    pseudo_dir: Path | None = None
    work_subdir: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    depends_on: str | None = None
    copy_outdir_from: str | None = None
    timeout_s: float = 600.0
    reference_energy_ry: float | None = None
    reference_freqs_cm1: list[float] | None = None
    group: str = "default"
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass
class DFTResult:
    """Outcome and telemetry for one completed DFTSystem."""

    name: str
    program: ProgramKind
    converged: bool
    job_done: bool
    returncode: int
    wall_s: float
    qe_wall_s: float | None = None
    free_energy_ry: float | None = None
    free_energy_ev: float | None = None
    fermi_ev: float | None = None
    scf_iters: int | None = None
    total_mag_mub: list[float] | None = None
    abs_mag_mub: float | None = None
    nk_ibz: int | None = None
    exxinit_wall_s: float | None = None
    vexx_wall_s: float | None = None
    eps_inf: float | None = None
    freqs_cm1: list[float] | None = None
    forces_ry_bohr: list[list[float]] | None = None
    positions_alat: list[list[float]] | None = None
    relax_steps: int | None = None
    gpu_index: int = 0
    np_ranks: int = 1
    nk_pools: int = 1
    multi_slots: int = 1
    retries: int = 0
    oom_detected: bool = False
    timed_out: bool = False
    start_offset_s: float = 0.0
    end_offset_s: float = 0.0
    out_path: str = ""
    error_message: str = ""
    clocks: dict[str, dict[str, float | int]] = field(default_factory=dict)


@dataclass
class TelemetrySample:
    """Single point-in-time GPU telemetry sample across all managed GPUs."""

    t_s: float
    per_gpu_vram_mb: dict[int, int]
    per_gpu_util_pct: dict[int, int]
    per_gpu_power_w: dict[int, float]


@dataclass
class TelemetrySummary:
    """Aggregated GPU utilization and VRAM summary across a batch run."""

    n_samples: int
    peak_vram_mb: dict[int, int]
    mean_vram_mb: dict[int, float]
    mean_gpu_util_pct: dict[int, float]
    peak_gpu_util_pct: dict[int, int]
    mean_power_w: dict[int, float]
    peak_power_w: dict[int, float]


@dataclass
class BatchSummary:
    """Aggregate report for a completed tensor-batched DFT run."""

    strategy: str
    n_systems: int
    n_succeeded: int
    n_failed: int
    total_wall_s: float
    sum_system_wall_s: float
    effective_parallelism: float
    max_concurrent_active: int
    gpu_ids: list[int]
    results: list[DFTResult]
    telemetry: TelemetrySummary
    worker_boot_s: float = 0.0
    throughput_sys_per_s: float = 0.0
