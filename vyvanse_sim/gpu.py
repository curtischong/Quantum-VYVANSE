"""Multi-GPU discovery, CPU core affinity allocator, and real-time GPU telemetry."""

from __future__ import annotations

import os
import subprocess
import threading
import time

from vyvanse_sim.types import GPUDevice, TelemetrySample, TelemetrySummary


def discover_gpus(requested_ids: list[int] | None = None) -> list[GPUDevice]:
    """Discover available NVIDIA GPUs, respecting CUDA_VISIBLE_DEVICES and requested_ids."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5.0,
    )
    all_gpus: list[GPUDevice] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            all_gpus.append(
                GPUDevice(
                    index=int(parts[0]),
                    name=parts[1],
                    total_vram_mb=int(float(parts[2])),
                    free_vram_mb=int(float(parts[3])),
                )
            )

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        visible = [int(x.strip()) for x in cvd.split(",") if x.strip().isdigit()]
        gpu_map = {g.index: g for g in all_gpus}
        all_gpus = [gpu_map[i] for i in visible if i in gpu_map]

    if requested_ids is not None:
        req = set(requested_ids)
        all_gpus = [g for g in all_gpus if g.index in req]

    if not all_gpus:
        raise RuntimeError("No NVIDIA GPUs available for Quantum-VYVANSE batching.")
    return all_gpus


def query_gpu_free_vram_mb(gpu_ids: list[int]) -> dict[int, int]:
    """Query current free VRAM (MiB) for the requested physical GPU indices."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5.0,
    )
    wanted = set(gpu_ids)
    res: dict[int, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            idx = int(parts[0])
            if idx in wanted:
                res[idx] = int(float(parts[1]))
    return res


class CPUCoreAllocator:
    """Assigns disjoint host CPU core slices to concurrent DFT worker processes."""

    def __init__(self) -> None:
        avail = sorted(os.sched_getaffinity(0))
        self._cores: list[int] = avail if avail else list(range(os.cpu_count() or 1))
        self._in_use: set[int] = set()
        self._cursor: int = 0
        self._lock = threading.Lock()

    @property
    def total_cores(self) -> int:
        return len(self._cores)

    def acquire(self, count: int) -> tuple[int, ...]:
        """Reserve `count` disjoint CPU cores if available, otherwise round-robin."""
        n = max(1, min(count, len(self._cores)))
        with self._lock:
            free = [c for c in self._cores if c not in self._in_use]
            if len(free) >= n:
                picked = tuple(free[:n])
                self._in_use.update(picked)
                return picked
            picked_list: list[int] = []
            for _ in range(n):
                picked_list.append(self._cores[self._cursor % len(self._cores)])
                self._cursor += 1
            return tuple(picked_list)

    def release(self, cores: tuple[int, ...]) -> None:
        with self._lock:
            for c in cores:
                self._in_use.discard(c)


class GPUTelemetryMonitor:
    """Continuously samples VRAM, SM utilization, and power across managed GPUs."""

    def __init__(self, gpu_ids: list[int], interval_s: float = 0.1) -> None:
        self._gpu_ids = list(gpu_ids)
        self._gpu_set = set(gpu_ids)
        self._interval_s = max(0.05, interval_s)
        self._stop_evt = threading.Event()
        self._samples: list[TelemetrySample] = []
        self._thread: threading.Thread | None = None
        self._t0: float = 0.0

    def _poll(self) -> None:
        while not self._stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2.0,
                )
                vram: dict[int, int] = {}
                util: dict[int, int] = {}
                pwr: dict[int, float] = {}
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        idx = int(parts[0])
                        if idx in self._gpu_set:
                            vram[idx] = int(float(parts[1]))
                            util[idx] = int(float(parts[2]))
                            pwr[idx] = float(parts[3]) if parts[3] not in ("N/A", "[N/A]") else 0.0
                if vram:
                    self._samples.append(
                        TelemetrySample(
                            t_s=round(time.perf_counter() - self._t0, 3),
                            per_gpu_vram_mb=vram,
                            per_gpu_util_pct=util,
                            per_gpu_power_w=pwr,
                        )
                    )
            except Exception:
                pass
            self._stop_evt.wait(self._interval_s)

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> TelemetrySummary:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        peak_vram: dict[int, int] = {}
        mean_vram: dict[int, float] = {}
        mean_util: dict[int, float] = {}
        peak_util: dict[int, int] = {}
        mean_pwr: dict[int, float] = {}
        peak_pwr: dict[int, float] = {}

        for gid in self._gpu_ids:
            vs = [s.per_gpu_vram_mb[gid] for s in self._samples if gid in s.per_gpu_vram_mb]
            us = [s.per_gpu_util_pct[gid] for s in self._samples if gid in s.per_gpu_util_pct]
            ps = [s.per_gpu_power_w[gid] for s in self._samples if gid in s.per_gpu_power_w]
            peak_vram[gid] = max(vs) if vs else 0
            mean_vram[gid] = round(sum(vs) / len(vs), 1) if vs else 0.0
            mean_util[gid] = round(sum(us) / len(us), 1) if us else 0.0
            peak_util[gid] = max(us) if us else 0
            mean_pwr[gid] = round(sum(ps) / len(ps), 1) if ps else 0.0
            peak_pwr[gid] = round(max(ps), 1) if ps else 0.0

        return TelemetrySummary(
            n_samples=len(self._samples),
            peak_vram_mb=peak_vram,
            mean_vram_mb=mean_vram,
            mean_gpu_util_pct=mean_util,
            peak_gpu_util_pct=peak_util,
            mean_power_w=mean_pwr,
            peak_power_w=peak_pwr,
        )
