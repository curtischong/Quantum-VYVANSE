"""TorchSim-inspired multi-system DFT AutoBatchers for GPU-parallel execution.

Provides two complementary batching strategies matching TorchSim's architecture:
  - InFlightDFTBatcher: Zero-barrier dynamic hot-swapping across 1..N GPUs with
    LPT (Longest-Processing-Time-First) + critical-path DAG scheduling, real-time
    VRAM budgeting, shared-GPU resource scaling, and automatic OOM retry backoff.
  - BinningDFTBatcher: Constant-volume First-Fit Decreasing bin packing across
    VRAM-bounded waves, preserving dependency order and restoring original order.
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from vyvanse_sim.gpu import CPUCoreAllocator, GPUTelemetryMonitor, discover_gpus
from vyvanse_sim.memory import estimate_resources
from vyvanse_sim.mps import CUDAMPSManager
from vyvanse_sim.types import (
    BatchConfig,
    BatchSummary,
    DFTResult,
    DFTSystem,
    GPUDevice,
    ResourceEstimate,
    ResourcePlan,
)
from vyvanse_sim.worker import discover_nvhpc_env, run_dft_worker


@dataclass
class _GPUSlotState:
    device: GPUDevice
    vram_cap_mb: int
    max_concurrent: int
    reserved_vram_mb: int = 0
    reserved_compute_slots: int = 0
    active_count: int = 0
    active_cost: float = 0.0

    @property
    def free_reserved_mb(self) -> int:
        return max(0, self.vram_cap_mb - self.reserved_vram_mb)

    @property
    def free_compute_slots(self) -> int:
        return max(0, self.max_concurrent - self.reserved_compute_slots)


@dataclass
class _QueuedJob:
    original_index: int
    system: DFTSystem
    estimate: ResourceEstimate
    effective_priority: float
    vram_mb: int
    retries: int = 0


def to_constant_volume_bins(
    items: list[_QueuedJob],
    max_volume: int,
    max_items_per_bin: int,
) -> list[list[_QueuedJob]]:
    """First-Fit Decreasing bin packing by estimated VRAM (analogous to TorchSim)."""
    ordered = sorted(items, key=lambda j: (j.vram_mb, j.estimate.estimated_cost), reverse=True)
    bins: list[list[_QueuedJob]] = []
    bin_volumes: list[int] = []

    for item in ordered:
        placed = False
        for i, b in enumerate(bins):
            if len(b) < max_items_per_bin and bin_volumes[i] + item.vram_mb <= max_volume:
                b.append(item)
                bin_volumes[i] += item.vram_mb
                placed = True
                break
        if not placed:
            bins.append([item])
            bin_volumes.append(item.vram_mb)
    return bins


def _compute_priorities(
    systems: list[DFTSystem],
    estimates: dict[str, ResourceEstimate],
) -> dict[str, float]:
    """Compute critical-path LPT priorities so prerequisites & longest jobs launch first."""
    dependents: dict[str, list[str]] = {s.name: [] for s in systems}
    for s in systems:
        if s.depends_on is not None:
            if s.depends_on not in dependents:
                raise ValueError(f"System '{s.name}' depends on unknown system '{s.depends_on}'.")
            dependents[s.depends_on].append(s.name)

    memo: dict[str, float] = {}

    def _crit_cost(name: str, visiting: set[str]) -> float:
        if name in memo:
            return memo[name]
        if name in visiting:
            raise ValueError(f"Dependency cycle detected involving '{name}'.")
        visiting.add(name)
        base = estimates[name].estimated_cost
        child_max = max((_crit_cost(c, visiting) for c in dependents[name]), default=0.0)
        visiting.remove(name)
        # Boost prerequisites above independent jobs so dependent ph.x / nscf unlock ASAP
        prereq_bonus = 1.0e6 if dependents[name] else 0.0
        val = prereq_bonus + base + child_max
        memo[name] = val
        return val

    priorities: dict[str, float] = {}
    for s in systems:
        priorities[s.name] = s.priority * 1.0e5 + _crit_cost(s.name, set())
    return priorities


def _plan_job_resources(
    job: _QueuedJob,
    gpu_state: _GPUSlotState,
    *,
    remaining_jobs: int,
    n_gpus: int,
    config: BatchConfig,
    core_alloc: CPUCoreAllocator,
) -> ResourcePlan:
    """Build a shared-GPU ResourcePlan adapting kstreams, VRAM budget, and optional tail boost."""
    est = job.estimate
    projected_slots = max(1, min(gpu_state.max_concurrent, gpu_state.active_count + 1))
    # Estimate effective steady-state concurrency for this launch
    expected_concurrency = max(
        projected_slots,
        min(gpu_state.max_concurrent, max(1, (remaining_jobs + n_gpus - 1) // n_gpus)),
    )

    is_heavy = est.nat >= 32 or est.nbnd_est >= 500 or est.estimated_cost >= 25.0

    # Shared-GPU concurrency hint:
    # Let the native Quantum-VYVANSE engine (QE_GPU_MULTI_SLOTS + QE_GPU_VRAM_BUDGET_MB)
    # adapt k-streams, EVC/VKB caches, FFT caps, and VKB tiles dynamically.
    if is_heavy:
        multi_slots = max(1, min(expected_concurrency, 2))
    else:
        multi_slots = max(1, expected_concurrency)
    kstreams = -1

    # Optional multi-rank k-pool boost for heavy tail jobs when few jobs remain
    np_ranks = 1
    nk_pools = 1
    if (
        config.enable_tail_boost
        and config.tail_boost_max_ranks > 1
        and is_heavy
        and not est.is_phonon
        and not est.is_hybrid
        and est.nk_est >= 2
        and remaining_jobs <= n_gpus
        and gpu_state.active_count == 0
        and job.vram_mb * 2 <= gpu_state.vram_cap_mb
    ):
        np_ranks = min(config.tail_boost_max_ranks, est.nk_est)
        nk_pools = np_ranks

    # Compute per-worker VRAM budget passed to Quantum-VYVANSE C++/CUDA caches
    vram_budget_mb = max(job.vram_mb, gpu_state.vram_cap_mb // max(1, multi_slots))
    vram_budget_mb = min(vram_budget_mb, gpu_state.vram_cap_mb)

    # Give each worker a disjoint multi-core slice (for pw.x + CUDA driver + ORTE + KStream host threads)
    total_slots = max(1, config.max_concurrent_per_gpu * n_gpus)
    cores_per_worker = max(2, min(8, core_alloc.total_cores // total_slots)) * np_ranks
    cores = core_alloc.acquire(cores_per_worker) if config.pin_cpu_cores else ()
    return ResourcePlan(
        gpu_index=gpu_state.device.index,
        vram_reservation_mb=min(job.vram_mb * np_ranks, gpu_state.vram_cap_mb),
        vram_budget_mb=vram_budget_mb,
        multi_slots=multi_slots,
        kstreams=kstreams,
        np_ranks=np_ranks,
        nk_pools=nk_pools,
        omp_threads=1,
        cpu_cores=cores,
        direct_launch=config.direct_launch and np_ranks == 1,
    )


class InFlightDFTBatcher:
    """Dynamic zero-barrier multi-system DFT batcher (TorchSim InFlightAutoBatcher analogue).

    Continuously packs ready DFT systems across all visible GPUs under CUDA MPS,
    hot-swapping completed jobs immediately with zero synchronization barriers.
    """

    def __init__(self, config: BatchConfig | None = None) -> None:
        self.config = config or BatchConfig()
        self._gpus = discover_gpus(self.config.gpu_ids)
        self._nvhpc_env = discover_nvhpc_env()
        self._core_alloc = CPUCoreAllocator()

    @property
    def gpus(self) -> list[GPUDevice]:
        return list(self._gpus)

    def run(self, systems: list[DFTSystem]) -> BatchSummary:
        """Execute all DFTSystems concurrently across GPUs and return results in original order."""
        if not systems:
            raise ValueError("systems list must not be empty.")

        names = [s.name for s in systems]
        if len(set(names)) != len(names):
            raise ValueError("All DFTSystem names in a batch must be unique.")

        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        gpu_ids = [g.index for g in self._gpus]

        # Estimate resources for shared-GPU packing
        est_slots = min(self.config.max_concurrent_per_gpu, max(1, len(systems) // len(self._gpus)))
        estimates: dict[str, ResourceEstimate] = {
            s.name: estimate_resources(s, multi_slots=est_slots) for s in systems
        }
        priorities = _compute_priorities(systems, estimates)

        gpu_states: list[_GPUSlotState] = [
            _GPUSlotState(
                device=g,
                vram_cap_mb=int(g.total_vram_mb * self.config.max_vram_fraction),
                max_concurrent=self.config.max_concurrent_per_gpu,
            )
            for g in self._gpus
        ]

        pending: list[_QueuedJob] = [
            _QueuedJob(
                original_index=idx,
                system=s,
                estimate=estimates[s.name],
                effective_priority=priorities[s.name],
                vram_mb=estimates[s.name].estimated_vram_mb,
            )
            for idx, s in enumerate(systems)
        ]

        completed_results: dict[int, DFTResult] = {}
        completed_by_name: dict[str, DFTResult] = {}
        job_dirs: dict[str, Path] = {}
        max_active_observed = 0

        cond = threading.Condition()
        in_flight: dict[concurrent.futures.Future[DFTResult], tuple[_QueuedJob, _GPUSlotState, ResourcePlan]] = {}

        mps_mgr = CUDAMPSManager(
            gpu_ids,
            enabled=self.config.use_mps,
            pipe_dir=self.config.mps_pipe_dir,
            log_dir=self.config.mps_log_dir,
        )
        telemetry_mon = GPUTelemetryMonitor(gpu_ids, interval_s=self.config.telemetry_interval_s)

        with mps_mgr:
            mps_env = mps_mgr.env_overrides()
            telemetry_mon.start()
            batch_t0 = time.perf_counter()

            max_workers = max(1, sum(gs.max_concurrent for gs in gpu_states))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:

                def _select_gpu(job: _QueuedJob) -> _GPUSlotState | None:
                    need_slots = min(job.estimate.compute_slots, self.config.max_concurrent_per_gpu)
                    candidates: list[_GPUSlotState] = []
                    for gs in gpu_states:
                        if gs.active_count >= gs.max_concurrent:
                            continue
                        vram_fits = gs.reserved_vram_mb + job.vram_mb <= gs.vram_cap_mb
                        compute_fits = gs.reserved_compute_slots + need_slots <= gs.max_concurrent
                        # Always allow a single oversized job on an idle GPU
                        if (vram_fits and compute_fits) or gs.active_count == 0:
                            candidates.append(gs)
                    if not candidates:
                        return None
                    # Balance across GPUs by lowest active cost, then most free compute slots & VRAM
                    candidates.sort(key=lambda gs: (gs.active_cost, -gs.free_compute_slots, -gs.free_reserved_mb))
                    return candidates[0]

                def _dispatch_ready() -> None:
                    nonlocal max_active_observed
                    # Sort pending by descending critical-path LPT priority
                    pending.sort(key=lambda j: j.effective_priority, reverse=True)
                    idx = 0
                    while idx < len(pending):
                        job = pending[idx]
                        dep = job.system.depends_on
                        if dep is not None:
                            if dep not in completed_by_name:
                                idx += 1
                                continue
                            if not completed_by_name[dep].converged:
                                # Dependency failed -> mark dependent as failed immediately
                                pending.pop(idx)
                                failed_res = DFTResult(
                                    name=job.system.name,
                                    program=job.system.program,
                                    converged=False,
                                    job_done=False,
                                    returncode=-1,
                                    wall_s=0.0,
                                    error_message=f"Prerequisite '{dep}' failed",
                                )
                                completed_results[job.original_index] = failed_res
                                completed_by_name[job.system.name] = failed_res
                                continue

                        gs = _select_gpu(job)
                        if gs is None:
                            idx += 1
                            continue

                        pending.pop(idx)
                        remaining = len(pending) + len(in_flight) + 1
                        plan = _plan_job_resources(
                            job,
                            gs,
                            remaining_jobs=remaining,
                            n_gpus=len(gpu_states),
                            config=self.config,
                            core_alloc=self._core_alloc,
                        )
                        need_slots = min(job.estimate.compute_slots, gs.max_concurrent)
                        gs.active_count += 1
                        gs.reserved_vram_mb += plan.vram_reservation_mb
                        gs.reserved_compute_slots += need_slots
                        gs.active_cost += job.estimate.estimated_cost

                        sub = job.system.work_subdir or job.system.name
                        jdir = self.config.work_dir / sub
                        job_dirs[job.system.name] = jdir

                        src_outdir: Path | None = None
                        copy_src = job.system.copy_outdir_from or job.system.depends_on
                        if copy_src is not None and copy_src in job_dirs:
                            src_outdir = job_dirs[copy_src] / "out"

                        fut = executor.submit(
                            run_dft_worker,
                            job.system,
                            plan,
                            qe_bin_dir=self.config.qe_bin_dir,
                            job_dir=jdir,
                            source_outdir=src_outdir,
                            mps_env=mps_env,
                            global_extra_env=self.config.extra_env,
                            nvhpc_env=self._nvhpc_env,
                            batch_t0=batch_t0,
                        )
                        in_flight[fut] = (job, gs, plan)
                        if len(in_flight) > max_active_observed:
                            max_active_observed = len(in_flight)

                        if self.config.verbose:
                            print(
                                f"[launch t={time.perf_counter() - batch_t0:6.2f}s] {job.system.name:<24s} "
                                f"gpu={plan.gpu_index} est_vram={job.vram_mb:5d}MiB "
                                f"slots={plan.multi_slots} ks={plan.kstreams} np={plan.np_ranks} "
                                f"active={len(in_flight)}",
                                flush=True,
                            )

                while pending or in_flight:
                    _dispatch_ready()
                    if not in_flight:
                        if pending:
                            raise RuntimeError("Deadlock: pending systems cannot be scheduled.")
                        break

                    done_futs, _ = concurrent.futures.wait(
                        in_flight.keys(),
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done_futs:
                        job, gs, plan = in_flight.pop(fut)
                        need_slots = min(job.estimate.compute_slots, gs.max_concurrent)
                        gs.active_count -= 1
                        gs.reserved_vram_mb = max(0, gs.reserved_vram_mb - plan.vram_reservation_mb)
                        gs.reserved_compute_slots = max(0, gs.reserved_compute_slots - need_slots)
                        gs.active_cost = max(0.0, gs.active_cost - job.estimate.estimated_cost)
                        if plan.cpu_cores:
                            self._core_alloc.release(plan.cpu_cores)

                        res = fut.result()
                        res.retries = job.retries

                        # Automatic OOM retry with VRAM inflation and concurrency backoff
                        if res.oom_detected and job.retries < self.config.max_oom_retries:
                            job.retries += 1
                            job.vram_mb = min(gs.vram_cap_mb, int(job.vram_mb * 1.5))
                            gs.max_concurrent = max(1, gs.max_concurrent - 1)
                            pending.append(job)
                            if self.config.verbose:
                                print(
                                    f"[oom-retry] {job.system.name} retry={job.retries} "
                                    f"new_est_vram={job.vram_mb}MiB gpu{gs.device.index}_max_conc={gs.max_concurrent}",
                                    flush=True,
                                )
                            continue

                        completed_results[job.original_index] = res
                        completed_by_name[job.system.name] = res
                        if self.config.verbose:
                            status = "OK" if res.converged else f"FAIL({res.error_message[:40]})"
                            e_str = (
                                f"E={res.free_energy_ry:.8f}Ry"
                                if res.free_energy_ry is not None
                                else (f"freqs={len(res.freqs_cm1)}" if res.freqs_cm1 else "")
                            )
                            print(
                                f"[done   t={res.end_offset_s:6.2f}s] {res.name:<24s} "
                                f"{status:<6s} wall={res.wall_s:6.2f}s qe={res.qe_wall_s or 0.0:6.2f}s "
                                f"{e_str} gpu={res.gpu_index}",
                                flush=True,
                            )

            total_wall_s = time.perf_counter() - batch_t0
            telemetry = telemetry_mon.stop()

        ordered_results = [completed_results[i] for i in range(len(systems))]
        sum_wall = sum(r.wall_s for r in ordered_results)
        n_ok = sum(1 for r in ordered_results if r.converged)

        return BatchSummary(
            strategy="inflight",
            n_systems=len(systems),
            n_succeeded=n_ok,
            n_failed=len(systems) - n_ok,
            total_wall_s=round(total_wall_s, 4),
            sum_system_wall_s=round(sum_wall, 4),
            effective_parallelism=round(sum_wall / total_wall_s, 3) if total_wall_s > 0 else 1.0,
            max_concurrent_active=max_active_observed,
            gpu_ids=gpu_ids,
            mps_enabled=mps_mgr.active or self.config.use_mps,
            results=ordered_results,
            telemetry=telemetry,
        )


class BinningDFTBatcher:
    """Static constant-volume bin-packing DFT batcher (TorchSim BinningAutoBatcher analogue).

    Groups dependency waves into VRAM-bounded bins via First-Fit Decreasing and
    executes each bin concurrently across all available GPUs.
    """

    def __init__(self, config: BatchConfig | None = None) -> None:
        self.config = config or BatchConfig()
        self._gpus = discover_gpus(self.config.gpu_ids)
        self._nvhpc_env = discover_nvhpc_env()
        self._core_alloc = CPUCoreAllocator()

    def run(self, systems: list[DFTSystem]) -> BatchSummary:
        if not systems:
            raise ValueError("systems list must not be empty.")

        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        gpu_ids = [g.index for g in self._gpus]
        n_gpus = len(self._gpus)
        min_cap_mb = min(int(g.total_vram_mb * self.config.max_vram_fraction) for g in self._gpus)

        est_slots = min(self.config.max_concurrent_per_gpu, max(1, len(systems) // n_gpus))
        estimates = {s.name: estimate_resources(s, multi_slots=est_slots) for s in systems}
        priorities = _compute_priorities(systems, estimates)

        # Partition into topological dependency waves
        by_name = {s.name: idx for idx, s in enumerate(systems)}
        depth: dict[str, int] = {}

        def _get_depth(name: str) -> int:
            if name in depth:
                return depth[name]
            dep = systems[by_name[name]].depends_on
            d = 0 if dep is None else _get_depth(dep) + 1
            depth[name] = d
            return d

        waves: dict[int, list[_QueuedJob]] = {}
        for idx, s in enumerate(systems):
            d = _get_depth(s.name)
            waves.setdefault(d, []).append(
                _QueuedJob(
                    original_index=idx,
                    system=s,
                    estimate=estimates[s.name],
                    effective_priority=priorities[s.name],
                    vram_mb=estimates[s.name].estimated_vram_mb,
                )
            )

        completed_results: dict[int, DFTResult] = {}
        job_dirs: dict[str, Path] = {}
        max_active_observed = 0

        mps_mgr = CUDAMPSManager(
            gpu_ids,
            enabled=self.config.use_mps,
            pipe_dir=self.config.mps_pipe_dir,
            log_dir=self.config.mps_log_dir,
        )
        telemetry_mon = GPUTelemetryMonitor(gpu_ids, interval_s=self.config.telemetry_interval_s)

        with mps_mgr:
            mps_env = mps_mgr.env_overrides()
            telemetry_mon.start()
            batch_t0 = time.perf_counter()

            for wave_id in sorted(waves.keys()):
                bins = to_constant_volume_bins(
                    waves[wave_id],
                    max_volume=min_cap_mb * n_gpus,
                    max_items_per_bin=self.config.max_concurrent_per_gpu * n_gpus,
                )
                for b in bins:
                    max_active_observed = max(max_active_observed, len(b))
                    per_gpu_slots = max(1, (len(b) + n_gpus - 1) // n_gpus)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(b)) as ex:
                        futs: dict[concurrent.futures.Future[DFTResult], tuple[_QueuedJob, ResourcePlan]] = {}
                        for pos, job in enumerate(b):
                            gpu = self._gpus[pos % n_gpus]
                            gs = _GPUSlotState(
                                device=gpu,
                                vram_cap_mb=int(gpu.total_vram_mb * self.config.max_vram_fraction),
                                max_concurrent=self.config.max_concurrent_per_gpu,
                                active_count=per_gpu_slots - 1,
                            )
                            plan = _plan_job_resources(
                                job,
                                gs,
                                remaining_jobs=len(b),
                                n_gpus=n_gpus,
                                config=self.config,
                                core_alloc=self._core_alloc,
                            )
                            sub = job.system.work_subdir or job.system.name
                            jdir = self.config.work_dir / sub
                            job_dirs[job.system.name] = jdir
                            copy_src = job.system.copy_outdir_from or job.system.depends_on
                            src_outdir = job_dirs[copy_src] / "out" if copy_src and copy_src in job_dirs else None
                            fut = ex.submit(
                                run_dft_worker,
                                job.system,
                                plan,
                                qe_bin_dir=self.config.qe_bin_dir,
                                job_dir=jdir,
                                source_outdir=src_outdir,
                                mps_env=mps_env,
                                global_extra_env=self.config.extra_env,
                                nvhpc_env=self._nvhpc_env,
                                batch_t0=batch_t0,
                            )
                            futs[fut] = (job, plan)

                        for fut in concurrent.futures.as_completed(futs):
                            job, plan = futs[fut]
                            if plan.cpu_cores:
                                self._core_alloc.release(plan.cpu_cores)
                            completed_results[job.original_index] = fut.result()

            total_wall_s = time.perf_counter() - batch_t0
            telemetry = telemetry_mon.stop()

        ordered_results = [completed_results[i] for i in range(len(systems))]
        sum_wall = sum(r.wall_s for r in ordered_results)
        n_ok = sum(1 for r in ordered_results if r.converged)

        return BatchSummary(
            strategy="binning",
            n_systems=len(systems),
            n_succeeded=n_ok,
            n_failed=len(systems) - n_ok,
            total_wall_s=round(total_wall_s, 4),
            sum_system_wall_s=round(sum_wall, 4),
            effective_parallelism=round(sum_wall / total_wall_s, 3) if total_wall_s > 0 else 1.0,
            max_concurrent_active=max_active_observed,
            gpu_ids=gpu_ids,
            mps_enabled=mps_mgr.active or self.config.use_mps,
            results=ordered_results,
            telemetry=telemetry,
        )
