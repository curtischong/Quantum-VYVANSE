"""TorchSim-inspired multi-system DFT AutoBatchers for high-throughput GPU execution.

Provides two complementary batching strategies mirroring TorchSim's architecture:
  - InFlightDFTBatcher: Zero-barrier dynamic hot-swapping across 1..N GPUs using
    per-GPU isolated CUDA MPS daemons, persistent warm `pw.x` GPU worker pools
    (~2 ms dispatch latency), VRAM-driven auto-concurrency, NUMA-local CPU affinity,
    heavy-job anti-collision isolation, and automatic OOM retry backoff.
  - BinningDFTBatcher: TorchSim Best-Fit Decreasing constant-volume bin packing
    across VRAM-bounded waves with persistent warm workers and order restoration.

Both batchers support context-manager reuse (`with InFlightDFTBatcher(cfg) as b:`)
to keep GPU MPS daemons and persistent `pw.x` workers warm across repeated batches.
"""

from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass
from pathlib import Path

from vyvanse_sim.gpu import (
    CPUCoreAllocator,
    GPUTelemetryMonitor,
    discover_gpu_numa_cores,
    discover_gpus,
)
from vyvanse_sim.memory import compute_auto_concurrency, estimate_resources
from vyvanse_sim.mps import PerGPUMPSPool
from vyvanse_sim.types import (
    BatchConfig,
    BatchSummary,
    DFTResult,
    DFTSystem,
    GPUDevice,
    ResourceEstimate,
    ResourcePlan,
)
from vyvanse_sim.worker import PersistentPWPool, discover_nvhpc_env, run_dft_worker


@dataclass
class _GPUSlotState:
    device: GPUDevice
    vram_cap_mb: int
    max_concurrent: int
    reserved_vram_mb: int = 0
    reserved_compute_slots: int = 0
    active_count: int = 0
    active_cost: float = 0.0
    has_saturating_job: bool = False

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
    """Best-Fit Decreasing bin packing by estimated VRAM (matching TorchSim)."""
    ordered = sorted(items, key=lambda j: (j.vram_mb, j.estimate.estimated_cost), reverse=True)
    bins: list[list[_QueuedJob]] = []
    bin_volumes: list[int] = []

    for item in ordered:
        candidates = [
            i
            for i, b in enumerate(bins)
            if len(b) < max_items_per_bin and bin_volumes[i] + item.vram_mb <= max_volume
        ]
        if candidates:
            # TorchSim Best-Fit: pick the most-full bin that still fits
            best = max(candidates, key=lambda i: bin_volumes[i])
            bins[best].append(item)
            bin_volumes[best] += item.vram_mb
        else:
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
        prereq_bonus = 1.0e6 if dependents[name] else 0.0
        val = prereq_bonus + base + child_max
        memo[name] = val
        return val

    return {s.name: s.priority * 1.0e5 + _crit_cost(s.name, set()) for s in systems}


def _job_slot_weight(job: _QueuedJob, gs: _GPUSlotState, n_gpus: int) -> int:
    """Compute SM/compute slot reservation for anti-collision packing."""
    est = job.estimate
    if est.is_gpu_saturating:
        if n_gpus >= 2:
            # Dedicate the entire GPU to a 100%-saturating supercell (e.g. Fe64)
            return gs.max_concurrent
        # On 1 GPU, leave room for up to 4 companion jobs (5 total active) so fe64 isn't starved
        return max(2, gs.max_concurrent - 4)
    return min(est.compute_slots, gs.max_concurrent)


def _plan_job_resources(
    job: _QueuedJob,
    gpu_state: _GPUSlotState,
    *,
    remaining_jobs: int,
    n_gpus: int,
    idle_gpus: list[_GPUSlotState],
    config: BatchConfig,
    core_alloc: CPUCoreAllocator,
) -> ResourcePlan:
    """Build a NUMA-aware shared-GPU ResourcePlan adapting kstreams, VRAM, and persistence."""
    est = job.estimate
    projected_slots = max(1, min(gpu_state.max_concurrent, gpu_state.active_count + 1))
    expected_concurrency = max(
        projected_slots,
        min(gpu_state.max_concurrent, max(1, (remaining_jobs + n_gpus - 1) // n_gpus)),
    )

    dedicated_solo = est.is_gpu_saturating and n_gpus >= 2 and gpu_state.active_count == 0
    if dedicated_solo:
        multi_slots = 1
        kstreams = -1
    elif expected_concurrency >= 4:
        multi_slots = expected_concurrency
        kstreams = 1
    elif expected_concurrency >= 2:
        multi_slots = expected_concurrency
        kstreams = 2
    else:
        multi_slots = 1
        kstreams = -1

    # Optional multi-GPU / multi-rank k-pool tail boost when few heavy multi-k jobs remain
    np_ranks = 1
    nk_pools = 1
    gpu_indices: tuple[int, ...] = (gpu_state.device.index,)
    is_heavy = est.nat >= 12 or est.nbnd_est >= 200 or est.estimated_cost >= 20.0
    if (
        config.enable_tail_boost
        and config.tail_boost_max_ranks > 1
        and is_heavy
        and not est.is_gpu_saturating
        and not est.is_phonon
        and not est.is_hybrid
        and est.nk_est >= 4
        and remaining_jobs <= max(1, n_gpus // 2)
        and gpu_state.active_count == 0
        and len(idle_gpus) >= 2
    ):
        np_ranks = min(config.tail_boost_max_ranks, len(idle_gpus), est.nk_est)
        nk_pools = np_ranks
        gpu_indices = tuple(g.device.index for g in idle_gpus[:np_ranks])

    vram_budget_mb = max(job.vram_mb, gpu_state.vram_cap_mb // max(1, multi_slots))
    vram_budget_mb = min(vram_budget_mb, gpu_state.vram_cap_mb)

    local_cores = core_alloc.cores_for_gpu(gpu_state.device.index)
    if dedicated_solo:
        cores_per_worker = min(len(local_cores), 8)
    else:
        cores_per_worker = max(1, min(4, len(local_cores) // max(1, gpu_state.max_concurrent))) * np_ranks
    cores = core_alloc.acquire(cores_per_worker, gpu_index=gpu_state.device.index) if config.pin_cpu_cores else ()

    # Use persistent warm daemon for shared-GPU pw.x jobs; saturating/multi-rank/ph.x get dedicated VRAM budget
    use_persistent = (
        config.persistent_workers
        and job.system.program == "pw"
        and np_ranks == 1
        and not dedicated_solo
        and not est.is_gpu_saturating
        and not job.system.extra_env
    )

    return ResourcePlan(
        gpu_index=gpu_state.device.index,
        vram_reservation_mb=min(job.vram_mb, gpu_state.vram_cap_mb),
        vram_budget_mb=vram_budget_mb,
        multi_slots=multi_slots,
        kstreams=kstreams,
        np_ranks=np_ranks,
        nk_pools=nk_pools,
        omp_threads=1,
        cpu_cores=cores,
        direct_launch=config.direct_launch and np_ranks == 1,
        gpu_indices=gpu_indices,
        use_persistent_worker=use_persistent,
    )


class _BatchRuntimeMixin:
    """Shared lifecycle for per-GPU MPS daemons & persistent warm `pw.x` worker pools."""

    config: BatchConfig
    _gpus: list[GPUDevice]
    _numa_cores: dict[int, list[int]]
    _nvhpc_env: dict[str, str]
    _core_alloc: CPUCoreAllocator
    _mps_pool: PerGPUMPSPool | None
    _pw_pool: PersistentPWPool | None
    _runtime_owned: bool

    def _init_runtime_fields(self, config: BatchConfig | None) -> None:
        self.config = config or BatchConfig()
        self._gpus = discover_gpus(self.config.gpu_ids)
        gpu_ids = [g.index for g in self._gpus]
        self._numa_cores = discover_gpu_numa_cores(gpu_ids)
        self._nvhpc_env = discover_nvhpc_env()
        self._core_alloc = CPUCoreAllocator(self._numa_cores)
        self._mps_pool = None
        self._pw_pool = None
        self._runtime_owned = False

    @property
    def gpus(self) -> list[GPUDevice]:
        return list(self._gpus)

    def start(self) -> None:
        """Start per-GPU isolated CUDA MPS daemons and initialize persistent worker pool."""
        if self._mps_pool is not None:
            return
        gpu_ids = [g.index for g in self._gpus]
        self._mps_pool = PerGPUMPSPool(
            gpu_ids,
            enabled=self.config.use_mps,
            pipe_root=self.config.mps_pipe_dir,
            log_root=self.config.mps_log_dir,
            numa_cores=self._numa_cores,
        )
        self._mps_pool.start()
        if self.config.persistent_workers:
            mps_envs = {g: self._mps_pool.env_for_gpu(g) for g in gpu_ids}
            self._pw_pool = PersistentPWPool(
                qe_bin_dir=self.config.qe_bin_dir,
                mps_env_by_gpu=mps_envs,
                global_extra_env=self.config.extra_env,
                nvhpc_env=self._nvhpc_env,
            )

    def warmup(
        self,
        per_gpu_slots: int | dict[int, int] | None = None,
        *,
        systems: list[DFTSystem] | None = None,
    ) -> float:
        """Pre-boot persistent warm `pw.x` daemons across all GPUs in parallel."""
        self.start()
        if self._pw_pool is None:
            return 0.0
        auto_slots: dict[int, int] | None = None
        if per_gpu_slots is None and systems:
            auto_slots = compute_auto_concurrency(
                systems,
                self._gpus,
                max_vram_fraction=self.config.max_vram_fraction,
                total_cpu_cores=self._core_alloc.total_cores,
                requested_max_per_gpu=self.config.max_concurrent_per_gpu,
            )
        specs: list[tuple[int, int, int, int, tuple[int, ...]]] = []
        for g in self._gpus:
            if isinstance(per_gpu_slots, dict):
                n_slots = per_gpu_slots.get(g.index, 8)
            elif isinstance(per_gpu_slots, int):
                n_slots = per_gpu_slots
            elif auto_slots is not None:
                n_slots = auto_slots.get(g.index, 16)
            else:
                n_slots = self.config.max_concurrent_per_gpu or 16
            n_slots = max(1, n_slots)
            vcap = int(g.total_vram_mb * self.config.max_vram_fraction)
            vbud = max(2200, vcap // n_slots)
            ks = 1 if n_slots >= 4 else (2 if n_slots >= 2 else -1)
            local = self._core_alloc.cores_for_gpu(g.index)
            c_per = max(1, min(4, len(local) // n_slots))
            for slot_i in range(n_slots):
                cores = (
                    tuple(local[(slot_i * c_per + k) % len(local)] for k in range(c_per))
                    if self.config.pin_cpu_cores and local
                    else ()
                )
                specs.append((g.index, n_slots, vbud, ks, cores))
        return self._pw_pool.warmup(specs)

    def close(self) -> None:
        if self._pw_pool is not None:
            self._pw_pool.close()
            self._pw_pool = None
        if self._mps_pool is not None:
            self._mps_pool.stop()
            self._mps_pool = None

    def __enter__(self) -> _BatchRuntimeMixin:
        self.start()
        self._runtime_owned = True
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self._runtime_owned = False
        self.close()


class InFlightDFTBatcher(_BatchRuntimeMixin):
    """Dynamic zero-barrier multi-system DFT batcher (TorchSim InFlightAutoBatcher analogue).

    Continuously packs ready DFT systems across all visible GPUs up to VRAM capacity
    using per-GPU isolated CUDA MPS daemons and persistent warm `pw.x` GPU workers,
    hot-swapping completed jobs immediately with zero synchronization barriers.
    """

    def __init__(self, config: BatchConfig | None = None) -> None:
        self._init_runtime_fields(config)

    def run(self, systems: list[DFTSystem]) -> BatchSummary:
        """Execute all DFTSystems concurrently across GPUs and return results in original order."""
        if not systems:
            raise ValueError("systems list must not be empty.")

        names = [s.name for s in systems]
        if len(set(names)) != len(names):
            raise ValueError("All DFTSystem names in a batch must be unique.")

        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        gpu_ids = [g.index for g in self._gpus]

        per_gpu_limits = compute_auto_concurrency(
            systems,
            self._gpus,
            max_vram_fraction=self.config.max_vram_fraction,
            total_cpu_cores=self._core_alloc.total_cores,
            requested_max_per_gpu=self.config.max_concurrent_per_gpu,
        )
        avg_slots = max(1, sum(per_gpu_limits.values()) // len(self._gpus))
        estimates: dict[str, ResourceEstimate] = {
            s.name: estimate_resources(s, multi_slots=avg_slots) for s in systems
        }
        priorities = _compute_priorities(systems, estimates)

        gpu_states: list[_GPUSlotState] = [
            _GPUSlotState(
                device=g,
                vram_cap_mb=int(g.total_vram_mb * self.config.max_vram_fraction),
                max_concurrent=per_gpu_limits[g.index],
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
        in_flight: dict[concurrent.futures.Future[DFTResult], tuple[_QueuedJob, _GPUSlotState, ResourcePlan, int]] = {}

        ephemeral_runtime = self._mps_pool is None
        worker_boot_s = 0.0
        if ephemeral_runtime:
            self.start()

        assert self._mps_pool is not None
        telemetry_mon = GPUTelemetryMonitor(gpu_ids, interval_s=self.config.telemetry_interval_s)

        try:
            telemetry_mon.start()
            batch_t0 = time.perf_counter()

            max_workers = max(1, sum(gs.max_concurrent for gs in gpu_states))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:

                def _select_gpu(job: _QueuedJob) -> _GPUSlotState | None:
                    n_g = len(gpu_states)
                    candidates: list[_GPUSlotState] = []
                    for gs in gpu_states:
                        if gs.active_count >= gs.max_concurrent:
                            continue
                        # Protect dedicated GPU running a 100%-saturating supercell on multi-GPU
                        if n_g >= 2 and gs.has_saturating_job:
                            continue
                        if n_g >= 2 and job.estimate.is_gpu_saturating and gs.active_count > 0:
                            continue
                        # On 1 GPU, don't stack two saturating supercells simultaneously
                        if n_g == 1 and gs.has_saturating_job and job.estimate.is_gpu_saturating:
                            continue
                        need_slots = _job_slot_weight(job, gs, n_g)
                        vram_fits = gs.reserved_vram_mb + job.vram_mb <= gs.vram_cap_mb
                        compute_fits = gs.reserved_compute_slots + need_slots <= gs.max_concurrent
                        if (vram_fits and compute_fits) or gs.active_count == 0:
                            candidates.append(gs)
                    if not candidates:
                        return None
                    candidates.sort(key=lambda gs: (gs.active_cost, -gs.free_compute_slots, -gs.free_reserved_mb))
                    return candidates[0]

                def _dispatch_ready() -> None:
                    nonlocal max_active_observed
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
                        idle_gpus = [g for g in gpu_states if g.active_count == 0]
                        plan = _plan_job_resources(
                            job,
                            gs,
                            remaining_jobs=remaining,
                            n_gpus=len(gpu_states),
                            idle_gpus=idle_gpus,
                            config=self.config,
                            core_alloc=self._core_alloc,
                        )
                        need_slots = _job_slot_weight(job, gs, len(gpu_states))
                        gs.active_count += 1
                        gs.reserved_vram_mb += plan.vram_reservation_mb
                        gs.reserved_compute_slots += need_slots
                        gs.active_cost += job.estimate.estimated_cost
                        if job.estimate.is_gpu_saturating:
                            gs.has_saturating_job = True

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
                            mps_env=self._mps_pool.env_for_gpu(plan.gpu_index),
                            global_extra_env=self.config.extra_env,
                            nvhpc_env=self._nvhpc_env,
                            batch_t0=batch_t0,
                            persistent_pool=self._pw_pool,
                        )
                        in_flight[fut] = (job, gs, plan, need_slots)
                        if len(in_flight) > max_active_observed:
                            max_active_observed = len(in_flight)

                        if self.config.verbose:
                            mode_tag = "warm" if plan.use_persistent_worker else ("direct" if plan.direct_launch else f"mpi{plan.np_ranks}")
                            print(
                                f"[launch t={time.perf_counter() - batch_t0:6.2f}s] {job.system.name:<24s} "
                                f"gpu={plan.gpu_index} est_vram={job.vram_mb:5d}MiB "
                                f"slots={plan.multi_slots:2d} ks={plan.kstreams:2d} mode={mode_tag:<6s} "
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
                        job, gs, plan, need_slots = in_flight.pop(fut)
                        gs.active_count -= 1
                        gs.reserved_vram_mb = max(0, gs.reserved_vram_mb - plan.vram_reservation_mb)
                        gs.reserved_compute_slots = max(0, gs.reserved_compute_slots - need_slots)
                        gs.active_cost = max(0.0, gs.active_cost - job.estimate.estimated_cost)
                        if job.estimate.is_gpu_saturating:
                            gs.has_saturating_job = False
                        if plan.cpu_cores:
                            self._core_alloc.release(plan.cpu_cores)

                        res = fut.result()
                        res.retries = job.retries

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
        finally:
            if ephemeral_runtime:
                self.close()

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
            mps_enabled=self.config.use_mps,
            results=ordered_results,
            telemetry=telemetry,
            worker_boot_s=round(worker_boot_s, 4),
            throughput_sys_per_s=round(n_ok / total_wall_s, 3) if total_wall_s > 0 else 0.0,
        )


class BinningDFTBatcher(_BatchRuntimeMixin):
    """Static constant-volume bin-packing DFT batcher (TorchSim BinningAutoBatcher analogue).

    Groups dependency waves into VRAM-bounded bins via Best-Fit Decreasing and
    executes each bin concurrently across all available GPUs using per-GPU MPS
    and persistent warm `pw.x` daemons.
    """

    def __init__(self, config: BatchConfig | None = None) -> None:
        self._init_runtime_fields(config)

    def run(self, systems: list[DFTSystem]) -> BatchSummary:
        if not systems:
            raise ValueError("systems list must not be empty.")

        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        gpu_ids = [g.index for g in self._gpus]
        n_gpus = len(self._gpus)
        min_cap_mb = min(int(g.total_vram_mb * self.config.max_vram_fraction) for g in self._gpus)

        per_gpu_limits = compute_auto_concurrency(
            systems,
            self._gpus,
            max_vram_fraction=self.config.max_vram_fraction,
            total_cpu_cores=self._core_alloc.total_cores,
            requested_max_per_gpu=self.config.max_concurrent_per_gpu,
        )
        max_per_gpu = max(per_gpu_limits.values())
        estimates = {s.name: estimate_resources(s, multi_slots=max_per_gpu) for s in systems}
        priorities = _compute_priorities(systems, estimates)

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

        ephemeral_runtime = self._mps_pool is None
        if ephemeral_runtime:
            self.start()

        assert self._mps_pool is not None
        telemetry_mon = GPUTelemetryMonitor(gpu_ids, interval_s=self.config.telemetry_interval_s)

        try:
            telemetry_mon.start()
            batch_t0 = time.perf_counter()

            for wave_id in sorted(waves.keys()):
                bins = to_constant_volume_bins(
                    waves[wave_id],
                    max_volume=min_cap_mb * n_gpus,
                    max_items_per_bin=sum(per_gpu_limits.values()),
                )
                for b in bins:
                    max_active_observed = max(max_active_observed, len(b))
                    sat_jobs = [j for j in b if j.estimate.is_gpu_saturating] if n_gpus >= 2 else []
                    non_sat = [j for j in b if j not in sat_jobs]
                    n_ded = min(len(sat_jobs), n_gpus - 1) if non_sat else 0
                    shared_gpus = self._gpus[n_ded:] if n_ded > 0 else self._gpus
                    per_gpu_slots = max(1, (len(non_sat) + len(shared_gpus) - 1) // len(shared_gpus))
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(b)) as ex:
                        futs: dict[concurrent.futures.Future[DFTResult], tuple[_QueuedJob, ResourcePlan]] = {}
                        non_sat_pos = 0
                        sat_pos = 0
                        for job in b:
                            if n_ded > 0 and job.estimate.is_gpu_saturating and sat_pos < n_ded:
                                gpu = self._gpus[sat_pos]
                                sat_pos += 1
                                active_cnt = 0
                            else:
                                gpu = shared_gpus[non_sat_pos % len(shared_gpus)]
                                non_sat_pos += 1
                                active_cnt = per_gpu_slots - 1
                            gs = _GPUSlotState(
                                device=gpu,
                                vram_cap_mb=int(gpu.total_vram_mb * self.config.max_vram_fraction),
                                max_concurrent=per_gpu_limits[gpu.index],
                                active_count=active_cnt,
                            )
                            plan = _plan_job_resources(
                                job,
                                gs,
                                remaining_jobs=len(b),
                                n_gpus=n_gpus,
                                idle_gpus=[],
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
                                mps_env=self._mps_pool.env_for_gpu(plan.gpu_index),
                                global_extra_env=self.config.extra_env,
                                nvhpc_env=self._nvhpc_env,
                                batch_t0=batch_t0,
                                persistent_pool=self._pw_pool,
                            )
                            futs[fut] = (job, plan)

                        for fut in concurrent.futures.as_completed(futs):
                            job, plan = futs[fut]
                            if plan.cpu_cores:
                                self._core_alloc.release(plan.cpu_cores)
                            completed_results[job.original_index] = fut.result()

            total_wall_s = time.perf_counter() - batch_t0
            telemetry = telemetry_mon.stop()
        finally:
            if ephemeral_runtime:
                self.close()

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
            mps_enabled=self.config.use_mps,
            results=ordered_results,
            telemetry=telemetry,
            throughput_sys_per_s=round(n_ok / total_wall_s, 3) if total_wall_s > 0 else 0.0,
        )
