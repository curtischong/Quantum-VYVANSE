"""Worker execution engine for pw.x / ph.x jobs: persistent warm GPU daemons & direct launch."""

from __future__ import annotations

import concurrent.futures
import glob
import os
import queue
import re
import select
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from vyvanse_sim.parser import parse_qe_output
from vyvanse_sim.types import DFTResult, DFTSystem, ResourcePlan


def discover_nvhpc_env() -> dict[str, str]:
    """Build PATH and LD_LIBRARY_PATH entries for NVIDIA HPC SDK + HPC-X if installed."""
    nvhpc_root = os.environ.get("NVHPC", "")
    if not nvhpc_root or not Path(nvhpc_root).is_dir():
        candidates = sorted(glob.glob("/opt/nvidia/hpc_sdk/Linux_x86_64/2*"))
        if not candidates:
            return {}
        nvhpc_root = candidates[-1]

    nv = Path(nvhpc_root)
    cuda_dirs = sorted(glob.glob(str(nv / "cuda" / "12.*"))) or sorted(glob.glob(str(nv / "cuda" / "1*")))
    cuda_dir = Path(cuda_dirs[-1]) if cuda_dirs else nv / "cuda"
    cuda_ver = cuda_dir.name

    ompi_bin: Path | None = None
    mpi_bin_cand = nv / "comm_libs" / "mpi" / "bin"
    if mpi_bin_cand.is_dir():
        ompi_bin = mpi_bin_cand
    else:
        for mp in (nv / "comm_libs").rglob("mpirun"):
            if mp.parent.name != ".bin" and (mp.is_file() or mp.is_symlink()):
                ompi_bin = mp.parent
                break

    path_parts = [str(nv / "compilers" / "bin")]
    if ompi_bin is not None:
        path_parts.append(str(ompi_bin))
    path_parts.append(str(cuda_dir / "bin"))
    existing_path = os.environ.get("PATH", "")
    if existing_path:
        path_parts.append(existing_path)

    lib_parts = [
        str(nv / "compilers" / "lib"),
        str(nv / "math_libs" / "lib64"),
        str(cuda_dir / "lib64"),
    ]
    extra_mpi_env: dict[str, str] = {}
    hpcx_roots = sorted(glob.glob(str(nv / "comm_libs" / cuda_ver / "hpcx" / "hpcx-*")))
    if hpcx_roots:
        hpcx = Path(hpcx_roots[-1])
        ompi_dir = hpcx / "ompi"
        extra_mpi_env["HPCX_DIR"] = str(hpcx)
        extra_mpi_env["HPCX_MPI_DIR"] = str(ompi_dir)
        extra_mpi_env["OMPI_HOME"] = str(ompi_dir)
        extra_mpi_env["OPAL_PREFIX"] = str(ompi_dir)
        extra_mpi_env["HPCX_UCX_DIR"] = str(hpcx / "ucx" / "mt")
        for sub in ("ompi/lib", "ucx/mt/lib", "ucx/lib", "hcoll/lib", "sharp/lib", "ucc/lib"):
            p = hpcx / sub
            if p.is_dir():
                lib_parts.append(str(p))
    elif ompi_bin is not None:
        ompi_lib = ompi_bin.parent / "lib"
        if ompi_lib.is_dir():
            lib_parts.append(str(ompi_lib))

    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        lib_parts.append(existing_ld)

    res = {
        "NVHPC": str(nv),
        "CUDADIR": str(cuda_dir),
        "PATH": ":".join(path_parts),
        "LD_LIBRARY_PATH": ":".join(lib_parts),
    }
    res.update(extra_mpi_env)
    return res


def _rewrite_qe_paths(
    input_text: str,
    *,
    outdir: Path,
    pseudo_dir: Path | None,
) -> str:
    """Rewrite outdir (and optionally pseudo_dir) in a QE input deck to isolated paths."""
    updated = re.sub(
        r"(outdir\s*=\s*)['\"][^'\"]*['\"]",
        rf"\1'{outdir}'",
        input_text,
        flags=re.IGNORECASE,
    )
    if pseudo_dir is not None:
        updated = re.sub(
            r"(pseudo_dir\s*=\s*)['\"][^'\"]*['\"]",
            rf"\1'{pseudo_dir}'",
            updated,
            flags=re.IGNORECASE,
        )
    return updated


def _make_preexec_pin(cores: tuple[int, ...]) -> object | None:
    if not cores:
        return None
    cores_set = set(cores)

    def _pin() -> None:
        os.sched_setaffinity(0, cores_set)

    return _pin


def _build_base_qe_env(
    *,
    gpu_index: int,
    omp_threads: int,
    multi_slots: int,
    vram_budget_mb: int,
    kstreams: int,
    mps_env: dict[str, str] | None,
    global_extra_env: dict[str, str] | None,
    system_extra_env: dict[str, str] | None,
    nvhpc_env: dict[str, str] | None,
    tmpdir: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    if nvhpc_env:
        env.update(nvhpc_env)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_PROC_BIND"] = "false"
    env["NO_STOP_MESSAGE"] = "1"
    env["UCX_LOG_LEVEL"] = "fatal"
    env["UCX_TLS"] = "self,sm,cuda_copy,cuda_ipc"
    env["OMPI_MCA_coll_hcoll_enable"] = "0"
    env["OMPI_MCA_coll_ucc_enable"] = "0"
    env["OMPI_MCA_btl_openib_allow_ib"] = "0"
    env["OMPI_MCA_ess_singleton_isolated"] = "1"
    env["OMPI_MCA_hwloc_base_binding_policy"] = "none"
    env["PMIX_MCA_psec"] = "native"
    env["PMIX_MCA_gds"] = "hash"
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)

    env["QE_GPU_MULTI_SLOTS"] = str(multi_slots)
    if vram_budget_mb > 0:
        env["QE_GPU_VRAM_BUDGET_MB"] = str(vram_budget_mb)
    if kstreams >= 0:
        env["QE_GPU_KSTREAMS"] = str(kstreams)

    if mps_env:
        env.update(mps_env)
    if global_extra_env:
        env.update(global_extra_env)
    if system_extra_env:
        env.update(system_extra_env)
    return env


def _prepare_job_files(
    system: DFTSystem,
    job_dir: Path,
    source_outdir: Path | None,
) -> tuple[Path, Path]:
    if job_dir.exists():
        shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    outdir = job_dir / "out"

    if source_outdir is not None and source_outdir.exists():
        shutil.copytree(source_outdir, outdir)
    else:
        outdir.mkdir(parents=True, exist_ok=True)

    inp_name = "ph.in" if system.program == "ph" else "pw.in"
    out_name = "ph.out" if system.program == "ph" else "pw.out"
    inp_path = job_dir / inp_name
    out_path = job_dir / out_name

    rewritten_input = _rewrite_qe_paths(
        system.input_text,
        outdir=outdir,
        pseudo_dir=system.pseudo_dir,
    )
    inp_path.write_text(rewritten_input)
    return inp_path, out_path


class PersistentPWWorker:
    """Long-lived warm `pw.x` daemon (QE_BATCH_DAEMON=1) with ~2 ms per-job dispatch."""

    def __init__(
        self,
        *,
        exe: Path,
        gpu_index: int,
        multi_slots: int,
        vram_budget_mb: int,
        kstreams: int,
        cpu_cores: tuple[int, ...],
        mps_env: dict[str, str] | None,
        global_extra_env: dict[str, str] | None,
        nvhpc_env: dict[str, str] | None,
    ) -> None:
        self.exe = exe
        self.gpu_index = gpu_index
        self.multi_slots = multi_slots
        self.vram_budget_mb = vram_budget_mb
        self.kstreams = kstreams
        self.cpu_cores = cpu_cores
        self._mps_env = dict(mps_env or {})
        self._global_extra_env = dict(global_extra_env or {})
        self._nvhpc_env = dict(nvhpc_env or {})
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"vyv-w-g{gpu_index}-"))
        self._proc: subprocess.Popen[str] | None = None
        self._alive: bool = False

    @property
    def alive(self) -> bool:
        return self._alive and self._proc is not None and self._proc.poll() is None

    def start(self, boot_timeout_s: float = 45.0) -> None:
        env = _build_base_qe_env(
            gpu_index=self.gpu_index,
            omp_threads=1,
            multi_slots=self.multi_slots,
            vram_budget_mb=self.vram_budget_mb,
            kstreams=self.kstreams,
            mps_env=self._mps_env,
            global_extra_env=self._global_extra_env,
            system_extra_env={"QE_BATCH_DAEMON": "1"},
            nvhpc_env=self._nvhpc_env,
            tmpdir=self._tmpdir,
        )
        self._proc = subprocess.Popen(
            [str(self.exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            bufsize=1,
            preexec_fn=_make_preexec_pin(self.cpu_cores),
        )
        assert self._proc.stdout is not None
        ready_r, _, _ = select.select([self._proc.stdout], [], [], boot_timeout_s)
        if not ready_r:
            self.kill()
            raise RuntimeError(f"Persistent pw.x worker on GPU {self.gpu_index} timed out during boot.")
        line = self._proc.stdout.readline().strip()
        if line != "VYVANSE_READY":
            err = ""
            if self._proc.stderr is not None:
                try:
                    err = self._proc.stderr.read()[:400]
                except Exception:
                    pass
            self.kill()
            raise RuntimeError(f"Persistent pw.x worker on GPU {self.gpu_index} failed boot: {line!r} {err}")
        self._alive = True

    def run_job(
        self,
        system: DFTSystem,
        plan: ResourcePlan,
        *,
        job_dir: Path,
        source_outdir: Path | None = None,
        batch_t0: float = 0.0,
    ) -> DFTResult:
        if not self.alive:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        inp_path, out_path = _prepare_job_files(system, job_dir, source_outdir)
        start_t = time.perf_counter()
        start_offset = start_t - batch_t0 if batch_t0 > 0.0 else 0.0
        timed_out = False
        returncode = 0

        try:
            self._proc.stdin.write(f"RUN\n{inp_path}\n{out_path}\n")
            self._proc.stdin.flush()
            ready_r, _, _ = select.select([self._proc.stdout], [], [], system.timeout_s)
            if not ready_r:
                timed_out = True
                returncode = -9
                self.kill()
            else:
                ack = self._proc.stdout.readline().strip()
                if ack.startswith("VYVANSE_DONE"):
                    parts = ack.split()
                    returncode = int(parts[1]) if len(parts) > 1 else 0
                else:
                    returncode = self._proc.poll() or -1
                    self.kill()
        except Exception:
            returncode = -1
            self.kill()

        end_t = time.perf_counter()
        wall_s = end_t - start_t
        end_offset = end_t - batch_t0 if batch_t0 > 0.0 else wall_s

        text = out_path.read_text(errors="replace") if out_path.exists() else ""
        if not self.alive and self._proc is not None and self._proc.stderr is not None and not timed_out:
            try:
                err_tail = self._proc.stderr.read()
                if err_tail:
                    text = text + "\n" + err_tail
            except Exception:
                pass

        result = parse_qe_output(
            text,
            name=system.name,
            program=system.program,
            returncode=returncode,
            wall_s=wall_s,
            out_path=str(out_path),
            timed_out=timed_out,
        )
        result.gpu_index = plan.gpu_index
        result.np_ranks = 1
        result.nk_pools = 1
        result.multi_slots = self.multi_slots
        result.start_offset_s = round(start_offset, 4)
        result.end_offset_s = round(end_offset, 4)
        return result

    def kill(self) -> None:
        self._alive = False
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                self._proc.wait(timeout=3.0)
            except Exception:
                pass
            self._proc = None

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=5.0)
            except Exception:
                self.kill()
        self._alive = False
        self._proc = None
        if self._tmpdir.exists():
            shutil.rmtree(self._tmpdir, ignore_errors=True)


class PersistentPWPool:
    """Per-GPU pool of warm persistent `pw.x` daemons with parallel warmup & fault recovery."""

    def __init__(
        self,
        *,
        qe_bin_dir: Path,
        mps_env_by_gpu: dict[int, dict[str, str]],
        global_extra_env: dict[str, str] | None,
        nvhpc_env: dict[str, str] | None,
    ) -> None:
        self._exe = qe_bin_dir / "pw.x"
        self._mps_env_by_gpu = {g: dict(e) for g, e in mps_env_by_gpu.items()}
        self._global_extra_env = dict(global_extra_env or {})
        self._nvhpc_env = dict(nvhpc_env or {})
        self._queues: dict[int, queue.LifoQueue[PersistentPWWorker]] = {}
        self._all_workers: list[PersistentPWWorker] = []
        self._lock = threading.Lock()

    def _get_queue(self, gpu_index: int) -> queue.LifoQueue[PersistentPWWorker]:
        with self._lock:
            q = self._queues.get(gpu_index)
            if q is None:
                q = queue.LifoQueue()
                self._queues[gpu_index] = q
            return q

    def _spawn_worker(
        self,
        *,
        gpu_index: int,
        multi_slots: int,
        vram_budget_mb: int,
        kstreams: int,
        cpu_cores: tuple[int, ...],
    ) -> PersistentPWWorker:
        worker = PersistentPWWorker(
            exe=self._exe,
            gpu_index=gpu_index,
            multi_slots=multi_slots,
            vram_budget_mb=vram_budget_mb,
            kstreams=kstreams,
            cpu_cores=cpu_cores,
            mps_env=self._mps_env_by_gpu.get(gpu_index),
            global_extra_env=self._global_extra_env,
            nvhpc_env=self._nvhpc_env,
        )
        worker.start()
        with self._lock:
            self._all_workers.append(worker)
        return worker

    def warmup(
        self,
        per_gpu_specs: list[tuple[int, int, int, int, tuple[int, ...]]],
    ) -> float:
        """Boot persistent workers in parallel across all GPUs; returns boot wall seconds."""
        if not per_gpu_specs:
            return 0.0
        t0 = time.perf_counter()

        def _boot_one(spec: tuple[int, int, int, int, tuple[int, ...]]) -> None:
            gid, mslots, vbud, ks, cores = spec
            w = self._spawn_worker(
                gpu_index=gid,
                multi_slots=mslots,
                vram_budget_mb=vbud,
                kstreams=ks,
                cpu_cores=cores,
            )
            self._get_queue(gid).put(w)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(per_gpu_specs)) as ex:
            list(ex.map(_boot_one, per_gpu_specs))
        return time.perf_counter() - t0

    def acquire(self, plan: ResourcePlan) -> PersistentPWWorker:
        """Pop a warm worker for `plan.gpu_index` or lazily spawn one on demand."""
        q = self._get_queue(plan.gpu_index)
        while True:
            try:
                w = q.get_nowait()
            except queue.Empty:
                break
            if w.alive:
                return w
            w.close()
        return self._spawn_worker(
            gpu_index=plan.gpu_index,
            multi_slots=plan.multi_slots,
            vram_budget_mb=plan.vram_budget_mb,
            kstreams=plan.kstreams,
            cpu_cores=plan.cpu_cores,
        )

    def release(self, worker: PersistentPWWorker) -> None:
        if worker.alive:
            self._get_queue(worker.gpu_index).put(worker)
        else:
            worker.close()

    def close(self) -> None:
        with self._lock:
            workers = list(self._all_workers)
            self._all_workers.clear()
            self._queues.clear()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(32, len(workers)))) as ex:
            list(ex.map(lambda w: w.close(), workers))


def run_dft_worker(
    system: DFTSystem,
    plan: ResourcePlan,
    *,
    qe_bin_dir: Path,
    job_dir: Path,
    source_outdir: Path | None = None,
    mps_env: dict[str, str] | None = None,
    global_extra_env: dict[str, str] | None = None,
    nvhpc_env: dict[str, str] | None = None,
    batch_t0: float = 0.0,
    persistent_pool: PersistentPWPool | None = None,
) -> DFTResult:
    """Execute one pw.x or ph.x job via persistent warm daemon or direct/MPI launch."""
    can_use_daemon = (
        persistent_pool is not None
        and plan.use_persistent_worker
        and system.program == "pw"
        and plan.np_ranks == 1
        and not system.extra_env
    )
    if can_use_daemon and persistent_pool is not None:
        worker = persistent_pool.acquire(plan)
        try:
            return worker.run_job(
                system,
                plan,
                job_dir=job_dir,
                source_outdir=source_outdir,
                batch_t0=batch_t0,
            )
        finally:
            persistent_pool.release(worker)

    inp_path, out_path = _prepare_job_files(system, job_dir, source_outdir)
    exe = qe_bin_dir / f"{system.program}.x"
    if not exe.exists():
        raise FileNotFoundError(f"Quantum-VYVANSE binary not found: {exe}")

    tmpdir = job_dir / ".tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    multi_gpu = plan.np_ranks > 1 and len(plan.gpu_indices) > 1
    env = _build_base_qe_env(
        gpu_index=plan.gpu_index,
        omp_threads=plan.omp_threads,
        multi_slots=plan.multi_slots,
        vram_budget_mb=plan.vram_budget_mb,
        kstreams=plan.kstreams,
        mps_env=None if multi_gpu else mps_env,
        global_extra_env=global_extra_env,
        system_extra_env=system.extra_env,
        nvhpc_env=nvhpc_env,
        tmpdir=tmpdir,
    )

    if plan.direct_launch and plan.np_ranks == 1:
        cmd = [str(exe), "-in", str(inp_path)]
    else:
        mpirun = shutil.which("mpirun", path=env.get("PATH")) or "mpirun"
        target_exe = str(exe)
        if multi_gpu:
            # Map each MPI local rank to its dedicated physical GPU across NVLink
            gpu_csv = ",".join(str(g) for g in plan.gpu_indices)
            env["CUDA_VISIBLE_DEVICES"] = gpu_csv
            wrapper = job_dir / "rank_gpu.sh"
            wrapper.write_text(
                "#!/usr/bin/env bash\n"
                f"GPUS=({' '.join(str(g) for g in plan.gpu_indices)})\n"
                "RANK=${OMPI_COMM_WORLD_LOCAL_RANK:-0}\n"
                "export CUDA_VISIBLE_DEVICES=${GPUS[$((RANK % ${#GPUS[@]}))]}\n"
                f"exec {exe} \"$@\"\n"
            )
            wrapper.chmod(0o755)
            target_exe = str(wrapper)
        cmd = [
            mpirun,
            "--allow-run-as-root",
            "--oversubscribe",
            "--bind-to",
            "none",
            "-np",
            str(plan.np_ranks),
            target_exe,
        ]
        if plan.nk_pools > 1:
            cmd += ["-nk", str(plan.nk_pools)]
        cmd += ["-in", str(inp_path)]

    start_t = time.perf_counter()
    start_offset = start_t - batch_t0 if batch_t0 > 0.0 else 0.0
    timed_out = False
    returncode = 0

    try:
        with open(out_path, "w") as fout:
            proc = subprocess.run(
                cmd,
                cwd=str(job_dir),
                env=env,
                stdout=fout,
                stderr=subprocess.STDOUT,
                timeout=system.timeout_s,
                preexec_fn=_make_preexec_pin(plan.cpu_cores),
            )
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        returncode = -9

    end_t = time.perf_counter()
    wall_s = end_t - start_t
    end_offset = end_t - batch_t0 if batch_t0 > 0.0 else wall_s

    text = out_path.read_text(errors="replace") if out_path.exists() else ""
    result = parse_qe_output(
        text,
        name=system.name,
        program=system.program,
        returncode=returncode,
        wall_s=wall_s,
        out_path=str(out_path),
        timed_out=timed_out,
    )
    result.gpu_index = plan.gpu_index
    result.np_ranks = plan.np_ranks
    result.nk_pools = plan.nk_pools
    result.multi_slots = plan.multi_slots
    result.start_offset_s = round(start_offset, 4)
    result.end_offset_s = round(end_offset, 4)
    return result
