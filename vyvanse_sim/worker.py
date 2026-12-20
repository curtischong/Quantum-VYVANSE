"""Worker execution engine for running individual pw.x / ph.x jobs on assigned GPUs."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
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

    # Prefer comm_libs/mpi/bin (wrapper scripts) rather than hidden .bin/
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
    # Add HPC-X / OpenMPI / UCX shared libraries & OPAL_PREFIX so direct singleton pw.x/ph.x works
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

    def _pin() -> None:
        os.sched_setaffinity(0, set(cores))

    return _pin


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
) -> DFTResult:
    """Execute one pw.x or ph.x job with isolated workspace, GPU pinning, and MPS env."""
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

    exe = qe_bin_dir / f"{system.program}.x"
    if not exe.exists():
        raise FileNotFoundError(f"Quantum-VYVANSE binary not found: {exe}")

    env = os.environ.copy()
    if nvhpc_env:
        env.update(nvhpc_env)
    env["CUDA_VISIBLE_DEVICES"] = str(plan.gpu_index)
    env["OMP_NUM_THREADS"] = str(plan.omp_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NO_STOP_MESSAGE"] = "1"
    env["UCX_LOG_LEVEL"] = "fatal"
    env["UCX_TLS"] = "self,sm,cuda_copy,cuda_ipc"
    env["OMPI_MCA_coll_hcoll_enable"] = "0"
    env["OMPI_MCA_coll_ucc_enable"] = "0"
    env["OMPI_MCA_btl_openib_allow_ib"] = "0"

    # Shared-GPU multi-system resource controls read by Quantum-VYVANSE CUDA/Fortran engine
    env["QE_GPU_MULTI_SLOTS"] = str(plan.multi_slots)
    if plan.vram_budget_mb > 0:
        env["QE_GPU_VRAM_BUDGET_MB"] = str(plan.vram_budget_mb)
    if plan.kstreams >= 0:
        env["QE_GPU_KSTREAMS"] = str(plan.kstreams)

    if mps_env:
        env.update(mps_env)
    if global_extra_env:
        env.update(global_extra_env)
    if system.extra_env:
        env.update(system.extra_env)

    # Direct singleton launch if explicitly enabled, otherwise fast HPC-X mpirun
    if plan.direct_launch and plan.np_ranks == 1:
        cmd = [str(exe), "-in", str(inp_path)]
    else:
        mpirun = shutil.which("mpirun", path=env.get("PATH")) or "mpirun"
        cmd = [
            mpirun,
            "--allow-run-as-root",
            "--oversubscribe",
            "--bind-to",
            "none",
            "-np",
            str(plan.np_ranks),
            str(exe),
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
