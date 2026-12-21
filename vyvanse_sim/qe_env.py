"""NVHPC / Quantum ESPRESSO runtime environment helpers for VYV3 state export."""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path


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


def rewrite_qe_paths(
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


def build_qe_env(
    *,
    gpu_index: int,
    nvhpc_env: dict[str, str] | None = None,
    extra_env: dict[str, str] | None = None,
    tmpdir: Path | None = None,
) -> dict[str, str]:
    """Build a clean single-GPU runtime environment for QE `pw.x` / `ph.x`."""
    env = os.environ.copy()
    if nvhpc_env:
        env.update(nvhpc_env)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["OMP_NUM_THREADS"] = "1"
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
    if extra_env:
        env.update(extra_env)
    return env
