"""Automatic NVIDIA CUDA MPS (Multi-Process Service) lifecycle managers.

Provides:
  - CUDAMPSManager: Scoped single-daemon MPS context manager.
  - PerGPUMPSPool: One isolated MPS control daemon per physical GPU so multi-GPU
    batches never contend on a shared MPS control socket.
"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


class CUDAMPSManager:
    """Context manager that attaches to or starts a scoped CUDA MPS control daemon."""

    def __init__(
        self,
        gpu_ids: list[int],
        *,
        enabled: bool = True,
        pipe_dir: Path | None = None,
        log_dir: Path | None = None,
        reuse_existing: bool = True,
        cpu_cores: tuple[int, ...] = (),
    ) -> None:
        self._gpu_ids = list(gpu_ids)
        self._enabled = enabled
        self._custom_pipe_dir = pipe_dir
        self._custom_log_dir = log_dir
        self._reuse_existing = reuse_existing
        self._cpu_cores = cpu_cores
        self._pipe_dir: Path | None = None
        self._log_dir: Path | None = None
        self._owned_daemon: bool = False
        self._temp_root: Path | None = None
        self._active: bool = False

    @property
    def active(self) -> bool:
        return self._active

    def env_overrides(self) -> dict[str, str]:
        if not self._active or self._pipe_dir is None:
            return {}
        env = {"CUDA_MPS_PIPE_DIRECTORY": str(self._pipe_dir)}
        if self._log_dir is not None:
            env["CUDA_MPS_LOG_DIRECTORY"] = str(self._log_dir)
        return env

    def _is_mps_alive(self, pipe_dir: Path) -> bool:
        if not (pipe_dir / "control").exists():
            return False
        env = os.environ.copy()
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe_dir)
        try:
            proc = subprocess.run(
                ["nvidia-cuda-mps-control"],
                input="get_server_list\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=3.0,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def start(self) -> bool:
        if not self._enabled:
            self._active = False
            return False

        if shutil.which("nvidia-cuda-mps-control") is None:
            self._active = False
            return False

        if self._reuse_existing and self._custom_pipe_dir is None:
            existing_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
            existing_path = Path(existing_pipe)
            if self._is_mps_alive(existing_path):
                self._pipe_dir = existing_path
                existing_log = os.environ.get("CUDA_MPS_LOG_DIRECTORY")
                self._log_dir = Path(existing_log) if existing_log else None
                self._owned_daemon = False
                self._active = True
                return True

        if self._custom_pipe_dir is not None:
            self._pipe_dir = self._custom_pipe_dir
            self._log_dir = self._custom_log_dir or (self._custom_pipe_dir.parent / "mps-log")
        else:
            tag = "-".join(str(g) for g in self._gpu_ids)
            self._temp_root = Path(tempfile.mkdtemp(prefix=f"vyvanse-mps-{os.getpid()}-g{tag}-"))
            self._pipe_dir = self._temp_root / "pipe"
            self._log_dir = self._temp_root / "log"

        self._pipe_dir.mkdir(parents=True, exist_ok=True)
        self._log_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in self._gpu_ids)
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(self._pipe_dir)
        env["CUDA_MPS_LOG_DIRECTORY"] = str(self._log_dir)

        preexec = None
        if self._cpu_cores:
            cores_set = set(self._cpu_cores)
            preexec = lambda: os.sched_setaffinity(0, cores_set)  # noqa: E731

        proc = subprocess.run(
            ["nvidia-cuda-mps-control", "-d"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10.0,
            preexec_fn=preexec,
        )
        if proc.returncode != 0:
            self._active = False
            return False

        for _ in range(40):
            if self._is_mps_alive(self._pipe_dir):
                self._owned_daemon = True
                self._active = True
                atexit.register(self.stop)
                return True
            time.sleep(0.05)

        self._active = False
        return False

    def stop(self) -> None:
        if not self._owned_daemon or self._pipe_dir is None:
            self._active = False
            return
        self._owned_daemon = False
        self._active = False
        env = os.environ.copy()
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(self._pipe_dir)
        if self._log_dir is not None:
            env["CUDA_MPS_LOG_DIRECTORY"] = str(self._log_dir)
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input="quit\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=5.0,
            )
        except Exception:
            pass
        if self._temp_root is not None and self._temp_root.exists():
            shutil.rmtree(self._temp_root, ignore_errors=True)
            self._temp_root = None

    def __enter__(self) -> CUDAMPSManager:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()


class PerGPUMPSPool:
    """Manages one isolated CUDA MPS control daemon per physical GPU.

    Eliminates cross-GPU MPS control-socket serialization on multi-GPU nodes.
    Inside each per-GPU MPS daemon's namespace, the physical GPU is exposed as
    logical CUDA device 0.
    """

    def __init__(
        self,
        gpu_ids: list[int],
        *,
        enabled: bool = True,
        pipe_root: Path | None = None,
        log_root: Path | None = None,
        numa_cores: dict[int, list[int]] | None = None,
    ) -> None:
        self._gpu_ids = list(gpu_ids)
        self._enabled = enabled
        self._pipe_root = pipe_root
        self._log_root = log_root
        self._numa_cores = numa_cores or {}
        self._managers: dict[int, CUDAMPSManager] = {}
        self._active: bool = False

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> bool:
        if not self._enabled:
            self._active = False
            return False

        any_active = False
        for gid in self._gpu_ids:
            pdir = (self._pipe_root / f"gpu{gid}") if self._pipe_root is not None else None
            ldir = (self._log_root / f"gpu{gid}") if self._log_root is not None else None
            cores = tuple(self._numa_cores.get(gid, ()))
            mgr = CUDAMPSManager(
                [gid],
                enabled=True,
                pipe_dir=pdir,
                log_dir=ldir,
                reuse_existing=False,
                cpu_cores=cores,
            )
            if mgr.start():
                any_active = True
            self._managers[gid] = mgr
        self._active = any_active
        return any_active

    def env_for_gpu(self, gpu_id: int) -> dict[str, str]:
        """Return CUDA + MPS env overrides targeting physical `gpu_id`."""
        mgr = self._managers.get(gpu_id)
        if mgr is not None and mgr.active:
            env = mgr.env_overrides()
            # Single-GPU MPS daemon exposes physical `gpu_id` as logical device 0
            env["CUDA_VISIBLE_DEVICES"] = "0"
            return env
        return {"CUDA_VISIBLE_DEVICES": str(gpu_id)}

    def stop(self) -> None:
        for mgr in self._managers.values():
            mgr.stop()
        self._managers.clear()
        self._active = False

    def __enter__(self) -> PerGPUMPSPool:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
