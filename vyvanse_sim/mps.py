"""Automatic NVIDIA CUDA MPS (Multi-Process Service) lifecycle manager.

CUDA MPS enables multiple concurrent pw.x / ph.x processes on the same GPU to
share one hardware context and execute kernels simultaneously across SMs with
zero context-switching overhead.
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
    ) -> None:
        self._gpu_ids = list(gpu_ids)
        self._enabled = enabled
        self._custom_pipe_dir = pipe_dir
        self._custom_log_dir = log_dir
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

        # Reuse an already-running MPS daemon if present in env or default pipe dir
        existing_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
        existing_path = Path(existing_pipe)
        if self._custom_pipe_dir is None and self._is_mps_alive(existing_path):
            self._pipe_dir = existing_path
            existing_log = os.environ.get("CUDA_MPS_LOG_DIRECTORY")
            self._log_dir = Path(existing_log) if existing_log else None
            self._owned_daemon = False
            self._active = True
            return True

        # Start an isolated MPS control daemon scoped to this batcher instance
        if self._custom_pipe_dir is not None:
            self._pipe_dir = self._custom_pipe_dir
            self._log_dir = self._custom_log_dir or (self._custom_pipe_dir.parent / "mps-log")
        else:
            self._temp_root = Path(tempfile.mkdtemp(prefix=f"vyvanse-mps-{os.getpid()}-"))
            self._pipe_dir = self._temp_root / "pipe"
            self._log_dir = self._temp_root / "log"

        self._pipe_dir.mkdir(parents=True, exist_ok=True)
        self._log_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in self._gpu_ids)
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(self._pipe_dir)
        env["CUDA_MPS_LOG_DIRECTORY"] = str(self._log_dir)

        proc = subprocess.run(
            ["nvidia-cuda-mps-control", "-d"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if proc.returncode != 0:
            self._active = False
            return False

        # Wait briefly for control pipe to appear and respond
        for _ in range(30):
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
