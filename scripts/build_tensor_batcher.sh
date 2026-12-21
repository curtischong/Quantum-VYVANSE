#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/scripts/qe_env.sh"

GPU_ARCH="${VYVANSE_GPU_ARCH:-sm_90}"
SRC="$REPO_ROOT/vyvanse_sim/csrc/vyvanse_batched_scf.cu"
OUT="$REPO_ROOT/vyvanse_sim/libvyvanse_batched.so"

echo "[build_tensor_batcher] Compiling $SRC -> $OUT (arch=$GPU_ARCH)"
nvcc -O3 -std=c++17 -arch="$GPU_ARCH" -shared -Xcompiler -fPIC \
    -Xlinker -rpath,"$CUDADIR/lib64" \
    -Xlinker -rpath,"$NVHPC/math_libs/lib64" \
    "$SRC" -o "$OUT" \
    -L"$CUDADIR/lib64" -L"$NVHPC/math_libs/lib64" \
    -lcufft -lcublas -lcusolver

echo "[build_tensor_batcher] Done: $OUT"
