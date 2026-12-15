#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/5] Environment & GPU probe ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader
nproc
free -h

# Find NVHPC & CUDA paths
NV=$(ls -d /opt/nvidia/hpc_sdk/Linux_x86_64/2* | sort -V | tail -1)
CUDADIR=$(ls -d "$NV"/cuda/12.* 2>/dev/null | sort -V | tail -1)
RT=$(basename "$CUDADIR")
OMPI_BIN=$(dirname "$(find "$NV/comm_libs" -name mpirun -type f -o -name mpirun -type l 2>/dev/null | head -1)")
export PATH="$NV/compilers/bin:$OMPI_BIN:$CUDADIR/bin:$PATH"
export LD_LIBRARY_PATH="$NV/compilers/lib:$NV/math_libs/lib64:$CUDADIR/lib64:${LD_LIBRARY_PATH:-}"

echo "NVHPC=$NV"
echo "CUDADIR=$CUDADIR (RT=$RT)"
echo "OMPI_BIN=$OMPI_BIN"
which nvfortran nvc++ nvcc mpirun nsys || true
nvfortran --version | head -n 3
nvcc --version | tail -n 2

echo "=== [2/5] Install helper tools (git, m4, python3, numpy, scipy) ==="
if ! command -v m4 >/dev/null 2>&1 || ! python3 -c "import numpy, scipy" 2>/dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    m4 git curl ca-certificates python3 python3-numpy python3-scipy python3-pip bc \
    >/dev/null
fi

echo "=== [3/5] Clone pinned upstream Quantum ESPRESSO 7.6 ==="
mkdir -p /opt /workspace/results /workspace/work /workspace/pseudos
if [ ! -d /opt/qe-upstream/.git ]; then
  git clone --depth 1 --branch qe-7.6 https://gitlab.com/QEF/q-e.git /opt/qe-upstream
fi
cd /opt/qe-upstream
echo "Upstream QE commit: $(git rev-parse HEAD)"

echo "=== [4/5] Build unmodified upstream QE 7.6 GPU oracle (sm_90 H100) ==="
if [ ! -x /opt/qe-upstream/bin/pw.x ]; then
  ./configure \
    --with-cuda="$CUDADIR" \
    --with-cuda-runtime="$RT" \
    --with-cuda-cc=90 \
    --enable-openmp \
    2>&1 | tee /workspace/results/upstream_configure.log | tail -n 20
  make -j"$(nproc)" pw pp ph 2>&1 | tee /workspace/results/upstream_build.log | tail -n 20
fi
ls -lh /opt/qe-upstream/bin/pw.x /opt/qe-upstream/bin/pp.x /opt/qe-upstream/bin/ph.x

echo "=== [5/5] Create /opt/qe-work development fork ==="
if [ ! -d /opt/qe-work/.git ]; then
  cp -a /opt/qe-upstream /opt/qe-work
  cd /opt/qe-work
  git config user.email "qe-gpu-accel@project14.local"
  git config user.name "QE GPU Accel"
  git tag -f upstream-oracle HEAD
fi

# Verify upstream pw.x runs on GPU
echo "=== Verifying upstream pw.x GPU banner ==="
export OMP_NUM_THREADS=4
mpirun --allow-run-as-root -np 1 /opt/qe-upstream/bin/pw.x < /dev/null 2>&1 | head -n 35 || true
echo "=== BOOTSTRAP COMPLETE ==="
