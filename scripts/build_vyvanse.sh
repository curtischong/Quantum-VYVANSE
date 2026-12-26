#!/usr/bin/env bash
# ==============================================================================
# Quantum-VYVANSE GPU Build Script
#
# Builds GPU-accelerated Quantum ESPRESSO (pw.x, ph.x, pp.x) using NVIDIA HPC
# SDK (nvfortran, nvc++, nvcc, cuBLAS, cuSOLVER, cuFFT).
#
# Modes:
#   default (--unified): Clones Discovered Materials' dm_qe@459623780 (GPLv2+)
#                        and applies patches/dm_qe_plus_wave6_unified.patch.
#                        Includes GPU pw.x, GPU noncollinear+SOC & collinear
#                        EXX hybrids, GPU ph.x DFPT, MC-PBE, K1 DFPT, and
#                        spherical open-core 4f.
#   --qe76:              Clones upstream Quantum ESPRESSO 7.6 (GPLv2+) and
#                        applies patches/qe76_gpu_accel_and_features.patch.
#                        Includes GPU pw.x SCF acceleration + MC-PBE, K1 DFPT,
#                        and spherical open-core 4f.
#
# Usage:
#   ./scripts/build_vyvanse.sh [--unified | --qe76] [--prefix /opt/qe-vyvanse] \
#                              [--cuda-cc 90] [--jobs 16]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODE="unified"
PREFIX="/opt/qe-vyvanse"
CUDA_CC="90"
JOBS="$(nproc 2>/dev/null || echo 8)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --unified) MODE="unified"; shift ;;
    --qe76)    MODE="qe76"; shift ;;
    --prefix)  PREFIX="$2"; shift 2 ;;
    --cuda-cc) CUDA_CC="$2"; shift 2 ;;
    --jobs|-j) JOBS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

echo "=== [1/5] Detecting NVIDIA HPC SDK & CUDA ==="
if [[ -z "${NVHPC:-}" ]]; then
  NVHPC="$(ls -d /opt/nvidia/hpc_sdk/Linux_x86_64/2* 2>/dev/null | sort -V | tail -1 || true)"
fi
if [[ -z "$NVHPC" || ! -d "$NVHPC" ]]; then
  echo "ERROR: NVIDIA HPC SDK not found under /opt/nvidia/hpc_sdk. Set NVHPC=/path/to/nvhpc." >&2
  exit 1
fi
CUDADIR="${CUDADIR:-$(ls -d "$NVHPC"/cuda/12.* 2>/dev/null | sort -V | tail -1 || ls -d "$NVHPC"/cuda/1* 2>/dev/null | sort -V | tail -1)}"
CUDA_RT="$(basename "$CUDADIR")"
if [[ -d "$NVHPC/comm_libs/mpi/bin" ]]; then
  OMPI_BIN="$NVHPC/comm_libs/mpi/bin"
else
  OMPI_BIN="$(dirname "$(find "$NVHPC/comm_libs" -name mpirun -not -path '*/.bin/*' \( -type f -o -type l \) 2>/dev/null | head -1)")"
fi

export PATH="$NVHPC/compilers/bin:$OMPI_BIN:$CUDADIR/bin:$PATH"
export LD_LIBRARY_PATH="$NVHPC/compilers/lib:$NVHPC/math_libs/lib64:$CUDADIR/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "  Mode:    $MODE"
echo "  Prefix:  $PREFIX"
echo "  NVHPC:   $NVHPC"
echo "  CUDA:    $CUDADIR (runtime $CUDA_RT, sm_${CUDA_CC})"
echo "  Jobs:    $JOBS"

echo "=== [2/5] Fetching base Quantum ESPRESSO source ==="
mkdir -p "$(dirname "$PREFIX")"
if [[ ! -d "$PREFIX/.git" ]]; then
  if [[ "$MODE" == "unified" ]]; then
    git clone https://github.com/discovered-materials/dm_qe.git "$PREFIX"
    cd "$PREFIX"
    git checkout 459623780
    PATCH_FILE="$REPO_ROOT/patches/dm_qe_plus_wave6_unified.patch"
  else
    git clone --depth 1 --branch qe-7.6 https://gitlab.com/QEF/q-e.git "$PREFIX"
    cd "$PREFIX"
    PATCH_FILE="$REPO_ROOT/patches/qe76_gpu_accel_and_features.patch"
  fi
else
  cd "$PREFIX"
  if [[ "$MODE" == "unified" ]]; then
    PATCH_FILE="$REPO_ROOT/patches/dm_qe_plus_wave6_unified.patch"
  else
    PATCH_FILE="$REPO_ROOT/patches/qe76_gpu_accel_and_features.patch"
  fi
fi

echo "=== [3/5] Applying Quantum-VYVANSE patch ==="
if ! grep -q "qe_gpu_accel_mod.o" "$PREFIX/UtilXlib/Makefile"; then
  git apply --check "$PATCH_FILE"
  git apply "$PATCH_FILE"
  echo "  Applied $(basename "$PATCH_FILE") cleanly."
else
  echo "  Patch already present in $PREFIX — skipping git apply."
fi
if [[ "$MODE" == "unified" ]]; then
  # The unified patch only carries diffs of tracked files; the new sources live beside it.
  cp "$REPO_ROOT"/patches/{qe_gpu_accel.cu,qe_mc_pbe.cu,qe_gpu_accel_mod.f90} "$PREFIX/UtilXlib/"
  cp "$REPO_ROOT"/patches/{qe_gpu_wrappers.f90,qe_batch_export.f90,qe_k1_dfpt.f90,qe_opencore_4f.f90} "$PREFIX/PW/src/"
  # dm_qe's interp_beta takes the cell volume (QE 7.6's does not)
  sed -i -e 's/CALL interp_beta( nt, npw_, qg, vq )/CALL interp_beta( nt, npw_, qg, omega, vq )/' \
         -e 's/^\(\s*\)USE beta_mod,   ONLY : interp_beta$/&\n\1USE cell_base,  ONLY : omega/' \
         "$PREFIX/PW/src/qe_gpu_wrappers.f90"
fi

# Adjust CUDA compute capability in UtilXlib/Makefile if requested != sm_90
if [[ "$CUDA_CC" != "90" ]]; then
  sed -i "s/-arch=sm_90/-arch=sm_${CUDA_CC}/g" "$PREFIX/UtilXlib/Makefile"
fi

echo "=== [4/5] Configuring with NVHPC CUDA Fortran / OpenACC ==="
FC=nvfortran F90=nvfortran CC=nvc CXX=nvc++ MPIF90=mpif90 \
./configure \
  --with-cuda="$CUDADIR" \
  --with-cuda-runtime="$CUDA_RT" \
  --with-cuda-cc="$CUDA_CC" \
  --enable-openmp

# Ensure C++ stdlib, NVHPC BLAS/LAPACK, and UtilXlib modules are configured cleanly
python3 - "$PREFIX" "$NVHPC" <<'PYEOF'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
nvhpc = sys.argv[2]
mi = root / "make.inc"
txt = mi.read_text()

if "-lstdc++" not in txt:
    if re.search(r"^LD_LIBS\s*=", txt, flags=re.M):
        txt = re.sub(r"^(LD_LIBS\s*=.*)$", r"\1 -lstdc++", txt, count=1, flags=re.M)
    else:
        txt = re.sub(r"^(LIBS\s*=.*)$", r"\1 -lstdc++", txt, count=1, flags=re.M)
if "-I$(TOPDIR)/UtilXlib" not in txt:
    txt = re.sub(r"^(IFLAGS\s*=.*)$", r"\1 -I$(TOPDIR)/UtilXlib", txt, count=1, flags=re.M)
nv_lib = f"{nvhpc}/compilers/lib"
txt = re.sub(r"^BLAS_LIBS\s*=.*$", f"BLAS_LIBS      = -L{nv_lib} -lblas", txt, count=1, flags=re.M)
txt = re.sub(r"^LAPACK_LIBS\s*=.*$", f"LAPACK_LIBS    = -L{nv_lib} -llapack -lblas", txt, count=1, flags=re.M)
mi.write_text(txt)

# Strip any unexpanded @...@ placeholders in make.depend files (seen in some QE trees)
for dep in root.rglob("make.depend"):
    dtxt = dep.read_text()
    if "@" in dtxt:
        cleaned = re.sub(r"@[^@\s]+@", "", dtxt)
        if cleaned != dtxt:
            dep.write_text(cleaned)
PYEOF

echo "=== [5/5] Compiling UtilXlib, QE libraries, pw.x, pp.x, and ph.x ==="
make -C UtilXlib -j"$JOBS"
make -j"$JOBS" mods
make -C PW/src qe_gpu_wrappers.o qe_opencore_4f.o qe_k1_dfpt.o
make -j"$JOBS" pw
make -j"$JOBS" ph
make -j"$JOBS" pp

echo "=== Build complete! ==="
ls -lh "$PREFIX/bin/pw.x" "$PREFIX/bin/pp.x" "$PREFIX/bin/ph.x"
echo ""
echo "Recommended runtime environment:"
echo "  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NO_STOP_MESSAGE=1"
echo "  mpirun -np 1 $PREFIX/bin/pw.x -in scf.in"
