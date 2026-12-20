#!/usr/bin/env bash
NV=$(ls -d /opt/nvidia/hpc_sdk/Linux_x86_64/2* | sort -V | tail -1)
CUDADIR=$(ls -d "$NV"/cuda/12.* 2>/dev/null | sort -V | tail -1)
if [[ -d "$NV/comm_libs/mpi/bin" ]]; then
  OMPI_BIN="$NV/comm_libs/mpi/bin"
else
  OMPI_BIN=$(dirname "$(find "$NV/comm_libs" -name mpirun -not -path '*/.bin/*' \( -type f -o -type l \) 2>/dev/null | head -1)")
fi
export NVHPC="$NV"
export CUDADIR
export PATH="$NV/compilers/bin:$OMPI_BIN:$CUDADIR/bin:$PATH"
export LD_LIBRARY_PATH="$NV/compilers/lib:$NV/math_libs/lib64:$CUDADIR/lib64:${LD_LIBRARY_PATH:-}"
export UCX_LOG_LEVEL=fatal
export UCX_TLS=self,sm,cuda_copy,cuda_ipc
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NO_STOP_MESSAGE=1
