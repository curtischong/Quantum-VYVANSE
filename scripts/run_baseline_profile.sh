#!/usr/bin/env bash
set -euo pipefail
source /workspace/scripts/qe_env.sh

echo "=== [1] Verify PSML->UPF2 converter inside upstream QE 7.6 pw.x ==="
python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "/workspace/benchmarks")
import qe_verifier as qv

spec = qv.get_case_spec("hcp_co_12")
spec["k_mesh"] = (6, 6, 4)
wdir = Path("/workspace/work/psml_upf_check")
inp_orig = qv.format_qe_input(
    prefix="co_orig", outdir=str(wdir / "tmp_orig"), pseudo_dir="/workspace/pseudos",
    cell_bohr=spec["cell"], atoms=spec["atoms"], ecutwfc=100.0, k_mesh=(6, 6, 4), nbnd=48,
)
inp_conv = inp_orig.replace("Co.upf", "Co_from_psml.upf").replace("co_orig", "co_conv").replace("tmp_orig", "tmp_conv")
r1 = qv.run_single_pw("/opt/qe-upstream/bin/pw.x", inp_orig, wdir, "co_orig")
r2 = qv.run_single_pw("/opt/qe-upstream/bin/pw.x", inp_conv, wdir, "co_conv")
dE = (r2["free_energy_Ry"] - r1["free_energy_Ry"])
print(f"Co.upf:           E={r1['free_energy_Ry']:.10f} Ry M={r1.get('total_mag_muB')} wall={r1['wall_s']}s")
print(f"Co_from_psml.upf: E={r2['free_energy_Ry']:.10f} Ry M={r2.get('total_mag_muB')} wall={r2['wall_s']}s")
print(f"Diff: dE={dE:+.3e} Ry ({dE*qv.RY_EV*1e3:+.4f} meV)")
PY

echo "=== [2] Core Upstream QE 7.6 GPU Oracle (-np 1) ==="
python3 /workspace/benchmarks/qe_verifier.py \
  --pw /opt/qe-upstream/bin/pw.x \
  --cases hcp_co_12,yco5_6,yfe11ti_2,yfe11ti_4 \
  --np 1 --nk 1 --omp 4 \
  --tag upstream_np1 \
  --out /workspace/results/upstream_oracle_core.json

echo "=== [3] Multi-rank k-pool check on 1xH100 (yco5_6, yfe11ti_4) ==="
python3 /workspace/benchmarks/qe_verifier.py \
  --pw /opt/qe-upstream/bin/pw.x \
  --cases yco5_6,yfe11ti_4 \
  --np 2 --nk 2 --omp 4 \
  --tag upstream_np2_nk2 \
  --oracle /workspace/results/upstream_oracle_core.json \
  --out /workspace/results/upstream_oracle_np2nk2.json

echo "=== [4] Large-cell Upstream QE 7.6 GPU Oracle (yco5_10, fe32_soc, fe64_soc, nd2fe14b_60) ==="
python3 /workspace/benchmarks/qe_verifier.py \
  --pw /opt/qe-upstream/bin/pw.x \
  --cases yco5_10,fe32_soc,fe64_soc,nd2fe14b_60 \
  --np 1 --nk 1 --omp 4 \
  --tag upstream_large_np1 \
  --out /workspace/results/upstream_oracle_large.json

echo "=== [5] Nsight Systems GPU Profile (yco5_6 and fe32_soc) ==="
for cname in yco5_6 fe32_soc; do
  INP="/workspace/work/bench/upstream_np1/${cname}/${cname}_z.in"
  [ -f "$INP" ] || INP="/workspace/work/bench/upstream_large_np1/${cname}/${cname}_z.in"
  OUTREP="/workspace/results/nsys_baseline_${cname}"
  nsys profile -o "$OUTREP" --force-overwrite=true --trace=cuda,nvtx,osrt \
    mpirun --allow-run-as-root --oversubscribe -np 1 /opt/qe-upstream/bin/pw.x -in "$INP" \
    > "${OUTREP}.pw.out" 2>&1 || true
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum "${OUTREP}.nsys-rep" \
    > "${OUTREP}.stats.txt" 2>&1 || true
  echo "--- Top kernels for ${cname} ---"
  head -n 45 "${OUTREP}.stats.txt" || true
done
echo "=== BASELINE PROFILE COMPLETE ==="
