#!/usr/bin/env bash
set -euo pipefail
cd /home/cy/dyna_search_hybrid_dp
PY=/home/cy/anaconda3/bin/python
OUT=/home/cy/dyna_search_hybrid_dp/runs/hybrid_dp_warmstart/external_baselines_7suite
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[Ext7] START $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"
$PY scripts/run_external_baselines_7suite.py --cmd run --gpu 6 --reps 3 --suites Fresh_100x100_8s,Real-A_2s,Real-C_2s --out_dir "$OUT" > "$OUT/w0_gpu6.log" 2>&1 &
p0=$!
$PY scripts/run_external_baselines_7suite.py --cmd run --gpu 7 --reps 3 --suites ZeroShot_100x100_8s,Smooth64_5s,Vortex25_2s,DEM25_2s --out_dir "$OUT" > "$OUT/w1_gpu7.log" 2>&1 &
p1=$!
wait $p0 $p1
$PY scripts/run_external_baselines_7suite.py --cmd summarize --out_dir "$OUT" > "$OUT/summarize.log" 2>&1
echo "[Ext7] ALL_DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"
