#!/usr/bin/env bash
set -euo pipefail
cd /home/cy/dyna_search_hybrid_dp
PY=/home/cy/anaconda3/bin/python
OUT=/home/cy/dyna_search_hybrid_dp/runs/hybrid_dp_warmstart/audit/orig086_paired
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[Orig086] START $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"
$PY scripts/run_true_086d3e0_paired.py --cmd run --suites ZeroShot_100x100_8s --reps 3 --out_dir "$OUT" > "$OUT/c0_zeroshot.log" 2>&1 &
p0=$!
$PY scripts/run_true_086d3e0_paired.py --cmd run --suites Fresh_100x100_8s --reps 3 --out_dir "$OUT" > "$OUT/c1_fresh100.log" 2>&1 &
p1=$!
$PY scripts/run_true_086d3e0_paired.py --cmd run --suites Smooth64_5s,Vortex25_2s,DEM25_2s,Real-A_2s,Real-C_2s --reps 3 --out_dir "$OUT" > "$OUT/c2_sm_med.log" 2>&1 &
p2=$!
wait $p0 $p1 $p2
$PY scripts/run_true_086d3e0_paired.py --cmd summarize --out_dir "$OUT" > "$OUT/summarize.log" 2>&1
echo "[Orig086] ALL_DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"
