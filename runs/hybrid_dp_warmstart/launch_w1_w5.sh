#!/usr/bin/env bash
set -euo pipefail
cd /home/cy/dyna_search_hybrid_dp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
PY=/home/cy/anaconda3/bin/python
CFG=runs/hybrid_dp_warmstart/frozen_config.json
OUT=runs/hybrid_dp_warmstart/final_eval
LOG=runs/hybrid_dp_warmstart/logs

# Note: w0 (PID 144768) is already running Real-A_4s,Vortex25_2s on GPU 4!
$PY scripts/run_hybrid_dp_final.py --frozen_cfg "$CFG" --out_dir "$OUT" --suites Real-B_4s,DEM25_2s --reps 3 --gpu 5 > "$LOG/w1.log" 2>&1 & P1=$!
$PY scripts/run_hybrid_dp_final.py --frozen_cfg "$CFG" --out_dir "$OUT" --suites Real-C_4s,Vortex25_Fresh_2s --reps 3 --gpu 6 > "$LOG/w2.log" 2>&1 & P2=$!
$PY scripts/run_hybrid_dp_final.py --frozen_cfg "$CFG" --out_dir "$OUT" --suites Real-A_2s,Real-B_2s,Real-C_2s,DEM25_Fresh_2s --reps 3 --gpu 7 > "$LOG/w3.log" 2>&1 & P3=$!
$PY scripts/run_hybrid_dp_final.py --frozen_cfg "$CFG" --out_dir "$OUT" --suites Fresh_100x100_8s --reps 3 --gpu 4 > "$LOG/w4.log" 2>&1 & P4=$!
$PY scripts/run_hybrid_dp_final.py --frozen_cfg "$CFG" --out_dir "$OUT" --suites ZeroShot_100x100_8s,Smooth64_5s --reps 3 --gpu 5 > "$LOG/w5.log" 2>&1 & P5=$!

echo "Launched w1=$P1 w2=$P2 w3=$P3 w4=$P4 w5=$P5"
wait $P1 $P2 $P3 $P4 $P5
# Also wait for w0 if still alive
while kill -0 144768 2>/dev/null; do sleep 10; done
echo "ALL_6_WORKERS_DONE"
$PY scripts/run_hybrid_dp_final.py --out_dir "$OUT" --summarize_only > runs/hybrid_dp_warmstart/final_report_stdout.txt 2>&1
cat "$OUT/final_report.md"
