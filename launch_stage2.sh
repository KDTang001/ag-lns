#!/usr/bin/env bash
set -euo pipefail
cd /home/cy/dyna_search_hybrid_dp
PY=/home/cy/anaconda3/bin/python
OUT=/home/cy/dyna_search_hybrid_dp/runs/hybrid_dp_warmstart/stage2
LOGDIR="$OUT/logs"
mkdir -p "$OUT" "$LOGDIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[Stage2] START $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"

# ------------------------------------------------------------------
# Phase 2a: Module A (5 dev suites, 1 worker each) + Module D after Vortex25_Dev
# ------------------------------------------------------------------
echo "[Phase 2a] Launching Module A (5 workers) + Module D..."
(
  $PY scripts/run_hybrid_dp_stage2.py --module A --suites Vortex25_Dev --reps 3 --out_dir "$OUT"
  $PY scripts/run_hybrid_dp_stage2.py --module D --reps 3 --out_dir "$OUT"
) > "$LOGDIR/p2a_vortex_and_D.log" 2>&1 &
p_a0=$!

$PY scripts/run_hybrid_dp_stage2.py --module A --suites DEM25_Dev    --reps 3 --out_dir "$OUT" > "$LOGDIR/p2a_dem25.log" 2>&1 &
p_a1=$!
$PY scripts/run_hybrid_dp_stage2.py --module A --suites Smooth48_Dev --reps 3 --out_dir "$OUT" > "$LOGDIR/p2a_smooth48.log" 2>&1 &
p_a2=$!
$PY scripts/run_hybrid_dp_stage2.py --module A --suites Large80_Dev  --reps 3 --out_dir "$OUT" > "$LOGDIR/p2a_large80.log" 2>&1 &
p_a3=$!
$PY scripts/run_hybrid_dp_stage2.py --module A --suites Large96_Dev  --reps 3 --out_dir "$OUT" > "$LOGDIR/p2a_large96.log" 2>&1 &
p_a4=$!

wait $p_a0 $p_a1 $p_a2 $p_a3 $p_a4
echo "[Phase 2a] DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"

# ------------------------------------------------------------------
# Phase 2b: Module B (5 core ablations) + Module C (6 Real-DEM counterfactuals)
# ------------------------------------------------------------------
echo "[Phase 2b] Launching Module B (5 workers) + Module C (1 worker)..."
$PY scripts/run_hybrid_dp_stage2.py --module B --suites Vortex25_2s --reps 3 --out_dir "$OUT" > "$LOGDIR/p2b_vortex25.log" 2>&1 &
p_b0=$!
$PY scripts/run_hybrid_dp_stage2.py --module B --suites DEM25_2s    --reps 3 --out_dir "$OUT" > "$LOGDIR/p2b_dem25.log" 2>&1 &
p_b1=$!
$PY scripts/run_hybrid_dp_stage2.py --module B --suites Smooth64_5s --reps 3 --out_dir "$OUT" > "$LOGDIR/p2b_smooth64.log" 2>&1 &
p_b2=$!
$PY scripts/run_hybrid_dp_stage2.py --module B --suites Real-A_2s   --reps 3 --out_dir "$OUT" > "$LOGDIR/p2b_reala.log" 2>&1 &
p_b3=$!
$PY scripts/run_hybrid_dp_stage2.py --module B --suites Real-C_2s   --reps 3 --out_dir "$OUT" > "$LOGDIR/p2b_realc.log" 2>&1 &
p_b4=$!
$PY scripts/run_hybrid_dp_stage2.py --module C --reps 3 --out_dir "$OUT" > "$LOGDIR/p2b_modC.log" 2>&1 &
p_c=$!

wait $p_b0 $p_b1 $p_b2 $p_b3 $p_b4 $p_c
echo "[Phase 2b] DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"

# ------------------------------------------------------------------
# Phase 2c: Module E (4 frozen neural seeds on GPUs 4,5,6,7 NEVER GPU 1 + 3 balanced CPU E_nn workers)
# ------------------------------------------------------------------
echo "[Phase 2c] Launching Module E_hyb (GPUs 4,5,6,7) + E_nn (3 CPU workers)..."
$PY scripts/run_hybrid_dp_stage2.py --module E_hyb --seed_idx 0 --gpu 4 --out_dir "$OUT" > "$LOGDIR/p2c_hyb_s0.log" 2>&1 &
p_h0=$!
$PY scripts/run_hybrid_dp_stage2.py --module E_hyb --seed_idx 1 --gpu 5 --out_dir "$OUT" > "$LOGDIR/p2c_hyb_s1.log" 2>&1 &
p_h1=$!
$PY scripts/run_hybrid_dp_stage2.py --module E_hyb --seed_idx 2 --gpu 6 --out_dir "$OUT" > "$LOGDIR/p2c_hyb_s2.log" 2>&1 &
p_h2=$!
$PY scripts/run_hybrid_dp_stage2.py --module E_hyb --seed_idx 3 --gpu 7 --out_dir "$OUT" > "$LOGDIR/p2c_hyb_s3.log" 2>&1 &
p_h3=$!

$PY scripts/run_hybrid_dp_stage2.py --module E_nn --suites ZeroShot_100x100_8s,Vortex25_2s,DEM25_2s,Real-A_2s --reps 3 --out_dir "$OUT" > "$LOGDIR/p2c_enn_0.log" 2>&1 &
p_e0=$!
$PY scripts/run_hybrid_dp_stage2.py --module E_nn --suites Fresh_100x100_8s,Vortex25_Fresh_2s,DEM25_Fresh_2s,Real-B_2s --reps 3 --out_dir "$OUT" > "$LOGDIR/p2c_enn_1.log" 2>&1 &
p_e1=$!
$PY scripts/run_hybrid_dp_stage2.py --module E_nn --suites Smooth64_5s,Real-A_4s,Real-B_4s,Real-C_2s,Real-C_4s --reps 3 --out_dir "$OUT" > "$LOGDIR/p2c_enn_2.log" 2>&1 &
p_e2=$!

wait $p_h0 $p_h1 $p_h2 $p_h3 $p_e0 $p_e1 $p_e2
echo "[Phase 2c] DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"

# ------------------------------------------------------------------
# Summarize
# ------------------------------------------------------------------
$PY scripts/run_hybrid_dp_stage2.py --module summarize --out_dir "$OUT" > "$LOGDIR/summarize.log" 2>&1
echo "[Stage2] ALL_DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"
