"""Verify per-instance exact MILP optima & dual upper bounds for Table 1A & Table 1B.

Reuses the exact generator parameters from Stage 3 / archived `final_journal`.
Saves per-instance `cos`, `dual_bound_cos`, `optimal`, `gap`, `runtime_s`, `status_msg`
so BOTH `proven_opt_gap_pct` (proven-optimal subset only) and `dual_bound_gap_pct`
(all 15 instances against certified MIP upper bounds) are computed with identical
definitions across archived AND new LNS methods.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.solvers.exact_milp import solve_exact_milp


def _solve_one(task):
    tname, idx, seed, time_limit, mip_rel_gap = task
    if tname == "Table1A_MILP_5x5_K1_T5_Q2":
        inst = generate_ma_ospv_instance(
            grid_h=5, grid_w=5, horizon=5, num_agents=1, obstacle_ratio=0.04,
            num_modes=2, drift_mode="uniform", drift_strength=1.5,
            alpha=1.5, nu=1.6, effort_budget=2, sensor_gain=0.18, seed=seed,
        )
    else:
        inst = generate_ma_ospv_instance(
            grid_h=5, grid_w=5, horizon=4, num_agents=2, heterogeneous=True, obstacle_ratio=0.04,
            num_modes=2, drift_mode="vortex", drift_strength=1.5,
            alpha=1.0, nu=1.4, effort_budget=1, sensor_gain=0.20, seed=seed,
        )
    res = solve_exact_milp(inst, time_limit=time_limit, mip_rel_gap=mip_rel_gap)
    return {
        "tname": tname,
        "idx": idx,
        "seed": seed,
        "cos": float(res.cos),
        "dual_bound_cos": float(res.dual_bound_cos),
        "gap_pct": float(100.0 * res.gap),
        "optimal": bool(res.optimal),
        "runtime_s": float(res.runtime_s),
        "status_msg": str(res.status_msg),
    }


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--time_limit", type=float, default=180.0)
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--out", default="runs/paper_final/stage3/milp_verified_bounds.json")
    args = p.parse_args()

    tasks = []
    for i in range(15):
        tasks.append(("Table1A_MILP_5x5_K1_T5_Q2", i, 7000 + i, float(args.time_limit), 1e-6))
    for i in range(15):
        tasks.append(("Table1B_MILP_5x5_K2_T4_Q1", i, 7100 + i, float(args.time_limit), 1e-6))

    out = {"time_limit_s": float(args.time_limit), "mip_rel_gap": 1e-6, "tables": {}}
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        rows = list(ex.map(_solve_one, tasks))

    for tname in ("Table1A_MILP_5x5_K1_T5_Q2", "Table1B_MILP_5x5_K2_T4_Q1"):
        sub = sorted([r for r in rows if r["tname"] == tname], key=lambda x: x["idx"])
        n_opt = sum(1 for r in sub if r["optimal"])
        mean_cos = sum(r["cos"] for r in sub) / len(sub)
        mean_ub = sum(r["dual_bound_cos"] for r in sub) / len(sub)
        mean_t = sum(r["runtime_s"] for r in sub) / len(sub)
        out["tables"][tname] = {
            "n_instances": len(sub),
            "n_proven_optimal": n_opt,
            "mean_cos": mean_cos,
            "mean_dual_bound": mean_ub,
            "mean_runtime_s": mean_t,
            "instances": sub,
        }
        print(
            f"[MILP-Verify] {tname}: proven {n_opt}/15 | mean_cos={mean_cos:.6f} | "
            f"mean_ub={mean_ub:.6f} | mean_t={mean_t:.2f}s",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[MILP-Verify] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
