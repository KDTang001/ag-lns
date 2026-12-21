"""Isolated paired comparison: true 086d3e0 vs F_sw1_f45_p1 (d81c8c0) vs f15_p0_naive (d81c8c0).

Runs TWO persistent single-threaded Python worker subprocesses:
  - Worker A: cwd/PYTHONPATH = /tmp/orig_086d3e0  (verbatim commit 086d3e0)
  - Worker B: cwd/PYTHONPATH = /home/cy/dyna_search_hybrid_dp (verbatim commit d81c8c0)

Coordinator executes one solve at a time (strict zero mutual contention within a suite),
block-randomizing the order of [true_086d3e0, hybrid_f45_p1, cur_f15_p0_naive] inside every
(instance, rep). Runs on both 100x100 suites + 5 representative small/medium suites.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
from scipy.stats import wilcoxon

ORIG_ROOT = "/tmp/orig_086d3e0"
HYB_ROOT = "/home/cy/dyna_search_hybrid_dp"
PY = "/home/cy/anaconda3/bin/python"

SUITES_DEFAULT = (
    "ZeroShot_100x100_8s",
    "Fresh_100x100_8s",
    "Smooth64_5s",
    "Vortex25_2s",
    "DEM25_2s",
    "Real-A_2s",
    "Real-C_2s",
)

WORKER_CODE = r"""
import json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
root = sys.argv[1]
tag = sys.argv[2]
sys.path.insert(0, root)
os.chdir(root)

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility
from scripts.run_lns_benchmarks import _warmup_numba
from scripts.run_journal_stage3_final import build_final_suites

def get_suites(smoke=False):
    suites = build_final_suites(smoke=smoke)
    n_f = 1 if smoke else 15
    fresh_100 = [
        generate_ma_ospv_instance(
            grid_h=100, grid_w=100, horizon=60, num_agents=8, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=3, alpha=1.6, nu=3.5, sensor_gain=0.14, seed=99100 + i,
        )
        for i in range(n_f)
    ]
    suites["Fresh_100x100_8s"] = {"instances": fresh_100, "wall_budget_s": 8.0, "is_real": False}
    return suites

# Warmup
_warmup_numba()
w = generate_ma_ospv_instance(
    grid_h=16, grid_w=16, horizon=16, num_agents=2, heterogeneous=True,
    num_modes=2, drift_mode="vortex", drift_strength=2.0, effort_budget=2,
    sensor_gain=0.16, seed=999,
)
if tag == "orig":
    solve_dyna_lns(w, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
                   op3_mode="disable", max_macro_steps=4, dp_warmstart_frac=0.15, seed=0)
else:
    solve_dyna_lns(w, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
                   op3_mode="disable", max_macro_steps=4, dp_warmstart_sweeps=1, dp_warmstart_frac=0.45,
                   dp_warmstart_polish=True, use_measured_dp_dt=True, seed=0)

cache_suites = {}
print(json.dumps({"ready": True, "tag": tag, "root": root}), flush=True)

for line in sys.stdin:
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    sname = req["suite"]
    smoke = bool(req.get("smoke", False))
    key = (sname, smoke)
    if key not in cache_suites:
        cache_suites[key] = get_suites(smoke=smoke)[sname]
    cfg = cache_suites[key]
    idx = int(req["inst_idx"])
    inst = cfg["instances"][idx]
    b_s = float(cfg["wall_budget_s"])
    sd = int(req["seed"])
    method = req["method"]
    lg = []
    ts = time.perf_counter()
    if method == "true_086d3e0":
        p, _, meta = solve_dyna_lns(
            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
            temp_sel="uniform", op3_mode="disable", tol_max=0.0,
            wall_budget_s=b_s, dp_warmstart_frac=0.15, seed=sd, anytime_log=lg,
        )
    elif method == "cur_f15_p0_naive":
        p, _, meta = solve_dyna_lns(
            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
            temp_sel="uniform", op3_mode="disable", tol_max=0.0,
            wall_budget_s=b_s, dp_warmstart_sweeps=1, dp_warmstart_frac=0.15,
            dp_warmstart_polish=False, dp_warmstart_adaptive=False,
            use_measured_dp_dt=False, seed=sd, anytime_log=lg,
        )
    elif method == "hybrid_f45_p1":
        p, _, meta = solve_dyna_lns(
            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
            temp_sel="uniform", op3_mode="disable", tol_max=0.0,
            wall_budget_s=b_s, dp_warmstart_sweeps=1, dp_warmstart_frac=0.45,
            dp_warmstart_polish=True, dp_warmstart_adaptive=False,
            use_measured_dp_dt=True, seed=sd, anytime_log=lg,
        )
    else:
        raise ValueError(method)
    dt = time.perf_counter() - ts
    rep = check_plan_feasibility(inst, p, check_efforts=True)
    within = [float(cl) for tl, cl in lg if float(tl) <= b_s + 1e-9]
    sc = float(max(within)) if within else float(meta.get("cos_at_budget", p.cos))
    out = {
        "strict_cos": sc,
        "warm_cos": float(meta.get("warmstart_cos", sc)),
        "warmstart_s": float(meta.get("warmstart_s", 0.0)),
        "macro_steps": int(meta.get("macro_steps", 0)),
        "dp_passes": int(meta.get("warmstart_dp_passes", -1)),
        "dp_sweeps": int(meta.get("warmstart_sweeps_completed", -1)),
        "returned_s": float(meta.get("returned_s", dt)),
        "wall_s": float(dt),
        "overrun_s": float(meta.get("budget_overrun_s", max(0.0, dt - b_s))),
        "feasible": bool(rep.feasible),
        "crop_idx": int(inst.metadata.get("crop_idx", -1)) if cfg["is_real"] else -1,
    }
    print(json.dumps(out), flush=True)
"""


def _host_meta() -> Dict[str, Any]:
    try:
        la = [round(float(x), 2) for x in os.getloadavg()]
    except Exception:
        la = []
    def _cnt(pat: str) -> int:
        try:
            return int(subprocess.check_output(["pgrep", "-fc", pat], text=True).strip())
        except Exception:
            return -1
    return {
        "loadavg_1_5_15": la,
        "ray_rlrunner_procs": _cnt("ray::RLRunner"),
        "ray_collector_procs": _cnt("ray::Collector"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _spawn(root: str, tag: str) -> subprocess.Popen:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    p = subprocess.Popen(
        [PY, "-u", "-c", WORKER_CODE, root, tag],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )
    assert p.stdout is not None
    line = p.stdout.readline()
    if not line:
        err = p.stderr.read() if p.stderr else ""
        raise RuntimeError(f"Worker {tag} failed to start: {err}")
    msg = json.loads(line)
    assert msg.get("ready"), f"Unexpected ready msg: {msg}"
    return p


def _call(p: subprocess.Popen, req: Dict[str, Any]) -> Dict[str, Any]:
    assert p.stdin is not None and p.stdout is not None
    p.stdin.write(json.dumps(req) + "\n")
    p.stdin.flush()
    line = p.stdout.readline()
    if not line:
        err = p.stderr.read() if p.stderr else ""
        raise RuntimeError(f"Worker died: {err}")
    return json.loads(line)


def _paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> Dict[str, Any]:
    d = np.asarray(a, float) - np.asarray(b, float)
    n = int(len(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = float(np.mean(d) / sd) if sd > 1e-15 else 0.0
    w = int(np.sum(d > 1e-12))
    l = int(np.sum(d < -1e-12))
    pv = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if (w + l) else 1.0
    return {
        "n": n, "delta_bp": float(d.mean() * 1e4), "median_bp": float(np.median(d) * 1e4),
        "lo_bp": float(lo * 1e4), "hi_bp": float(hi * 1e4), "cohen_dz": dz,
        "W": w, "T": n - w - l, "L": l, "raw_p": pv,
    }


def _agg(recs: List[Dict[str, Any]], key: str, crop: bool) -> np.ndarray:
    if not crop:
        by_i: Dict[int, List[float]] = {}
        for r in recs:
            by_i.setdefault(int(r["inst_idx"]), []).append(float(r[key]))
        return np.array([float(np.mean(by_i[i])) for i in sorted(by_i)], float)
    by_c: Dict[int, Dict[int, List[float]]] = {}
    for r in recs:
        by_c.setdefault(int(r["crop_idx"]), {}).setdefault(int(r["inst_idx"]), []).append(float(r[key]))
    return np.array([float(np.mean([np.mean(v) for v in by_c[c].values()])) for c in sorted(by_c)], float)


def run_suites(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    target = args.suites.split(",") if args.suites else list(SUITES_DEFAULT)
    reps = 1 if args.smoke else int(args.reps)
    sys.path.insert(0, HYB_ROOT)
    from scripts.run_hybrid_dp_final import build_eval_suites
    suites_meta = build_eval_suites(smoke=bool(args.smoke))

    w_orig = _spawn(ORIG_ROOT, "orig")
    w_hyb = _spawn(HYB_ROOT, "hyb")
    methods = ("true_086d3e0", "cur_f15_p0_naive", "hybrid_f45_p1")
    rng = np.random.default_rng(20261228)
    try:
        for sname in target:
            out_p = os.path.join(args.out_dir, f"orig086_{sname}.json")
            if os.path.exists(out_p) and not args.overwrite:
                print(f"[Skip] {out_p}", flush=True)
                continue
            cfg = suites_meta[sname]
            n_inst = len(cfg["instances"])
            is_real = bool(cfg["is_real"])
            t0 = time.perf_counter()
            recs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
            for idx in range(n_inst):
                for rep in range(reps):
                    sd = 5000 + 1000 * rep + idx
                    order = list(methods)
                    rng.shuffle(order)
                    for m in order:
                        proc = w_orig if m == "true_086d3e0" else w_hyb
                        res = _call(proc, {"suite": sname, "inst_idx": idx, "seed": sd, "method": m, "smoke": bool(args.smoke)})
                        res.update({"inst_idx": idx, "rep": rep, "seed": sd})
                        recs[m].append(res)
            payload = {
                "suite": sname, "wall_budget_s": float(cfg["wall_budget_s"]), "is_real": is_real,
                "n_instances": n_inst, "reps": reps, "elapsed_s": time.perf_counter() - t0,
                "orig_commit": "086d3e0", "cur_commit": "d81c8c0",
                "host": _host_meta(), "records": recs,
            }
            json.dump(payload, open(out_p, "w", encoding="utf-8"))
            print(f"[Orig086] {sname} done in {payload['elapsed_s']:.1f}s -> {out_p}", flush=True)
    finally:
        for p in (w_orig, w_hyb):
            try:
                p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                p.stdin.flush()
                p.wait(timeout=10)
            except Exception:
                p.kill()


def summarize(args: argparse.Namespace) -> None:
    d = args.out_dir
    rows_md = [
        "# Isolated Paired Check: True `086d3e0` vs `F_sw1_f45_p1` (`d81c8c0`) vs `cur_f15_p0_naive` (`d81c8c0`)",
        "",
        "- Order: block-randomized `[true_086d3e0, cur_f15_p0_naive, hybrid_f45_p1]` inside every `(instance, rep)`.",
        "- Execution: persistent single-threaded workers (`OMP_NUM_THREADS=1`), one active solve at a time per suite coordinator.",
        "",
        "| Suite | Unit | `086d3e0` COS | `cur_f15_p0_naive` | `Hybrid` (`F_sw1_f45_p1`) | `cur_naive − 086d3e0` (bp, p) | `Hybrid − 086d3e0` (bp, 95% CI, W/T/L, raw p, Holm p) | Feas% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    out: Dict[str, Any] = {"suites": {}, "host_at_summary": _host_meta()}
    hyb_rows = []
    for sn in SUITES_DEFAULT:
        fp = os.path.join(d, f"orig086_{sn}.json")
        if not os.path.exists(fp):
            continue
        dat = json.load(open(fp, encoding="utf-8"))
        crop = bool(dat["is_real"])
        recs = dat["records"]
        a_o = _agg(recs["true_086d3e0"], "strict_cos", crop)
        a_n = _agg(recs["cur_f15_p0_naive"], "strict_cos", crop)
        a_h = _agg(recs["hybrid_f45_p1"], "strict_cos", crop)
        st_no = _paired_stats(a_n, a_o)
        st_ho = _paired_stats(a_h, a_o)
        st_hn = _paired_stats(a_h, a_n)
        st_ho["suite"] = sn
        hyb_rows.append(st_ho)
        unit = f"crop n={len(a_o)}" if crop else f"inst n={len(a_o)}"
        feas = min(
            100.0 * sum(r["feasible"] for r in recs[m]) / len(recs[m])
            for m in ("true_086d3e0", "cur_f15_p0_naive", "hybrid_f45_p1")
        )
        out["suites"][sn] = {
            "unit": unit, "host": dat["host"],
            "means": {
                "true_086d3e0": float(np.mean(_agg(recs["true_086d3e0"], "strict_cos", False))),
                "cur_f15_p0_naive": float(np.mean(_agg(recs["cur_f15_p0_naive"], "strict_cos", False))),
                "hybrid_f45_p1": float(np.mean(_agg(recs["hybrid_f45_p1"], "strict_cos", False))),
            },
            "steps": {m: float(np.mean([r["macro_steps"] for r in recs[m]])) for m in recs},
            "p95_ovr_ms": {m: float(np.percentile([r["overrun_s"]*1000.0 for r in recs[m]], 95)) for m in recs},
            "cur_naive_minus_086": st_no,
            "hybrid_minus_086": st_ho,
            "hybrid_minus_cur_naive": st_hn,
            "feas_pct": feas,
        }
    # Holm across all suites for Hybrid vs true_086d3e0
    rm = 0.0
    for j, r in enumerate(sorted(hyb_rows, key=lambda x: x["raw_p"])):
        rm = max(rm, min(1.0, float(r["raw_p"]) * (len(hyb_rows) - j)))
        r["holm_p"] = float(rm)
    for sn in SUITES_DEFAULT:
        if sn not in out["suites"]:
            continue
        s = out["suites"][sn]
        st_no = s["cur_naive_minus_086"]
        st_ho = s["hybrid_minus_086"]
        rows_md.append(
            f"| {sn} | {s['unit']} | {s['means']['true_086d3e0']:.5f} | {s['means']['cur_f15_p0_naive']:.5f} | "
            f"{s['means']['hybrid_f45_p1']:.5f} | {st_no['delta_bp']:+.2f} (p={st_no['raw_p']:.4g}) | "
            f"{st_ho['delta_bp']:+.2f} ([{st_ho['lo_bp']:+.1f},{st_ho['hi_bp']:+.1f}], {st_ho['W']}/{st_ho['T']}/{st_ho['L']}, p={st_ho['raw_p']:.4g}, hp={st_ho['holm_p']:.4g}) | {s['feas_pct']:.1f}% |"
        )
    mp = os.path.join(d, "orig086_report.md")
    jp = os.path.join(d, "orig086_summary.json")
    open(mp, "w", encoding="utf-8").write("\n".join(rows_md) + "\n")
    json.dump(out, open(jp, "w", encoding="utf-8"), indent=2)
    print("\n".join(rows_md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", choices=["run", "summarize"], default="run")
    ap.add_argument("--suites", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out_dir", default=f"{HYB_ROOT}/runs/hybrid_dp_warmstart/audit/orig086_paired")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run":
        run_suites(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
