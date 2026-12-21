"""Streamlined same-batch 7-suite external baseline comparison.

Compares 5 methods (each keeping its own configuration) on the exact 7 suites used in
the isolated 086d3e0 paired check, single-threaded (`OMP_NUM_THREADS=1`), explicit
Numba + CUDA warmup, block-randomized within every `(instance, rep)`:
  1. Hybrid-DP-LNS      (frozen F_sw1_f45_p1: 1sw, frac=0.45, polish=True, R=3)
  2. Classical FAB-DP   (max_iters=10, wall_budget_s, R=3)
  3. CMV (ESWA'26)      (competitive=True, deterministic R=1)
  4. DACS               (num_ants=12, wall_budget_s, R=3)
  5. NGASP (TEVC'26)    (num_ants=12, wall_budget_s, 4 train seeds averaged per instance)

HARD POLICY: NEVER touch GPU 1 (hard assertion).
Saves completely independently under `runs/hybrid_dp_warmstart/external_baselines_7suite/`.
Zero cross-batch splicing.
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.models.gnn import StaticNGASPNet
from dyna_search.solvers.baselines import solve_cmv, solve_dacs, solve_fab_dp
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.dyna_solver import solve_ngasp
from dyna_search.solvers.feasibility import check_plan_feasibility
from scripts.run_hybrid_dp_final import ANYTIME_FRACS, build_eval_suites
from scripts.run_journal_stage3_final import TRAIN_SEEDS
from scripts.run_lns_benchmarks import _warmup_numba

SUITES_7 = (
    "ZeroShot_100x100_8s",
    "Fresh_100x100_8s",
    "Smooth64_5s",
    "Vortex25_2s",
    "DEM25_2s",
    "Real-A_2s",
    "Real-C_2s",
)

METHODS_5 = (
    "Hybrid-DP-LNS",
    "Classical FAB-DP",
    "CMV (ESWA'26)",
    "DACS",
    "NGASP (TEVC'26)",
)

FROZEN_KW: Dict[str, Any] = dict(
    dp_warmstart_sweeps=1,
    dp_warmstart_frac=0.45,
    dp_warmstart_polish=True,
    dp_warmstart_adaptive=False,
    use_measured_dp_dt=True,
)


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


def _sample_anytime(alog: List[Tuple[float, float]], ckpts: List[float]) -> List[float]:
    if not alog:
        return [0.0 for _ in ckpts]
    pts = sorted((float(t), float(c)) for t, c in alog)
    out = []
    j = 0
    cur = pts[0][1]
    for tk in ckpts:
        while j < len(pts) and pts[j][0] <= tk + 1e-9:
            cur = max(cur, pts[j][1])
            j += 1
        out.append(float(cur))
    return out


def _strict_cos(alog: List[Tuple[float, float]], wall_budget_s: float, fallback: float) -> float:
    within = [float(cl) for tl, cl in alog if float(tl) <= wall_budget_s + 1e-9]
    return float(max(within)) if within else float(fallback)


def _load_ngasp_models(device: torch.device) -> List[StaticNGASPNet]:
    models = []
    for s_idx in range(len(TRAIN_SEEDS)):
        p = os.path.join(ROOT, "runs", "p1_journal", "seeds", f"seed_{s_idx}", "ngasp.pt")
        m = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        models.append(m)
    return models


def _warmup(device: torch.device, ng_m: StaticNGASPNet) -> None:
    _warmup_numba()
    w = generate_ma_ospv_instance(
        grid_h=16, grid_w=16, horizon=16, num_agents=2, heterogeneous=True,
        num_modes=2, drift_mode="vortex", drift_strength=2.0, effort_budget=2,
        sensor_gain=0.16, seed=999,
    )
    solve_cmv(w, competitive=True)
    solve_dacs(w, num_iters=2, num_ants=2, seed=0)
    solve_fab_dp(w, max_iters=2, seed=0)
    solve_ngasp(w, ng_m, device, num_ants=2, seed=0, wall_budget_s=0.3)
    solve_dyna_lns(
        w, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        op3_mode="disable", max_macro_steps=4, seed=0, **FROZEN_KW,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)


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


def _holm(rows: List[Dict[str, Any]]) -> None:
    rm = 0.0
    m = len(rows)
    for j, r in enumerate(sorted(rows, key=lambda x: x["raw_p"])):
        rm = max(rm, min(1.0, float(r["raw_p"]) * (m - j)))
        r["holm_p"] = float(rm)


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


def run_worker(args: argparse.Namespace) -> None:
    gpu = int(args.gpu)
    assert gpu != 1, "HARD POLICY VIOLATION: NEVER touch GPU 1!"
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{gpu}" if (gpu >= 0 and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    ng_models = _load_ngasp_models(device)
    _warmup(device, ng_models[0])

    suites = build_eval_suites(smoke=bool(args.smoke))
    target = args.suites.split(",") if args.suites else list(SUITES_7)
    reps = 1 if args.smoke else int(args.reps)
    n_ng_seeds = 1 if args.smoke else len(TRAIN_SEEDS)
    rng = np.random.default_rng(20261229 + max(0, gpu))

    for sname in target:
        out_p = os.path.join(args.out_dir, f"ext7_{sname}.json")
        if os.path.exists(out_p) and not args.overwrite:
            print(f"[Skip] {out_p}", flush=True)
            continue
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        is_real = bool(cfg["is_real"])
        ckpts = [b_s * f for f in ANYTIME_FRACS]
        t0 = time.perf_counter()
        recs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHODS_5}

        for idx, inst in enumerate(cfg["instances"]):
            crop_idx = int(inst.metadata.get("crop_idx", -1)) if is_real else -1
            for rep in range(reps):
                sd = 5000 + 1000 * rep + idx
                order = list(METHODS_5)
                rng.shuffle(order)
                for m in order:
                    if m == "CMV (ESWA'26)":
                        if rep > 0:
                            continue
                        ts = time.perf_counter()
                        p = solve_cmv(inst, competitive=True)
                        dt = time.perf_counter() - ts
                        rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                        lg = [(dt, float(p.cos))]
                        recs[m].append({
                            "inst_idx": idx, "crop_idx": crop_idx, "rep": 0, "seed": sd,
                            "strict_cos": float(p.cos), "returned_s": float(dt),
                            "overrun_s": max(0.0, float(dt) - b_s),
                            "over_budget": bool(dt > b_s),
                            "feasible": bool(rep_f.feasible),
                            "max_turn_deg": float(getattr(rep_f, "max_turn_deg", 0.0)),
                            "anytime": _sample_anytime(lg, ckpts),
                        })
                    elif m == "NGASP (TEVC'26)":
                        if rep > 0:
                            continue
                        for s_idx in range(n_ng_seeds):
                            lg = []
                            ts = time.perf_counter()
                            p, _ = solve_ngasp(inst, ng_models[s_idx], device, num_ants=12, seed=5000 + idx, wall_budget_s=b_s, anytime_log=lg)
                            dt = time.perf_counter() - ts
                            rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                            sc = _strict_cos(lg, b_s, float(p.cos))
                            recs[m].append({
                                "inst_idx": idx, "crop_idx": crop_idx, "rep": 0,
                                "seed": 5000 + idx, "train_seed": TRAIN_SEEDS[s_idx],
                                "strict_cos": sc, "returned_s": float(dt),
                                "overrun_s": max(0.0, float(dt) - b_s),
                                "feasible": bool(rep_f.feasible),
                                "max_turn_deg": float(getattr(rep_f, "max_turn_deg", 0.0)),
                                "anytime": _sample_anytime(lg, ckpts),
                            })
                    elif m == "DACS":
                        lg = []
                        ts = time.perf_counter()
                        p, _ = solve_dacs(inst, num_ants=12, seed=sd, wall_budget_s=b_s, anytime_log=lg)
                        dt = time.perf_counter() - ts
                        rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                        sc = _strict_cos(lg, b_s, float(p.cos))
                        recs[m].append({
                            "inst_idx": idx, "crop_idx": crop_idx, "rep": rep, "seed": sd,
                            "strict_cos": sc, "returned_s": float(dt),
                            "overrun_s": max(0.0, float(dt) - b_s),
                            "feasible": bool(rep_f.feasible),
                            "max_turn_deg": float(getattr(rep_f, "max_turn_deg", 0.0)),
                            "anytime": _sample_anytime(lg, ckpts),
                        })
                    elif m == "Classical FAB-DP":
                        lg = []
                        ts = time.perf_counter()
                        p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=b_s, anytime_log=lg)
                        dt = time.perf_counter() - ts
                        rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                        sc = _strict_cos(lg, b_s, float(p.cos))
                        recs[m].append({
                            "inst_idx": idx, "crop_idx": crop_idx, "rep": rep, "seed": sd,
                            "strict_cos": sc, "returned_s": float(dt),
                            "overrun_s": max(0.0, float(dt) - b_s),
                            "feasible": bool(rep_f.feasible),
                            "max_turn_deg": float(getattr(rep_f, "max_turn_deg", 0.0)),
                            "anytime": _sample_anytime(lg, ckpts),
                        })
                    elif m == "Hybrid-DP-LNS":
                        lg = []
                        p, _, meta = solve_dyna_lns(
                            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                            temp_sel="uniform", op3_mode="disable", tol_max=0.0,
                            wall_budget_s=b_s, seed=sd, anytime_log=lg, **FROZEN_KW,
                        )
                        rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                        sc = _strict_cos(lg, b_s, float(meta.get("cos_at_budget", p.cos)))
                        recs[m].append({
                            "inst_idx": idx, "crop_idx": crop_idx, "rep": rep, "seed": sd,
                            "strict_cos": sc, "warm_cos": float(meta.get("warmstart_cos", sc)),
                            "warmstart_s": float(meta.get("warmstart_s", 0.0)),
                            "dp_sweeps": int(meta.get("warmstart_sweeps_completed", 0)),
                            "dp_passes": int(meta.get("warmstart_dp_passes", 0)),
                            "macro_steps": int(meta.get("macro_steps", 0)),
                            "returned_s": float(meta.get("returned_s", 0.0)),
                            "overrun_s": float(meta.get("budget_overrun_s", 0.0)),
                            "feasible": bool(rep_f.feasible),
                            "max_turn_deg": float(getattr(rep_f, "max_turn_deg", 0.0)),
                            "anytime": _sample_anytime(lg, ckpts),
                        })

        payload = {
            "suite": sname, "wall_budget_s": b_s, "is_real": is_real,
            "n_instances": len(cfg["instances"]), "reps": reps, "gpu": gpu,
            "elapsed_s": time.perf_counter() - t0, "host": _host_meta(),
            "records": recs,
        }
        json.dump(payload, open(out_p, "w", encoding="utf-8"))
        print(f"[Ext7 g={gpu}] {sname} done in {payload['elapsed_s']:.1f}s -> {out_p}", flush=True)


def summarize(args: argparse.Namespace) -> None:
    d = args.out_dir
    md = [
        "# Streamlined Same-Batch External Baseline Comparison (7 Suites, 5 Methods)",
        "",
        "- **Methods** (each retains its own configuration; zero cross-batch splicing): `Hybrid-DP-LNS` (frozen `F_sw1_f45_p1`, `R=3`), `Classical FAB-DP` (`R=3`), `CMV (ESWA'26)` (deterministic `R=1`), `DACS` (`R=3`), `NGASP (TEVC'26)` (4 training seeds `{101,202,303,404}` averaged per instance).",
        "- **Protocol**: single-threaded (`OMP_NUM_THREADS=1`), explicit Numba+CUDA warmup, block-randomized order inside `(instance, rep)`, strict pre-deadline `COS`, independent post-solve feasibility audit.",
        "- **Real-DEM primary unit**: `n=5` crops (min exact two-sided Wilcoxon `p=0.0625`); `n=15` instances reported in JSON as supplementary.",
        "",
        "| Suite | Unit | `Hybrid-DP-LNS` | `FAB-DP` | `CMV` | `DACS` | `NGASP` | Friedman p | `H−FAB` (bp, hp) | `H−CMV` (bp, hp) | `H−DACS` (bp, hp) | `H−NGASP` (bp, hp) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    summary: Dict[str, Any] = {"suites": {}, "host_at_summary": _host_meta()}
    pooled_ovr: Dict[str, List[float]] = {m: [] for m in METHODS_5}
    pooled_feas: Dict[str, List[bool]] = {m: [] for m in METHODS_5}
    anytime_out: Dict[str, Any] = {}

    for sn in SUITES_7:
        fp = os.path.join(d, f"ext7_{sn}.json")
        if not os.path.exists(fp):
            continue
        dat = json.load(open(fp, encoding="utf-8"))
        crop = bool(dat["is_real"])
        recs = dat["records"]
        arrs = {m: _agg(recs[m], "strict_cos", crop) for m in METHODS_5}
        arrs_i = {m: _agg(recs[m], "strict_cos", False) for m in METHODS_5}
        means = {m: float(np.mean(arrs_i[m])) for m in METHODS_5}
        fr_p = float(friedmanchisquare(*[arrs[m] for m in METHODS_5]).pvalue) if len(arrs["Hybrid-DP-LNS"]) >= 2 else 1.0

        c_rows = []
        c_supp = {}
        for m in METHODS_5:
            if m == "Hybrid-DP-LNS":
                continue
            r = _paired_stats(arrs["Hybrid-DP-LNS"], arrs[m])
            r["ref"] = m
            c_rows.append(r)
            if crop:
                c_supp[m] = _paired_stats(arrs_i["Hybrid-DP-LNS"], arrs_i[m])
        _holm(c_rows)
        by_ref = {r["ref"]: r for r in c_rows}

        for m in METHODS_5:
            pooled_ovr[m].extend([float(x["overrun_s"]) * 1000.0 for x in recs[m]])
            pooled_feas[m].extend([bool(x["feasible"]) for x in recs[m]])
        anytime_out[sn] = {
            m: [float(x) for x in np.mean([r["anytime"] for r in recs[m]], axis=0)]
            for m in METHODS_5
        }
        unit = f"crop n={len(arrs['Hybrid-DP-LNS'])}" if crop else f"inst n={len(arrs['Hybrid-DP-LNS'])}"
        cmv_over = int(sum(1 for r in recs["CMV (ESWA'26)"] if r.get("over_budget", False)))
        cmv_max_s = float(max(r["returned_s"] for r in recs["CMV (ESWA'26)"]))
        summary["suites"][sn] = {
            "unit": unit, "wall_budget_s": dat["wall_budget_s"], "host": dat["host"],
            "friedman_p": fr_p, "means": means, "hybrid_vs": by_ref, "hybrid_vs_inst_supp": c_supp,
            "p95_ovr_ms": {m: float(np.percentile([r["overrun_s"] * 1000.0 for r in recs[m]], 95)) for m in METHODS_5},
            "feas_pct": {m: float(100.0 * sum(r["feasible"] for r in recs[m]) / len(recs[m])) for m in METHODS_5},
            "cmv_over_budget_cnt": cmv_over, "cmv_max_s": cmv_max_s,
        }
        def _fc(m):
            r = by_ref[m]
            return f"{r['delta_bp']:+.1f} ({r['holm_p']:.3g})"
        md.append(
            f"| {sn} | {unit} | **{means['Hybrid-DP-LNS']:.5f}** | {means['Classical FAB-DP']:.5f} | "
            f"{means['CMV (ESWA\'26)']:.5f} | {means['DACS']:.5f} | {means['NGASP (TEVC\'26)']:.5f} | "
            f"{fr_p:.3g} | {_fc('Classical FAB-DP')} | {_fc('CMV (ESWA\'26)')} | {_fc('DACS')} | {_fc('NGASP (TEVC\'26)')} |"
        )

    md.append("")
    md.append("## Pooled Return-Time Overrun & Feasibility (7 Suites Pooled)")
    md.append("")
    md.append("| Method | Median Overrun (ms) | p95 Overrun (ms) | Max Overrun (ms) | Feas% |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    summary["pooled"] = {}
    for m in METHODS_5:
        ov = pooled_ovr[m]
        fl = pooled_feas[m]
        if not ov:
            continue
        rec = {
            "med_ovr_ms": float(np.median(ov)),
            "p95_ovr_ms": float(np.percentile(ov, 95)),
            "max_ovr_ms": float(np.max(ov)),
            "feas_pct": float(100.0 * sum(fl) / len(fl)),
        }
        summary["pooled"][m] = rec
        md.append(f"| {m} | {rec['med_ovr_ms']:.1f} | {rec['p95_ovr_ms']:.1f} | {rec['max_ovr_ms']:.1f} | {rec['feas_pct']:.1f}% |")

    summary["anytime_25pt"] = anytime_out
    mp = os.path.join(d, "ext7_report.md")
    jp = os.path.join(d, "ext7_summary.json")
    open(mp, "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(summary, open(jp, "w", encoding="utf-8"), indent=2)
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", choices=["run", "summarize"], default="run")
    ap.add_argument("--suites", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "runs", "hybrid_dp_warmstart", "external_baselines_7suite"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run":
        run_worker(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
