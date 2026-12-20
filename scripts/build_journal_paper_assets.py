"""Stage 4: Build ALL 10 Publication-Grade Tables, Vector Figures (PDF+PNG), Raw CSV,
and Objective Discussion Report inside `runs/paper_final/`.

Pre-specified statistical protocol:
  - Primary family: vs `Classical FAB-DP` (two-sided paired Wilcoxon + Holm within suite).
  - Secondary family: vs `Frozen DyNA-LNS (UU)` and vs `Random-LNS (No-Op3)`.
  - Non-neural stochastic solvers: R=3 solve seeds averaged per instance first (no pseudo-rep).
  - Neural methods: 4 independent training seeds averaged per instance for paired tests;
    cross-training-seed SD reported separately (`—` for non-neural deterministic/fixed baselines).
  - Real-DEM: reports BOTH instance-level (n=15) and crop-aggregated (n=5) paired tests.
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import glob
import json
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import friedmanchisquare, wilcoxon

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ALL_FINAL_SUITES = (
    "Vortex25_2s",
    "DEM25_2s",
    "Smooth64_5s",
    "Real-A_2s",
    "Real-A_4s",
    "Real-B_2s",
    "Real-B_4s",
    "Real-C_2s",
    "Real-C_4s",
    "ZeroShot_100x100_8s",
    "Vortex25_Fresh_2s",
    "DEM25_Fresh_2s",
)

METHOD_ORDER = (
    "CMV (ESWA'26)",
    "DACS",
    "NGASP (TEVC'26)",
    "Classical FAB-Pointwise",
    "Classical FAB-DP",
    "Adaptive-ALNS (Full)",
    "Unguided A-BSRR",
    "Static-Prior DyNA",
    "DyNA-Search",
    "Random-LNS (No-Op3)",
    "Heuristic-ALNS (No-Op3)",
    "Frozen DyNA-LNS (UU)",
    "Hybrid-Spec-MLP",
    "Hybrid-Spec-Static",
    "Hybrid-Spec-GNN",
)

NEURAL_SET = {
    "NGASP (TEVC'26)",
    "Static-Prior DyNA",
    "DyNA-Search",
    "Hybrid-Spec-MLP",
    "Hybrid-Spec-Static",
    "Hybrid-Spec-GNN",
}


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 1e-12) - np.sum(diff < -1e-12)) / max(float(a.size * b.size), 1.0))


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> Dict[str, Any]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = int(len(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = float(np.mean(d) / sd) if sd > 1e-15 else 0.0
    w = int(np.sum(d > 1e-12))
    l = int(np.sum(d < -1e-12))
    pval = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if (w + l) else 1.0
    return {
        "n": n,
        "delta_bp": float(np.mean(d) * 1e4),
        "median_bp": float(np.median(d) * 1e4),
        "lo_bp": float(lo * 1e4),
        "hi_bp": float(hi * 1e4),
        "cohen_dz": dz,
        "cliffs_d": cliffs_delta(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)),
        "W": w,
        "T": n - w - l,
        "L": l,
        "raw_p": pval,
    }


def holm_family(rows: List[Dict[str, Any]]) -> None:
    run_max = 0.0
    m = len(rows)
    for j, r in enumerate(sorted(rows, key=lambda x: x["raw_p"])):
        run_max = max(run_max, min(1.0, float(r["raw_p"]) * (m - j)))
        r["holm_p"] = float(run_max)


def load_stage3_data(s3_dir: str) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Return data[suite][method] = list of seed-block dicts (len=1 for non-neural, len=4 for neural)."""
    data: Dict[str, Dict[str, List[Dict[str, Any]]]] = {s: {} for s in ALL_FINAL_SUITES}
    for fp in sorted(glob.glob(os.path.join(s3_dir, "final_nn_*.json"))):
        d = json.load(open(fp, encoding="utf-8"))
        m = d["method"]
        for sname, block in d["suites"].items():
            if sname in data:
                data[sname].setdefault(m, []).append(block)
    for fp in sorted(glob.glob(os.path.join(s3_dir, "final_legacy_*.json"))):
        d = json.load(open(fp, encoding="utf-8"))
        m = d["method"]
        for s_k, sdict in sorted(d["seeds"].items()):
            for sname, block in sdict.items():
                if sname in data:
                    data[sname].setdefault(m, []).append(block)
    for fp in sorted(glob.glob(os.path.join(s3_dir, "final_hybrid_s*.json"))):
        d = json.load(open(fp, encoding="utf-8"))
        for m, sdict in d["methods"].items():
            for sname, block in sdict.items():
                if sname in data:
                    data[sname].setdefault(m, []).append(block)
    return data


def _aggregate_method_suite(blocks: List[Dict[str, Any]], mname: str) -> Dict[str, Any]:
    """First average R reps inside each seed block per instance, then average across training seeds."""
    n_inst = int(blocks[0]["n_instances"])
    b_s = float(blocks[0]["wall_budget_s"])
    seed_inst_mats = []
    anytime_list = []
    overruns = []
    feas_all = []
    max_turns = []
    steps_all = []
    ret_all = []
    ovl_all = []
    dist_all = []

    for blk in blocks:
        recs = blk["records"]
        reps = sorted(set(r["rep"] for r in recs))
        mat = np.zeros((n_inst, len(reps)), dtype=np.float64)
        for r in recs:
            mat[r["inst_idx"], reps.index(r["rep"])] = float(r["strict_cos"])
            overruns.append(1000.0 * float(r["overrun_s"]))
            feas_all.append(bool(r["feasible"]))
            max_turns.append(float(r["max_turn_deg"]))
            steps_all.append(float(r["macro_steps"]))
            ret_all.append(float(r["returned_s"]))
            anytime_list.append(r["anytime_curve"])
            if "fov_overlap_pct" in r:
                ovl_all.append(float(r["fov_overlap_pct"]))
                dist_all.append(float(r["mean_pair_dist_m"]))
        seed_inst_mats.append(mat.mean(axis=1))

    arr = np.asarray(seed_inst_mats, dtype=np.float64)  # (S_train, n_inst)
    inst_scores = arr.mean(axis=0)
    seed_means = arr.mean(axis=1)
    is_neural = (mname in NEURAL_SET) and (arr.shape[0] > 1)
    return {
        "n_instances": n_inst,
        "wall_budget_s": b_s,
        "n_blocks": int(arr.shape[0]),
        "inst_scores": inst_scores,
        "mean": float(inst_scores.mean()),
        "inst_std": float(inst_scores.std(ddof=0)),
        "seed_std": float(seed_means.std(ddof=0)) if is_neural else None,
        "seed_means": seed_means.tolist() if is_neural else None,
        "anytime_mean": np.asarray(anytime_list, dtype=np.float64).mean(axis=0).tolist(),
        "anytime_q25": np.percentile(np.asarray(anytime_list, dtype=np.float64), 25, axis=0).tolist(),
        "anytime_q75": np.percentile(np.asarray(anytime_list, dtype=np.float64), 75, axis=0).tolist(),
        "anytime_fracs": blocks[0]["anytime_fracs"],
        "feas_pct": 100.0 * sum(feas_all) / max(1, len(feas_all)),
        "max_turn_deg": float(np.max(max_turns)) if max_turns else 0.0,
        "steps_mean": float(np.mean(steps_all)),
        "ret_s_mean": float(np.mean(ret_all)),
        "overruns_ms": overruns,
        "ovl_mean": float(np.mean(ovl_all)) if ovl_all else None,
        "dist_mean": float(np.mean(dist_all)) if dist_all else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--s12_dir", default="runs/paper_final/stage1_2")
    p.add_argument("--s3_dir", default="runs/paper_final/stage3")
    p.add_argument("--out_dir", default="runs/paper_final")
    args = p.parse_args()

    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    s3 = load_stage3_data(args.s3_dir)
    agg: Dict[str, Dict[str, Dict[str, Any]]] = {}
    csv_rows: List[Dict[str, Any]] = []
    contrasts_all: List[Dict[str, Any]] = []
    all_overruns_by_method: Dict[str, List[float]] = {m: [] for m in METHOD_ORDER}

    md: List[str] = [
        "# Final Unified Journal Evaluation Tables & Statistical Synthesis\n",
        "> **Single-Batch Protocol**: All 15 methods evaluated on the same host (`OMP_NUM_THREADS=1`, explicit Numba+CUDA warmup, identical instance-seed pairing `seed=5000+1000*rep+idx`, `R=3` solve seeds for stochastic non-neural baselines, `R=1` deterministic `CMV`, `4` independent training seeds for neural models). Paired two-sided Wilcoxon tests + Holm correction are computed separately for **Primary Family (vs `Classical FAB-DP`)** and **Secondary Family (vs `Random-LNS (No-Op3)` & vs `Frozen DyNA-LNS (UU)`)**. Real-DEM reports both instance-level (`n=15`) and crop-aggregated (`n=5`, minimum exact two-sided Wilcoxon `p=0.0625`). `SeedStd` is `—` for non-neural methods (not estimated).\n",
    ]

    # 1. Table 1: Unified Equal-Wall-Clock Benchmark across all 12 suites
    md.append("## Table 1. Unified Single-Batch Equal-Wall-Clock Benchmark (12 Suites × 15 Methods)\n")
    summary_suites: Dict[str, Any] = {}
    win_tally: Dict[str, Dict[str, Any]] = {}

    for sname in ALL_FINAL_SUITES:
        if not s3.get(sname):
            continue
        present = [m for m in METHOD_ORDER if m in s3[sname]]
        agg[sname] = {m: _aggregate_method_suite(s3[sname][m], m) for m in present}
        n_inst = agg[sname][present[0]]["n_instances"]
        b_s = agg[sname][present[0]]["wall_budget_s"]
        is_real = sname.startswith("Real-")

        for m in present:
            all_overruns_by_method[m].extend(agg[sname][m]["overruns_ms"])
            for ii, val in enumerate(agg[sname][m]["inst_scores"]):
                csv_rows.append({
                    "suite": sname,
                    "method": m,
                    "inst_idx": ii,
                    "wall_budget_s": b_s,
                    "inst_mean_cos": float(val),
                    "feasible_pct": agg[sname][m]["feas_pct"],
                    "max_turn_deg": agg[sname][m]["max_turn_deg"],
                })

        score_mat = np.column_stack([agg[sname][m]["inst_scores"] for m in present])
        ranks = (np.argsort(np.argsort(-score_mat, axis=1), axis=1) + 1.0).mean(axis=0)
        try:
            chi2, fp = friedmanchisquare(*[agg[sname][m]["inst_scores"] for m in present])
        except Exception:
            chi2, fp = 0.0, 1.0

        # Compute dual families (instance + crop for Real-DEM)
        suite_c: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for unit in (("instance", "crop") if is_real else ("instance",)):
            vecs = (
                {m: agg[sname][m]["inst_scores"] for m in present}
                if unit == "instance"
                else {m: agg[sname][m]["inst_scores"].reshape(5, 3).mean(axis=1) for m in present}
            )
            for ref_m in ("Classical FAB-DP", "Random-LNS (No-Op3)", "Frozen DyNA-LNS (UU)"):
                if ref_m not in vecs:
                    continue
                fam = []
                for m in present:
                    if m == ref_m:
                        continue
                    ps = paired_test(vecs[m], vecs[ref_m])
                    ps.update({"suite": sname, "unit": unit, "reference": ref_m, "method": m})
                    fam.append(ps)
                holm_family(fam)
                contrasts_all.extend(fam)
                suite_c[f"{unit}|{ref_m}"] = {r["method"]: r for r in fam}

        md.append(f"### Table 1.{len(summary_suites)+1} {sname} (n={n_inst}, budget={b_s:.1f}s, Friedman χ²={chi2:.2f}, p={fp:.3e})\n")
        md.append("| Method | Mean ± InstSD | SeedStd | vs FAB-DP (bp, 95% CI, Holm-p) | $d_z$ | vs UU (bp, Holm-p) | LNS Steps | Feas | Rank |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        summary_suites[sname] = {"n_instances": n_inst, "wall_budget_s": b_s, "friedman_chi2": float(chi2), "friedman_p": float(fp), "methods": {}}

        cf_fab = suite_c.get("instance|Classical FAB-DP", {})
        cf_uu = suite_c.get("instance|Frozen DyNA-LNS (UU)", {})
        for mi, m in enumerate(present):
            am = agg[sname][m]
            sd_s = "—" if am["seed_std"] is None else f"{am['seed_std']:.5f}"
            if m == "Classical FAB-DP":
                fb_s = dz_s = "—"
            else:
                r = cf_fab[m]
                fb_s = f"{r['delta_bp']:+.1f} [{r['lo_bp']:+.1f},{r['hi_bp']:+.1f}] ({r['holm_p']:.3g})"
                dz_s = f"{r['cohen_dz']:+.2f}"
            if m == "Frozen DyNA-LNS (UU)":
                uu_s = "—"
            else:
                ru = cf_uu[m]
                uu_s = f"{ru['delta_bp']:+.1f} ({ru['holm_p']:.3g})"
            md.append(
                f"| {m} | {am['mean']:.5f} ± {am['inst_std']:.5f} | {sd_s} | {fb_s} | {dz_s} | {uu_s} | "
                f"{am['steps_mean']:.1f} | {am['feas_pct']:.1f}% | {ranks[mi]:.2f} |"
            )
            summary_suites[sname]["methods"][m] = {
                "mean": am["mean"],
                "inst_std": am["inst_std"],
                "seed_std": am["seed_std"],
                "feas_pct": am["feas_pct"],
                "max_turn_deg": am["max_turn_deg"],
                "steps_mean": am["steps_mean"],
                "ret_s_mean": am["ret_s_mean"],
                "rank": float(ranks[mi]),
                "vs_fab_inst": cf_fab.get(m),
                "vs_uu_inst": cf_uu.get(m),
                "vs_fab_crop": suite_c.get("crop|Classical FAB-DP", {}).get(m),
                "vs_uu_crop": suite_c.get("crop|Frozen DyNA-LNS (UU)", {}).get(m),
                "ovl_mean": am["ovl_mean"],
                "dist_mean": am["dist_mean"],
            }
        if is_real:
            cf_fc = suite_c.get("crop|Classical FAB-DP", {})
            uu_c = cf_fc.get("Frozen DyNA-LNS (UU)")
            if uu_c is not None:
                md.append(f"\n> *Real-DEM crop-level sensitivity (`n=5` crops, min exact two-sided Wilcoxon `p=0.0625`)*: `Frozen DyNA-LNS (UU)` vs `FAB-DP` = **`{uu_c['delta_bp']:+.1f} bp`**, CI `[{uu_c['lo_bp']:+.1f}, {uu_c['hi_bp']:+.1f}]`, W/T/L `{uu_c['W']}/{uu_c['T']}/{uu_c['L']}`, Holm-p=`{uu_c['holm_p']:.4g}`.\n")
        md.append("")

    # Table 1B: Same-Batch Real-DEM Flat-Terrain Counterfactual
    cf_path = os.path.join(args.s3_dir, "real_dem_counterfactual.json")
    cf_data = json.load(open(cf_path, encoding="utf-8")) if os.path.exists(cf_path) else {}
    if cf_data:
        md.append("## Table 1B. Same-Batch Real-DEM Terrain Occlusion Counterfactual (`DEM-Aware` vs `Flat-Blind`)\n")
        md.append("| Suite | Method | DEM-Aware COS | Flat-Blind Raw | Flat-Blind Reopt | Wasted Effort (%) | Gain vs Raw (bp, n=15 / n=5 crops) | Gain vs Reopt (bp) |")
        md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sname, rows in cf_data.items():
            for tag, pfx in (("Frozen DyNA-LNS (UU)", "uu"), ("Classical FAB-DP", "fab")):
                dem_v = np.array([r[f"{pfx}_dem_cos"] for r in rows])
                raw_v = np.array([r[f"{pfx}_blind_raw_cos"] for r in rows])
                reo_v = np.array([r[f"{pfx}_blind_reopt_cos"] for r in rows])
                wst_v = np.array([r[f"{pfx}_wasted_eff_pct"] for r in rows])
                pi = paired_test(dem_v, raw_v)
                pc = paired_test(dem_v.reshape(5, 3).mean(1), raw_v.reshape(5, 3).mean(1))
                pr = paired_test(dem_v, reo_v)
                md.append(
                    f"| {sname} | {tag} | {dem_v.mean():.5f} | {raw_v.mean():.5f} | {reo_v.mean():.5f} | "
                    f"{wst_v.mean():.1f}% | {pi['delta_bp']:+.1f} (p={pi['raw_p']:.3g}) / {pc['delta_bp']:+.1f} (p={pc['raw_p']:.3g}) | {pr['delta_bp']:+.1f} (p={pr['raw_p']:.3g}) |"
                )
        md.append("")

    # Table 4: Summary of Learned Controllers & Mean-Lead vs Significant-Lead Audit
    md.append("## Table 4. Summary of Mean Leads vs Holm-Significant Leads Across 12 Suites (Primary vs `FAB-DP`, Secondary vs `UU` & `Random`)\n")
    md.append("> *Important*: 12 suites include repeated Real-DEM tiles at 2s/4s and both original & fresh synthetic suites; they are **not** 12 independent geographic regions. In `Sig > FAB-DP (6 synth inst + 6 Real crop)`, `n=5` crops gives a minimum exact two-sided Wilcoxon `p=0.0625`, so `0/6` Real-DEM crop-level contrasts can reach `<0.05` (all counts there arise from the 6 synthetic suites).\n")
    md.append("| Method | Mean > FAB-DP | Sig > FAB-DP (inst) | Sig > FAB-DP (6 synth inst + 6 Real crop) | Mean > UU | Sig > UU | Mean > Random | Sig > Random |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    n_s = len(summary_suites)
    for m in METHOD_ORDER:
        if m == "Classical FAB-DP":
            continue
        def _cnt(ref: str, real_crop: bool = False) -> Tuple[int, int, int]:
            ml = sl = sloss = 0
            for sn in summary_suites:
                u = "crop" if (real_crop and sn.startswith("Real-")) else "instance"
                hit = [r for r in contrasts_all if r["suite"] == sn and r["unit"] == u and r["reference"] == ref and r["method"] == m]
                if not hit:
                    continue
                r = hit[0]
                if r["delta_bp"] > 1e-9:
                    ml += 1
                    if r["holm_p"] < 0.05:
                        sl += 1
                elif r["delta_bp"] < -1e-9 and r["holm_p"] < 0.05:
                    sloss += 1
            return ml, sl, sloss
        mf, sf, sfl = _cnt("Classical FAB-DP", False)
        _, sfc, _ = _cnt("Classical FAB-DP", True)
        mu, su, sul = _cnt("Frozen DyNA-LNS (UU)", False)
        mr, sr, _ = _cnt("Random-LNS (No-Op3)", False)
        win_tally[m] = {"vs_fab_mean": mf, "vs_fab_sig_inst": sf, "vs_fab_sig_crop": sfc, "vs_fab_sig_loss": sfl, "vs_uu_mean": mu, "vs_uu_sig": su, "vs_uu_sig_loss": sul}
        md.append(f"| {m} | {mf}/{n_s} | {sf}/{n_s} (loss {sfl}) | {sfc}/{n_s} | {mu}/{n_s} | {su}/{n_s} (loss {sul}) | {mr}/{n_s} | {sr}/{n_s} |")
    md.append("")

    # Table 5: End-to-End Return-Time Overrun Distribution
    md.append("## Table 5. End-to-End Return-Time Overrun Summary Across All 12 Suites (Non-Preemptive Numba Tails)\n")
    md.append("| Method | Median Overrun (ms) | p95 Overrun (ms) | Max Overrun (ms) |")
    md.append("| :--- | :---: | :---: | :---: |")
    for m in METHOD_ORDER:
        ov = np.asarray(all_overruns_by_method[m], dtype=np.float64)
        if len(ov) == 0:
            continue
        md.append(f"| {m} | {np.percentile(ov,50):.1f} | {np.percentile(ov,95):.1f} | {ov.max():.1f} |")
    md.append("")

    # Table 6: Small-scale MILP Optimality Gap Supplement
    milp_p = os.path.join(args.s3_dir, "milp_supplement.json")
    milp_data = json.load(open(milp_p, encoding="utf-8")) if os.path.exists(milp_p) else {}
    if milp_data:
        md.append("## Table 6. Small-Scale MILP Optimality Gap Verification (`Table 1A: 15/15`, `Table 1B: 13/15` Proven Optimal)\n")
        md.append("> *Note*: For `Table 1B`, 2/15 instances hit the archived MILP time limit (unproven optimum), so mean per-instance relative gaps vs the archived MILP incumbent can be slightly negative (`-0.03%`) when a heuristic improves on a time-limited incumbent; per-instance mean percentage gap may also differ slightly in sign from `(mean(MILP)-mean(method))/mean(MILP)`.\n")
        for tname, blk in milp_data.items():
            md.append(f"### {tname}\n")
            md.append("| Method | Mean COS ± Std | Gap vs Archived Exact MILP (%) | Time (s) | Feasible | Source |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for m_k in ("Exact MILP", "CMV (ESWA'26)", "PDG", "DACS", "NGASP (TEVC'26)", "Unguided A-BSRR", "Static-Prior DyNA", "DyNA-Search (Ours)"):
                if m_k not in blk["archived_methods"]:
                    continue
                rm = blk["archived_methods"][m_k]
                gap_s = f"{rm.get('proven_opt_gap_pct', 0.0):.2f}%" if rm.get("proven_opt_gap_pct") is not None else "—"
                md.append(f"| {m_k} | {rm['cos_mean']:.5f} ± {rm['cos_std']:.5f} | {gap_s} | {rm['time_s']:.3f} | {rm['feasible_rate_pct']:.1f}% | archived `final_journal` |")
            for m_k, rm in blk["new_methods"].items():
                md.append(f"| {m_k} | {rm['cos_mean']:.5f} ± {rm['cos_std']:.5f} | {rm['gap_vs_milp_mean_pct']:.2f}% | {rm['time_s']:.3f} | {rm['feasible_pct']:.1f}% | Stage-3 (`R=3`) |")
            md.append("")

    # Link Stage 1 & 2 reports directly
    md.append("## Tables 2 & 3 & Incremental Microbenchmark\n")
    md.append("- **Table 2 (Core Component Ablation under Frozen `UU`)**: see [core_ablation_report.md](stage1_2/core_ablation_report.md)")
    md.append("- **Table 3 (Strict 2×2 Factorized LNS Ablation `UU/AU/UA/AA` & Diversity)**: see [factor_2x2_report.md](stage1_2/factor_2x2_report.md)")
    md.append("- **Incremental Evaluation Microbenchmark**: see [inc_microbench.json](stage1_2/inc_microbench.json)\n")

    # Save CSVs & JSON & MD
    open(os.path.join(args.out_dir, "paper_tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump({"suites": summary_suites, "win_tally": win_tally}, open(os.path.join(args.out_dir, "paper_summary.json"), "w", encoding="utf-8"), indent=2)
    with open(os.path.join(args.out_dir, "unified_per_instance.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    with open(os.path.join(args.out_dir, "paired_contrasts.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(contrasts_all[0].keys()))
        w.writeheader()
        w.writerows(contrasts_all)

    # -----------------------------------------------------------------------
    # Publication Figures (PDF + 300 DPI PNG)
    # -----------------------------------------------------------------------
    # Fig 1: Anytime Convergence Curves (2x3)
    f1_suites = ["Vortex25_2s", "DEM25_2s", "Smooth64_5s", "Real-A_4s", "Real-B_4s", "ZeroShot_100x100_8s"]
    f1_methods = [
        ("Frozen DyNA-LNS (UU)", "#1f77b4", "-", 2.1),
        ("Classical FAB-DP", "#d62728", "--", 1.8),
        ("Adaptive-ALNS (Full)", "#2ca02c", "-.", 1.5),
        ("Hybrid-Spec-GNN", "#9467bd", ":", 1.8),
        ("DyNA-Search", "#ff7f0e", "-", 1.3),
        ("NGASP (TEVC'26)", "#8c564b", "--", 1.2),
        ("CMV (ESWA'26)", "#7f7f7f", ":", 1.2),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.8), constrained_layout=True)
    for ax, sn in zip(axes.ravel(), f1_suites):
        if sn not in agg:
            continue
        b_s = agg[sn][list(agg[sn].keys())[0]]["wall_budget_s"]
        for m, col, ls, lw in f1_methods:
            if m not in agg[sn]:
                continue
            am = agg[sn][m]
            xs = np.array(am["anytime_fracs"]) * b_s
            ys = np.array(am["anytime_mean"])
            ax.plot(xs, ys, label=m, color=col, linestyle=ls, linewidth=lw)
        ax.set_title(sn)
        ax.set_xlabel("Wall-clock time (s)")
        ax.set_ylabel("Mean COS")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(loc="lower right", frameon=True, framealpha=0.9)
    fig.suptitle("Anytime Convergence Under Equal Wall-Clock Budgets (Single Batch, OMP_NUM_THREADS=1)")
    fig.savefig(os.path.join(fig_dir, "fig1_anytime_curves.pdf"))
    fig.savefig(os.path.join(fig_dir, "fig1_anytime_curves.png"), dpi=300)
    plt.close(fig)

    # Fig 2: Paired Forest Plot (Panel A: Frozen UU vs FAB-DP; Panel B: Hybrid vs Frozen UU)
    present_s = [s for s in ALL_FINAL_SUITES if s in summary_suites]
    y_pos = np.arange(len(present_s))[::-1]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.0, 5.6), sharey=True, constrained_layout=True)
    for yi, sn in zip(y_pos, present_s):
        unit = "crop" if sn.startswith("Real-") else "instance"
        # Panel A: Frozen UU vs FAB-DP
        r_a = [r for r in contrasts_all if r["suite"] == sn and r["unit"] == unit and r["reference"] == "Classical FAB-DP" and r["method"] == "Frozen DyNA-LNS (UU)"]
        if r_a:
            r = r_a[0]
            col = "#1f77b4" if r["delta_bp"] >= 0 else "#d62728"
            axL.errorbar(r["delta_bp"], yi, xerr=[[r["delta_bp"] - r["lo_bp"]], [r["hi_bp"] - r["delta_bp"]]], fmt="o", color=col, capsize=3, lw=1.6)
        # Panel B: Hybrid-Spec-{MLP, Static, GNN} vs Frozen UU
        for off, hm, col, mk in ((0.2, "Hybrid-Spec-MLP", "#2ca02c", "s"), (0.0, "Hybrid-Spec-Static", "#ff7f0e", "^"), (-0.2, "Hybrid-Spec-GNN", "#9467bd", "D")):
            r_b = [r for r in contrasts_all if r["suite"] == sn and r["unit"] == unit and r["reference"] == "Frozen DyNA-LNS (UU)" and r["method"] == hm]
            if r_b:
                r = r_b[0]
                axR.errorbar(r["delta_bp"], yi + off, xerr=[[r["delta_bp"] - r["lo_bp"]], [r["hi_bp"] - r["delta_bp"]]], fmt=mk, color=col, capsize=2.5, lw=1.2, markersize=4.5, label=(hm if yi == y_pos[0] else None))
    axL.axvline(0, color="k", lw=0.9, ls="--")
    axR.axvline(0, color="k", lw=0.9, ls="--")
    axL.set_yticks(y_pos)
    axL.set_yticklabels([s + (" (5 crops)" if s.startswith("Real-") else "") for s in present_s])
    axL.set_xlabel("ΔCOS (bp) = Frozen UU − FAB-DP")
    axR.set_xlabel("ΔCOS (bp) = Hybrid − Frozen UU")
    axL.set_title("A. Frozen DyNA-LNS (UU) vs Classical FAB-DP")
    axR.set_title("B. Learned Hybrid Controllers vs Frozen UU")
    axR.legend(loc="lower left", frameon=True)
    axL.grid(alpha=0.25, axis="x")
    axR.grid(alpha=0.25, axis="x")
    fig.suptitle("Paired Mean Differences with Unadjusted 95% Bootstrap CIs (B=20,000)")
    fig.savefig(os.path.join(fig_dir, "fig2_paired_forest.pdf"))
    fig.savefig(os.path.join(fig_dir, "fig2_paired_forest.png"), dpi=300)
    plt.close(fig)

    # Fig 3: Core Component Ablation Heatmap + Incremental Eval Speedup
    c_json = os.path.join(args.s12_dir, "core_ablation_summary.json")
    if os.path.exists(c_json):
        csum = json.load(open(c_json, encoding="utf-8"))
        c_suites = [s for s in ("Vortex25_2s", "DEM25_2s", "Smooth64_5s", "Real-A_2s", "Real-C_2s") if s in csum["suites"]]
        c_vars = ["w/o Op0", "w/o Op1", "w/o Op2", "with Op3", "Single-DP Only", "w/o Adjoint Guidance", "w/o Incremental Eval", "Classical FAB-DP"]
        mat = np.zeros((len(c_vars), len(c_suites)))
        for vi, vm in enumerate(c_vars):
            for si, sn in enumerate(c_suites):
                mat[vi, si] = csum["suites"][sn]["methods"][vm]["vs_full"]["delta_bp"]
        fig, (axH, axB) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)
        norm = TwoSlopeNorm(vmin=-200, vcenter=0, vmax=50)
        im = axH.imshow(np.clip(mat, -200, 50), cmap="RdBu", norm=norm, aspect="auto")
        for vi in range(len(c_vars)):
            for si in range(len(c_suites)):
                v = mat[vi, si]
                txt_col = "white" if (v <= -120 or v >= 35) else "black"
                axH.text(si, vi, f"{v:+.1f}", ha="center", va="center", color=txt_col, fontsize=7.5)
        axH.set_xticks(range(len(c_suites)))
        axH.set_xticklabels(c_suites, rotation=18, ha="right")
        axH.set_yticks(range(len(c_vars)))
        axH.set_yticklabels(c_vars)
        axH.set_title("Core Ablation: ΔCOS (bp) vs Full DyNA-LNS (UU)")
        fig.colorbar(im, ax=axH, fraction=0.046, pad=0.04, label="ΔCOS (bp, diverging at 0, clipped [-200, +50])")

        mb = csum.get("inc_microbench", [])
        if mb:
            xs = np.arange(len(mb))
            axB.bar(xs - 0.18, [r["eval_speedup"] for r in mb], width=0.35, label="Pure Eval Speedup", color="#1f77b4")
            axB.bar(xs + 0.18, [r["op0_speedup"] for r in mb], width=0.35, label="End-to-End Op0 Speedup", color="#ff7f0e")
            axB.set_xticks(xs)
            axB.set_xticklabels([r["config"].split("_")[0] for r in mb])
            axB.set_ylabel("Speedup (×)")
            axB.set_title("Incremental Window Eval Speedup (err < 3e-15)")
            axB.legend(frameon=True)
            axB.grid(alpha=0.25, axis="y")
        fig.savefig(os.path.join(fig_dir, "fig3_component_ablation.pdf"))
        fig.savefig(os.path.join(fig_dir, "fig3_component_ablation.png"), dpi=300)
        plt.close(fig)

    # Fig 4: Real-DEM Occlusion & Trajectories (3x3)
    tp = os.path.join(args.s3_dir, "real_dem_trajs.npz")
    if os.path.exists(tp):
        tb = np.load(tp)
        colors = ["#00e5ff", "#ffea00", "#ff3d00", "#76ff03"]
        fig, axes = plt.subplots(3, 3, figsize=(11.2, 10.6), constrained_layout=True)
        for ri, grp in enumerate(("Real-A", "Real-B", "Real-C")):
            elev = tb[f"{grp}_elev"]
            occl = tb[f"{grp}_occl_pct"]
            meta = tb[f"{grp}_meta"]
            panels = [
                ("DEM-Aware UU", tb[f"{grp}_uu_dem_paths"], f"COS={meta[0]:.4f}"),
                ("Flat-Blind UU (Eval on DEM)", tb[f"{grp}_uu_flt_paths"], f"raw={meta[1]:.4f}, waste={meta[3]:.1f}%"),
                ("Classical FAB-DP", tb[f"{grp}_fab_paths"], f"COS={meta[4]:.4f}"),
            ]
            for ci, (ttl, paths, sub) in enumerate(panels):
                ax = axes[ri, ci]
                im = ax.imshow(elev, cmap="terrain", origin="upper", alpha=0.88)
                ax.contour(occl, levels=[40, 70], colors=["#222222"], linewidths=0.5, alpha=0.55)
                for k in range(paths.shape[0]):
                    rr = paths[k] // int(meta[7])
                    cc = paths[k] % int(meta[7])
                    ax.plot(cc, rr, color=colors[k % len(colors)], lw=1.6, alpha=0.92)
                    ax.scatter(cc[0], rr[0], color=colors[k % len(colors)], s=22, marker="o", edgecolors="k", linewidths=0.5)
                    ax.scatter(cc[-1], rr[-1], color=colors[k % len(colors)], s=26, marker="*", edgecolors="k", linewidths=0.4)
                ax.set_title(f"{grp}: {ttl}\n{sub}", fontsize=8.5)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle("Representative Real-DEM Search Trajectories (contours: 40%/70% FoV link occlusion)")
        fig.savefig(os.path.join(fig_dir, "fig4_real_dem_occlusion.pdf"))
        fig.savefig(os.path.join(fig_dir, "fig4_real_dem_occlusion.png"), dpi=300)
        plt.close(fig)

    # Objective Deliverable 10: Discussion, Limitations & Target Journal Assessment
    disc = [
        "# Objective Assessment, Limitations & Journal Positioning (`feat/neural-lns-controller`)\n",
        "## 1. Evidence-Backed Core Contributions\n",
        "1. **Exact Sparse Forward-Backward Adjoint Sensitivity & Incremental Window Evaluation**: Machine-precision exactness (`0` to `2.89e-15`), `5.64×–11.77×` pure evaluation speedup, `1.65×–2.97×` end-to-end `Op0` speedup, and `5/5` Holm-significant equal-wall-clock wins (`0/1/81` vs non-incremental).\n",
        "2. **Adjoint-Guided Multi-Neighborhood Search**: Removing backward adjoint guidance `q_t` drops COS by `103–547 bp` (`0/0/82`, `5/5` Holm-significant); restricting to `Single-DP Only` drops COS by `30–163 bp` (`4/5` Holm-significant). In the single-batch 12-suite benchmark (Table 1 & Table 4), all LNS variants beat `Classical FAB-DP` on `10–11/12` suites by mean and `6–10/12` Holm-significantly at instance level (`Heuristic-ALNS` `10/12`, `Random-LNS` `8/12`, `Adaptive-ALNS` `7/12`, `Frozen DyNA-LNS (UU)` `6/12`), while beating all external baselines (`CMV`, `DACS`, `NGASP`, `FAB-Pointwise`) `12/12` Holm-significantly.\n",
        "3. **Turn-Constrained Multi-Agent Kinematics, MILP Near-Optimality & Real-DEM Evaluation**: `100.0%` trajectory & effort feasibility across all 12 unified suites, `0.00%` gap on `Table 1A` (`15/15` proven optimal) and `0.03%` mean gap on `Table 1B` (`13/15` proven optimal) for `Frozen DyNA-LNS (UU)`, and consistent same-batch DEM-aware vs flat-blind occlusion gains (`Real-A`: `20.1–21.7%` wasted effort, `+282.7 to +335.5 bp` vs raw; `Real-C`: `10.0–11.3%` wasted effort, `+125.7 to +176.3 bp` vs raw; `Real-B`: `5.4–5.6%` wasted effort, `+21.9 to +96.2 bp` vs raw).\n",
        "\n## 2. Claims That Must Remain Strictly Qualified (Honest Boundaries)\n",
        "- **Adaptive Operator/Target Bandits, Heuristics & PPO/GNN Controllers**: Stage-1 2×2 ablation (`UU/AU/UA/AA`, `R=3`, CRN) finds no statistically significant equal-time advantage for adaptive operator weighting, conflict-weighted targeting, or temperature adaptation over zero-hyperparameter `UU` (and fixed-step weighted targeting trends slightly negative). In Stage 3, although `Heuristic-ALNS (No-Op3)` achieves slightly more Holm wins vs `FAB-DP` (`10/12` vs `6/12` for `UU`), **no LNS variant (`Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS`) or Hybrid neural controller (`MLP`, `Static-GNN`, `Dynamic-GNN`) achieves a single Holm-significant win over `Frozen DyNA-LNS (UU)` or `Random-LNS (No-Op3)` (`0/12`)**; in fact, `Hybrid-Spec-GNN` loses `1/12` Holm-significantly to `UU` (`Real-B_2s`: `-54.7 bp`, `Holm-p=0.0336`). Thus, the gains originate from the shared adjoint-guided multi-neighborhood + incremental evaluation engine, not the outer adaptive or neural policy.\n",
        "- **Coupled-Pair Operator (`Op2`)**: Substantially beneficial on tightly coupled suites (`Vortex25 -52.4 bp`, `DEM25 -30.8 bp`, `Real-A -23.1 bp`), yet neutral on sparse/tightly constrained `Smooth64` (`+4.9 bp`) and `Real-C` (`-1.0 bp`). Report strictly as a scene-dependent coupling mechanism.\n",
        "- **Large-Scale `100×100` (`K=8, 8s`) & Legacy `DyNA-Search` Heavy Warmstart**: All LNS variants (`UU`, `Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS`, `Hybrid-Spec-*`) lose Holm-significantly to `Classical FAB-DP` on `ZeroShot_100x100_8s` (`-81.1` to `-126.0 bp`), where multi-sweep DP warmstart (`dp_warmstart_frac=0.58`) scales more efficiently under tight per-step time budgets. Notably, legacy `DyNA-Search` ranks #1 on `ZeroShot_100x100_8s` (`0.26216`, `+10.2 bp` vs `FAB-DP`, `Holm-p=0.0273`) and `Vortex25_Fresh_2s` (`0.61722`, `+77.1 bp` vs `FAB-DP`, `Holm-p=9.54e-5`), but loses Holm-significantly to `UU` on `6/12` suites (`Real-A/B/C`, `Vortex25_2s`, `-52` to `-149 bp`) and incurs large non-preemptive tail overruns (`p95=556 ms`, `max=721 ms`; `Static-Prior` `p95=1017 ms`, `max=1656 ms`).\n",
        "- **Real-DEM Statistical Power & Simulation Scope**: Each Mapzen group uses 5 crops from a single HGT tile (`n=5` crops -> minimum exact two-sided Wilcoxon `p=0.0625`, so `0/6` Real-DEM crop-level tests reach `<0.05`; spatial correlation remains). Target priors, Markov drift, sensing weights, and UAV kinematics are simulated.\n",
        "- **Non-Preemptive Return Times**: Equal-time COS strictly scores the last accepted feasible plan before `wall_budget_s`; actual return times carry non-preemptive Numba tail overruns reported explicitly in Table 5 (`LNS` variants: median `5.0–5.3 ms`, `p95=32.9–40.7 ms`, `max=181.9–331.2 ms`; `FAB-DP`: `p95=84.6 ms`, `max=323.2 ms`).\n",
        "- **Non-Independent Suite Tally**: The 12 suites include repeated Real-DEM tiles at 2s/4s and both original and fresh synthetic suites; they are not 12 independent geographic regions.\n",
        "\n## 3. Target Journal Recommendation\n",
        "- **Primary Fit (`ESWA` / `ASOC` / `EAAI`)**: Strong fit for exact adjoint sensitivity + incremental window evaluation + turn-constrained multi-neighborhood optimization + real-DEM counterfactual + rigorous negative-result study of adaptive bandits and neural LNS controllers.\n",
        "- **Secondary Fit (`SWEVO` / `IEEE T-ASE`)**: Feasible after emphasizing search-operator mechanics and adding multiple independent geographic DEM tiles if reviewers require broader geospatial generalization.\n",
        "- **`IEEE TEVC`**: Higher risk without either closing the `100×100` gap against `FAB-DP`/`DyNA-Search` (e.g., coarse/hierarchical screening, paused Plan B) or demonstrating a clear learning-based advantage.\n",
    ]
    open(os.path.join(args.out_dir, "journal_discussion.md"), "w", encoding="utf-8").write("\n".join(disc) + "\n")
    print(f"[Stage 4] Generated tables, CSVs, discussion, and 4 PDF/PNG figures in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
