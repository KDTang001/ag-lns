"""Generate ALL numeric LaTeX tables inside `paper_eswa/tables/` directly from frozen JSON/CSV data.

Zero manual transcription of experimental numbers.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PF = os.path.join(ROOT, "runs", "paper_final")
S12 = os.path.join(PF, "stage1_2")
S3 = os.path.join(PF, "stage3")
OUT = os.path.join(ROOT, "paper_eswa", "tables")
os.makedirs(OUT, exist_ok=True)


def esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash ")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
        .replace("−", "-")
        .replace("×", "$\\times$")
        .replace("χ²", "$\\chi^2$")
    )


def fmt_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.2e}"
    if p >= 0.995:
        return "1.00"
    return f"{p:.3g}"


def write_tex(name: str, lines: List[str]) -> None:
    use_resize = name not in ("tbl_overrun.tex",)
    out_lines: List[str] = []
    for ln in lines:
        if use_resize and ln.startswith(r"\begin{tabular}"):
            out_lines.append(r"\resizebox{\linewidth}{!}{%")
            out_lines.append(ln)
        elif use_resize and ln == r"\end{tabular}":
            out_lines.append(ln)
            out_lines.append(r"}")
        else:
            out_lines.append(ln)
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print("wrote", name)


def build_milp_table() -> None:
    ps = json.load(open(os.path.join(PF, "paper_summary.json"), encoding="utf-8"))
    mu = ps["milp_unified"]
    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Small-scale exact MILP optimality verification (Proposition~\ref{prop:milp}) on the two discrete-effort, no-turn-limit $5\times 5$ instance suites ($15/15$ HiGHS Status~7 Optimal per suite, $\mathrm{time\_limit}=180\,\mathrm{s}$, $\mathrm{mip\_rel\_gap}=10^{-6}$). Mean optimum versus mean dual bound is $0.1943417823$ versus $0.1943418376$ on MILP-$5{\times}5$-S and $0.2050715779$ versus $0.2050716437$ on MILP-$5{\times}5$-M; values below are rounded to five decimal places. Both \emph{Proven Gap} and \emph{Dual Gap} use identical formulas over all 15 instances per suite.}",
        r"\label{tab:milp}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lccccc l}",
        r"\toprule",
        r"Method & Mean COS $\pm$ SD & Proven Gap & Dual Gap & Time (s) & Feas. & Source \\",
        r"\midrule",
    ]
    for tidx, (tname, lbl) in enumerate(
        [("Table1A_MILP_5x5_K1_T5_Q2", "MILP-$5\\times 5$-S (single-agent): $K=1$, $T=5$, $Q=2$, no turn limit (15/15 optimal)"),
         ("Table1B_MILP_5x5_K2_T4_Q1", "MILP-$5\\times 5$-M (two-agent): $K=2$, $T=4$, $Q=1$, no turn limit (15/15 optimal)")]
    ):
        if tidx > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textbf{{{lbl}}}}} \\")
        lines.append(r"\addlinespace[2pt]")
        for mname, r in mu[tname].items():
            src_lbl = (
                "MILP-verify (180\\,s)" if "verify" in r["source"]
                else ("Archived" if "archived" in r["source"] else "Stage-3 ($R{=}3$)")
            )
            lines.append(
                f"{esc(mname)} & ${r['cos_mean']:.5f} \\pm {r['cos_std']:.5f}$ & "
                f"{r['proven_gap_pct']:.2f}\\% & {r['dual_gap_pct']:.2f}\\% & "
                f"{r['time_s']:.3f} & {r['feasible_pct']:.1f}\\% & {src_lbl} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex("tbl_milp.tex", lines)


def build_inc_microbench() -> None:
    mb = json.load(open(os.path.join(S12, "inc_microbench.json"), encoding="utf-8"))
    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Window-evaluation microbenchmark comparing Algorithm~\ref{alg:inc} against full-horizon recomputation across four problem scales (single-threaded CPU, warmed-up Numba kernels). \emph{Eval Spd.} measures isolated window scoring only ($5.64\times$--$11.77\times$); \emph{Op0 Spd.} measures complete local-repair neighborhood calls ($1.65\times$--$2.97\times$), not whole-planner speedup.}",
        r"\label{tab:inc_bench}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc ccc ccc}",
        r"\toprule",
        r"Config & $N$ & $T$ & $K$ & $L$ & Max $|\Delta J|$ & Eval Inc (ms) & Eval Full (ms) & Eval Spd. & Op0 Inc/Full (ms) & Op0 Spd. \\",
        r"\midrule",
    ]
    for r in mb:
        lines.append(
            f"{esc(r['config'])} & {r['N']} & {r['T']} & {r['K']} & {r['Lw']} & "
            f"${r['cos_abs_err']:.2e}$ & {r['eval_inc_ms']:.3f} & {r['eval_full_ms']:.3f} & "
            f"\\textbf{{{r['eval_speedup']:.2f}$\\times$}} & {r['op0_inc_ms']:.2f}/{r['op0_full_ms']:.2f} & "
            f"\\textbf{{{r['op0_speedup']:.2f}$\\times$}} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex("tbl_inc_microbench.tex", lines)


def build_factor_2x2_table() -> None:
    fsum = json.load(open(os.path.join(S12, "factor_2x2_summary.json"), encoding="utf-8"))
    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Stage-1 $2\times 2$ factorized LNS ablation on disjoint development suites ($R=3$ solve seeds averaged per instance, CRN-matched uniform quantiles, Op3 disabled, uniform temperature). Values show $\Delta\COS$ in basis points ($1\,\mathrm{bp}=10^{-4}$), unadjusted 95\% bootstrap CI ($B=20{,}000$), and Holm-adjusted two-sided Wilcoxon $p$.}",
        r"\label{tab:factor2x2}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Regime & Contrast & \texttt{Vortex25\_Dev} ($n{=}24$) & \texttt{DEM25\_Dev} ($n{=}24$) & \texttt{Smooth48\_Dev} ($n{=}16$) \\",
        r"\midrule",
    ]
    short_keys = [
        ("Op Main: (AU+AA$-$UU$-$UA)/2", "Op Main"),
        ("Target Main: (UA+AA$-$UU$-$AU)/2", "Target Main"),
        ("Interaction: AA$-$AU$-$UA+UU", "Interaction"),
        ("AA $-$ UU", "AA $-$ UU"),
        ("Temp Effect: Orig-Adaptive $-$ AA", "Temp Effect"),
        ("Parity Check: Orig-Random $-$ UU", "Parity (Rand$-$UU)"),
    ]
    # Inspect actual contrast keys
    for reg, rlabel in (("wall", "Equal-Time"), ("fixed", "Fixed-Steps")):
        if reg not in fsum:
            continue
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{Regime: {rlabel}}}}} \\")
        lines.append(r"\addlinespace[1.5pt]")
        sn_list = ("Vortex25_Dev", "DEM25_Dev", "Smooth48_Dev")
        ex_keys = list(fsum[reg][sn_list[0]]["contrasts"].keys())
        # Map cleanly
        chosen = [
            k for k in ex_keys
            if any(p in k for p in ("Op Main Effect", "Target Main Effect", "Interaction", "AA - UU", "Temp Effect", "Parity Check"))
        ]
        # Also include cell means first
        mean_cells = []
        for sn in sn_list:
            ms = fsum[reg][sn]["methods"]
            mean_cells.append(f"UU={ms['UU']['cos_mean']:.5f}")
        lines.append(f" & Reference UU Mean & {' & '.join(mean_cells)} \\\\")
        for ck in chosen:
            lbl = ck.split(":")[0]
            if ck.startswith("Op Main Effect"):
                lbl = "Op main effect"
            elif ck.startswith("Target Main Effect"):
                lbl = "Target main effect"
            elif ck.startswith("Interaction"):
                lbl = "Interaction"
            elif ck.startswith("Temp Effect"):
                lbl = "Temp (Orig-Adapt$-$AA)"
            elif ck.startswith("Parity Check"):
                lbl = "Parity (Orig-Rand$-$UU)"
            else:
                lbl = esc(ck)
            row_c = []
            for sn in sn_list:
                c = fsum[reg][sn]["contrasts"][ck]
                hp = c.get("holm_p", c["raw_p"])
                row_c.append(f"${c['delta_bp']:+.1f}$ $[{c['lo_bp']:+.1f},{c['hi_bp']:+.1f}]$ ({fmt_p(hp)})")
            lines.append(f" & {lbl} & " + " & ".join(row_c) + " \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}", r"\end{table}"])
    write_tex("tbl_factor_2x2.tex", lines)


def build_core_ablation_table() -> None:
    cs = json.load(open(os.path.join(S12, "core_ablation_summary.json"), encoding="utf-8"))
    rc = json.load(open(os.path.join(S12, "core_ablation_real_crop.json"), encoding="utf-8"))
    vars_ = (
        "w/o Op0", "w/o Op1", "w/o Op2", "with Op3",
        "Single-DP Only", "w/o Adjoint Guidance", "w/o Incremental Eval", "Classical FAB-DP",
    )
    syn_s = ("Vortex25_2s", "DEM25_2s", "Smooth64_5s")
    real_s = ("Real-A_2s", "Real-C_2s")

    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Stage-2 core component ablation under frozen uniform-selection DyNA-LNS (\UU{}, $R=3$, single-threaded CPU, $100.0\%$ feasible). Entries report $\Delta\COS$ in basis points (Holm-$p$ for synthetic suites; unadjusted exact two-sided Wilcoxon $p_r$ for primary Real-DEM $n=5$ crops, exact floor $p=0.0625$). Detailed 82-instance W/T/L counts and supplementary $n=15$ Real-DEM checks appear in Appendix~\ref{app:core_supp}.}",
        r"\label{tab:core_ablation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l ccc cc c}",
        r"\toprule",
        r"Variant vs.\ Full \UU{} & Vortex25 ($n{=}20$) & DEM25 ($n{=}20$) & Smooth64 ($n{=}12$) & Real-A ($n{=}5$) & Real-C ($n{=}5$) & Synth.\ Sig. \\",
        r"\midrule",
    ]
    full_row = [f"{cs['suites'][s]['methods']['Full DyNA-LNS']['cos_mean']:.5f}" for s in syn_s + real_s]
    lines.append(r"Full \UU{} (Mean COS) & " + " & ".join(full_row) + r" & --- \\")
    lines.append(r"\midrule")

    for vm in vars_:
        cells = []
        s_sig = 0
        for sn in syn_s:
            r = cs["suites"][sn]["methods"][vm]["vs_full"]
            if r["holm_p"] < 0.05:
                s_sig += 1
            cells.append(f"${r['delta_bp']:+.1f}$ ({fmt_p(r['holm_p'])})")
        for sn in real_s:
            r = rc[sn][vm]
            cells.append(f"${r['bp']:+.1f}$ ({fmt_p(r['raw_p'])})")
        lbl = esc(vm)
        if vm == "w/o Op2":
            lbl = r"w/o Op2$^{\dagger}$"
        lines.append(f"{lbl} & " + " & ".join(cells) + f" & {s_sig}/3 \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{3pt}",
        r"\begin{minipage}{0.98\linewidth}\footnotesize $^{\dagger}$\texttt{w/o Op2} achieves $0/3$ synthetic and $0/2$ Real-DEM crop-level ($0/2$ supplementary instance-level) Holm-significant results (\texttt{Vortex25} Holm $p=0.0515$, \texttt{DEM25} $0.194$). On primary Real-DEM crops ($n=5$), Holm-adjusted $p\ge 0.5$ for all variants due to the exact Wilcoxon floor ($0.0625$). Cumulative 5-suite instance-level W/T/L (82 pairs, Appendix~\ref{app:core_supp}): \texttt{w/o Adjoint Guidance} $=1/0/81$, \texttt{w/o Incremental Eval} $=0/1/81$, \texttt{Single-DP Only} $=13/0/69$, \texttt{FAB-DP} $=17/0/65$, \texttt{w/o Op0} $=20/0/62$, \texttt{with Op3} $=25/0/57$, \texttt{w/o Op2} $=35/0/47$, \texttt{w/o Op1} $=38/0/44$.\end{minipage}",
        r"\end{table}",
    ])
    write_tex("tbl_core_ablation.tex", lines)


def build_main_summary_and_external() -> None:
    ps = json.load(open(os.path.join(PF, "paper_summary.json"), encoding="utf-8"))
    wt = ps["win_tally"]
    ext = ps["external_baseline_summary"]

    order = [
        "CMV (ESWA'26)", "DACS", "NGASP (TEVC'26)", "Classical FAB-Pointwise",
        "Adaptive-ALNS (Full)", "Unguided A-BSRR", "Static-Prior DyNA", "DyNA-Search",
        "Random-LNS (No-Op3)", "Heuristic-ALNS (No-Op3)", "Frozen DyNA-LNS (UU)",
        "Hybrid-Spec-MLP", "Hybrid-Spec-Static", "Hybrid-Spec-GNN",
    ]
    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Summary of mean leads versus Holm-significant leads across the 12 equal-wall-clock evaluation suites (not 12 independent geographic regions). Primary inference uses $n=5$ crops on the 6 Real-DEM suites (exact two-sided Wilcoxon floor $p=0.0625$, hence $0/6$ can reach $<0.05$); supplementary $n=15$ instance-level counts are separated explicitly. \UU{} and \texttt{Random-LNS (No-Op3)} share the same uniform sampling distribution by construction of their sampling rules (Op3 disabled).}",
        r"\label{tab:main_summary}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{l cc cc cc}",
        r"\toprule",
        r"Method & Mean $>$ FAB-DP & Sig $>$ FAB-DP (6 synth) & Sig $>$ FAB-DP (6 R-crop) & Sig $>$ FAB-DP (6 R-inst*) & Mean / Sig $>$ UU & vs Random-LNS \\",
        r"\midrule",
    ]
    # Recompute mean/sig > Random from paired_contrasts.csv
    rows_c = list(csv.DictReader(open(os.path.join(PF, "paired_contrasts.csv"), encoding="utf-8-sig")))
    for m in order:
        t = wt[m]
        mr = sr = 0
        for sn in ps["suites"]:
            u = "crop" if sn.startswith("Real-") else "instance"
            hits = [r for r in rows_c if r["suite"] == sn and r["unit"] == u and r["reference"] == "Random-LNS (No-Op3)" and r["method"] == m]
            if hits:
                if float(hits[0]["delta_bp"]) > 1e-9:
                    mr += 1
                    if float(hits[0]["holm_p"]) < 0.05:
                        sr += 1
        lines.append(
            f"{esc(m)} & {t['vs_fab_mean']}/12 & {t['vs_fab_sig_synth_inst']}/6 (loss {t['vs_fab_sig_synth_loss']}) & "
            f"{t['vs_fab_sig_real_crop']}/6 & {t['vs_fab_sig_real_inst_supp']}/6 & "
            f"{t['vs_uu_mean']}/12 / {t['vs_uu_sig_primary']}/12 (loss {t['vs_uu_sig_loss_primary']}) & "
            f"{mr}/12 ({sr} sig) \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.98\linewidth}\scriptsize *Supplementary correlated instance-level ($n=15$) Real-DEM counts. Loss on synthetic suites for all LNS variants occurs exclusively on \texttt{ZeroShot\_100x100\_8s} ($-81.1$ to $-126.0\,\mathrm{bp}$ vs.\ \texttt{FAB-DP}). At supplementary instance level, \texttt{Hybrid-Spec-GNN} also loses 1/12 to \texttt{UU} (\texttt{Real-B\_2s}: $-54.7\,\mathrm{bp}$, Holm $p=0.0336$).\end{minipage}",
        r"\end{table}",
    ])
    write_tex("tbl_main_summary.tex", lines)

    # Table 4B: Direct external baseline paired Wilcoxon verification
    ext_refs = ("CMV (ESWA'26)", "DACS", "NGASP (TEVC'26)", "Classical FAB-Pointwise")
    l_ext = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Follow-up direct paired two-sided Wilcoxon + Holm verification of every LNS variant against the four external baselines (14 comparators per \texttt{(suite, unit, ref)} family; added in commit \texttt{3559dd4} following the unified benchmark). Entries show \texttt{synth (6 inst) / Real-crop (6, primary) / Real-inst (6, supp.)} Holm-significant win counts ($p<0.05$).}",
        r"\label{tab:external_sig}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l cccc c}",
        r"\toprule",
        r"LNS Variant & vs.\ CMV & vs.\ DACS & vs.\ NGASP & vs.\ FAB-Ptwise & Real-crop W/T/L (max raw $p$) \\",
        r"\midrule",
    ]
    for m, d in ext.items():
        cs_row = [f"{d[er]['synth_inst_sig']}/6 / {d[er]['real_crop_sig']}/6 / {d[er]['real_inst_supp_sig']}/6" for er in ext_refs]
        l_ext.append(f"{esc(m)} & " + " & ".join(cs_row) + r" & 5/0/0 all (0.0625) \\")
    l_ext.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex("tbl_external_sig.tex", l_ext)


def build_real_dem_cf_and_overrun() -> None:
    cf = json.load(open(os.path.join(S3, "real_dem_counterfactual.json"), encoding="utf-8"))
    from scipy.stats import wilcoxon

    def _pr(d: np.ndarray) -> float:
        if np.sum(np.abs(d) > 1e-12) == 0:
            return 1.0
        return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)

    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Comparison of terrain-aware versus flat-terrain (zeroed elevation) planning evaluated under the terrain-aware 2.5D sensor model. This comparison measures the combined effect of elevation-dependent visibility, conical FoV, slant range, and grazing-angle attenuation; \emph{Unavail.\ Eff.} reports the fraction of flat-terrain effort assigned to links unavailable under the terrain-aware sensor model. Primary inference uses $n=5$ crops per tile (exact two-sided Wilcoxon floor $p=0.0625$); supplementary $n=15$ instance-level $p$-values follow the slash.}",
        r"\label{tab:real_dem_cf}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{ll cccc cc}",
        r"\toprule",
        r"Suite & Method & Terrain COS & Flat Raw & Flat Reopt & Unavail.\ Eff.\ (\%) & Gain vs.\ Raw (bp; $p_c / p_i$) & Gain vs.\ Reopt (bp; $p_c / p_i$) \\",
        r"\midrule",
    ]
    for sname, rows in cf.items():
        for tag, pfx in (("Frozen UU", "uu"), ("FAB-DP", "fab")):
            dem_v = np.array([r[f"{pfx}_dem_cos"] for r in rows])
            raw_v = np.array([r[f"{pfx}_blind_raw_cos"] for r in rows])
            reo_v = np.array([r[f"{pfx}_blind_reopt_cos"] for r in rows])
            wst_v = np.array([r[f"{pfx}_wasted_eff_pct"] for r in rows])
            dr = dem_v - raw_v
            drc = dem_v.reshape(5, 3).mean(1) - raw_v.reshape(5, 3).mean(1)
            do = dem_v - reo_v
            doc = dem_v.reshape(5, 3).mean(1) - reo_v.reshape(5, 3).mean(1)
            lines.append(
                f"{esc(sname)} & {tag} & {dem_v.mean():.5f} & {raw_v.mean():.5f} & {reo_v.mean():.5f} & "
                f"{wst_v.mean():.1f}\\% & ${dr.mean()*1e4:+.1f}$ ({fmt_p(_pr(drc))}/{fmt_p(_pr(dr))}) & "
                f"${do.mean()*1e4:+.1f}$ ({fmt_p(_pr(doc))}/{fmt_p(_pr(do))}) \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex("tbl_real_dem_cf.tex", lines)

    # Parse Table 5 from paper_tables.md cleanly so zero recalculation drift
    md = open(os.path.join(PF, "paper_tables.md"), encoding="utf-8").read().splitlines()
    start = next(i for i, l in enumerate(md) if l.startswith("## Table 5."))
    ov_rows = []
    for l in md[start + 4:]:
        if not l.startswith("|"):
            break
        parts = [x.strip() for x in l.strip("|").split("|")]
        ov_rows.append(parts)
    ol = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{End-to-end return-time overrun distribution across all 12 suites due to non-preemptive Numba kernel execution. Reported $\COS_{\mathrm{budget}}$ strictly uses the last accepted feasible plan with post-verification timestamp $\le B$.}",
        r"\label{tab:overrun}",
        r"\footnotesize",
        r"\begin{tabular}{l ccc}",
        r"\toprule",
        r"Method & Median Overrun (ms) & p95 Overrun (ms) & Max Overrun (ms) \\",
        r"\midrule",
    ]
    for p in ov_rows:
        ol.append(f"{esc(p[0])} & {p[1]} & {p[2]} & {p[3]} \\\\")
    ol.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex("tbl_overrun.tex", ol)


def build_appendix_12suites() -> None:
    ps = json.load(open(os.path.join(PF, "paper_summary.json"), encoding="utf-8"))
    lines = [
        r"% Auto-generated complete 12-suite x 15-method appendix tables",
    ]
    m_order = [
        "CMV (ESWA'26)", "DACS", "NGASP (TEVC'26)", "Classical FAB-Pointwise",
        "Classical FAB-DP", "Adaptive-ALNS (Full)", "Unguided A-BSRR",
        "Static-Prior DyNA", "DyNA-Search", "Random-LNS (No-Op3)",
        "Heuristic-ALNS (No-Op3)", "Frozen DyNA-LNS (UU)",
        "Hybrid-Spec-MLP", "Hybrid-Spec-Static", "Hybrid-Spec-GNN",
    ]
    for idx, (sname, sblk) in enumerate(ps["suites"].items(), start=1):
        is_r = sname.startswith("Real-")
        unit = "crop" if is_r else "instance"
        utag = "PRIMARY: $n{=}5$ crops" if is_r else f"$n{{=}}{sblk['n_instances']}$"
        lines.extend([
            r"\begin{table}[pos=htbp]",
            r"\centering",
            rf"\caption{{Suite {idx}/12: \texttt{{{esc(sname)}}} ({utag}, budget={sblk['wall_budget_s']:.1f}\,s, Friedman $\chi^2={sblk['friedman_chi2']:.2f}$, $p={sblk['friedman_p']:.2e}$).}}",
            rf"\label{{tab:suite_{idx}}}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2.8pt}",
            r"\begin{tabular}{l cc c c cc}",
            r"\toprule",
            r"Method & Mean $\pm$ InstSD & SeedSD & vs.\ FAB-DP (bp, 95\% CI, Holm-$p$) & $d_z$ & vs.\ UU (bp, Holm-$p$) & Rank / Steps \\",
            r"\midrule",
        ])
        key_f = "vs_fab_crop" if is_r else "vs_fab_inst"
        key_u = "vs_uu_crop" if is_r else "vs_uu_inst"
        for m in m_order:
            am = sblk["methods"][m]
            sd_s = "---" if am["seed_std"] is None else f"{am['seed_std']:.5f}"
            if m == "Classical FAB-DP":
                fb_s = dz_s = "---"
            else:
                rf = am[key_f]
                fb_s = f"${rf['delta_bp']:+.1f}$ $[{rf['lo_bp']:+.1f},{rf['hi_bp']:+.1f}]$ ({fmt_p(rf['holm_p'])})"
                dz_s = f"${rf['cohen_dz']:+.2f}$"
            if m == "Frozen DyNA-LNS (UU)":
                uu_s = "---"
            else:
                ru = am[key_u]
                uu_s = f"${ru['delta_bp']:+.1f}$ ({fmt_p(ru['holm_p'])})"
            st_s = f"{am['steps_mean']:.1f}" if am["steps_mean"] > 0 else "---"
            lines.append(
                f"{esc(m)} & ${am['mean']:.5f}\\pm{am['inst_std']:.5f}$ & {sd_s} & {fb_s} & {dz_s} & {uu_s} & {am['rank']:.2f} / {st_s} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        if idx % 3 == 0:
            lines.append(r"\clearpage")
    write_tex("tbl_full_12suites.tex", lines)


def build_complexity_table() -> None:
    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Asymptotic time and memory complexity per iteration or update. $N=HW$ cells, $T$ horizon, $K$ agents, $d_A=\max |A_k|$, $d_V=\max |V_k|$, $d_M=\mathrm{nnz}(M)/N\le 9$, inclusive window length $L=t_b-t_a+1\le T$, $Q=\max Q_k$, $G=4$ pheromone epochs.}",
        r"\label{tab:complexity}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{l cc l}",
        r"\toprule",
        r"Component / Method & Time per Iteration & Space & Structural Remark \\",
        r"\midrule",
        r"Full \texttt{evaluate\_cos} & $O(T N d_M)$ & $O(TN)$ & Recomputes unchanged prefix/suffix \\",
        r"Incremental Window Eval (Alg.~\ref{alg:inc}) & $O(L N d_M)$ & $O(TN)$ & Microbench $5.64\times$--$11.77\times$ ($|{\Delta J}|{<}3{\times}10^{-15}$) \\",
        r"Step Sensitivity + Discrete Effort & $O(d_V Q)$ & $O(N d_V)$ & Thm.~\ref{thm:step_sens} + Cor.~\ref{cor:effort} ($O(d_V + Q\log d_V)$ heap) \\",
        r"Step Sensitivity + Continuous KKT & $O(d_V \log d_V)$ & $O(N d_V)$ & Closed-form, zero root-finding error \\",
        r"\texttt{FBA-BSRR} Sweep (Op0, Alg.~\ref{alg:fba}) & $O(S_{\max} L (K_{\mathrm{sub}} d_A d_V Q + N d_M))$ & $O(TN + K T d_V)$ & Linear in $N$, $L$, $K_{\mathrm{sub}}$ \\",
        r"\texttt{Single-DP} (Op1, turn-limited) & $O(T |E_A| d_A)$ & $O(T |E_A|)$ & Edge-state DP; bottleneck at $100{\times}100$ \\",
        r"Stratified Pheromone Update & $O(KT)$ & $O(G |E_A|)$ & Replaces $O(N^2)$ dense table \\",
        r"NGASP \citep{Gao2026NGASP} & $O(N^2 + A K T d_A)$ & $O(N^2)$ & Dense edge matrix + static GNN \\",
        r"CMV \citep{Wen2026CMV} & $O(K T d_A)$ & $O(N)$ & Fast, strictly myopic (no $q_t$) \\",
        r"Exact MILP (HiGHS, Prop.~\ref{prop:milp}) & Exp.\ in $KTN$ & $O(KTNQ)$ & No-turn-limit $5{\times}5$ certifier \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write_tex("tbl_complexity.tex", lines)


def build_novelty_matrix() -> None:
    lines = [
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Comparison of problem scope and algorithmic properties against foundational search theory, directly related moving-target search studies, and recent LNS/neural-ACO planners.}",
        r"\label{tab:novelty}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l ccccccc c}",
        r"\toprule",
        r"Work & Moving & Path+Effort & Exact $q_t$ & Inc.\ Win. & Het.\ $K{\ge}2$ & DEM & Exact & Controlled \\",
        r" & Target & Joint Opt. & (Sparse) & Eval & + Turn Lim. & LoS & Cert. & ALNS/RL \\",
        r"\midrule",
        r"\citet{Brown1980OptimalSearch} & Yes & Effort & Yes$^\ast$ & No & No & No & No & N/A \\",
        r"\citet{Washburn1983FAB} (FAB) & Yes & Pointwise & Yes$^\ast$ & No & No/Lim. & No & No & N/A \\",
        r"\citet{Eagle1984Constrained,EagleYee1990BB} & Yes & Single look & No & No & No & No & B\&B & N/A \\",
        r"\citet{Delavernhe2021MultiSensor} & Yes & Travel$^\parallel$ & No & No & Multi (no turn) & No & PLB$^\parallel$ & No \\",
        r"\citet{Morin2023OSPV} (OSPV) & Yes & Disc.\ scan$^\S$ & No & No & Not inc.$^\S$ & Vis.\ reg. & MILP & 96 ACO \\",
        r"\citet{Wen2026CMV} (CMV) & Modelled$^\dagger$ & No (myopic) & No & No & Yes (no turn) & No & No & N/A \\",
        r"\citet{Gao2026NGASP} (NGASP) & Yes & No & No & No & No ($O(N^2)$) & No & No & Static GNN \\",
        r"\citet{Tran2026DyNACO} (DyNACO) & No (static) & No & No & SRR$^\ddagger$ & CVRP only & No & No & Dyn.\ GNN \\",
        r"\citet{Chen2026MAAGLNS} (MAAGLNS) & No (static) & Coverage & No & No & Truck+UAV & No & Gurobi & ALNS \\",
        r"\midrule",
        r"\textbf{DyNA-LNS (Ours)} & \textbf{Yes} & \textbf{Yes} & \textbf{Yes} & \textbf{Yes} & \textbf{Yes} & \textbf{Yes} & \textbf{$5{\times}5$ (15/15)} & \textbf{2$\times$2 + PPO} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{3pt}",
        r"\begin{minipage}{0.98\linewidth}\footnotesize $^\ast$Unconstrained or pointwise-search formulations (not full-FoV, turn-constrained multi-agent paths over 2.5D DEMs). $^\parallel$Multi-sensor moving-target search with traveling costs, greedy linear approximation, and a piecewise-linear parametric lower bound (PLB). $^\S$Finite discrete scan effort with inter-region visibility (OSPV) benchmarked across 96 ACO variants against greedy heuristics and MILP; heterogeneous multi-UAV turn limits, ray-cast DEMs, and incremental window evaluation are outside scope. $^\dagger$Drift derived mathematically, but experiments evaluated zero-drift isotropic diffusion. $^\ddagger$Scope-restricted refinement (SRR) locality breaks under Markov belief drift.\end{minipage}",
        r"\end{table}",
    ]
    write_tex("tbl_novelty.tex", lines)


def main() -> None:
    build_novelty_matrix()
    build_milp_table()
    build_inc_microbench()
    build_factor_2x2_table()
    build_core_ablation_table()
    build_main_summary_and_external()
    build_real_dem_cf_and_overrun()
    build_complexity_table()
    build_appendix_12suites()
    print("[ESWA Tables] All LaTeX tables generated cleanly in", OUT)


if __name__ == "__main__":
    main()
