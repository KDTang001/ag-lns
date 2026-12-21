"""Generate publication-grade Round-1 ESWA figures inside `paper_eswa/figures/`.

Reads strictly from FROZEN data in `runs/paper_final/` (zero new experiments,
zero mutation of `runs/paper_final/`). Produces:
  - fig0_framework_schematic.pdf  (overall AG-LNS architecture schematic)
  - fig1_anytime_curves.pdf       (larger print-legible fonts)
  - fig2_paired_forest.pdf        (larger print-legible fonts, clear panel titles)
  - fig3_component_ablation.pdf   (larger fonts, crop-level/microbench clarity)
  - fig4_real_dem_occlusion.pdf   (accurate flat-terrain vs terrain-aware wording)
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv

if __package__:
    from ._result_labels import load_results
else:
    from _result_labels import load_results

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PF = os.path.join(ROOT, "runs", "paper_final")
S12 = os.path.join(PF, "stage1_2")
S3 = os.path.join(PF, "stage3")
OUT = os.path.join(ROOT, "paper_eswa", "figures")
os.makedirs(OUT, exist_ok=True)

# Sized so when included at 0.98\linewidth (~6.35 in) in cas-sc, text stays ~7.5-10 pt
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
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


def _box(ax, x, y, w, h, title, body, fc="#eef4fb", ec="#2b5b84", lw=1.4,
         title_color="#102a43", tfs=8.8, bfs=7.3, title_h=0.34, pad=0.04, align="center"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.09",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if body:
        ax.text(
            x + w / 2, y + h - title_h * 0.56, title,
            ha="center", va="center", fontsize=tfs, fontweight="bold",
            color=title_color, zorder=4,
        )
        # Subtle divider
        ax.plot([x + 0.08, x + w - 0.08], [y + h - title_h, y + h - title_h],
                color=ec, lw=0.65, alpha=0.45, zorder=4)
        ax.text(
            x + (w / 2 if align == "center" else 0.14),
            y + (h - title_h) / 2, body,
            ha=align, va="center", fontsize=bfs, color="#1f2933",
            linespacing=1.28, zorder=4,
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=tfs, fontweight="bold",
            color=title_color, linespacing=1.25, zorder=4,
        )


def _arrow(ax, x0, y0, x1, y1, color="#334e68", lw=1.35, ls="-", rad=0.0,
           label=None, lx=None, ly=None, lfs=6.8):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2, zorder=5,
    )
    ax.add_patch(arr)
    if label is not None:
        tx = (x0 + x1) / 2 if lx is None else lx
        ty = (y0 + y1) / 2 if ly is None else ly
        ax.text(
            tx, ty, label, ha="center", va="center", fontsize=lfs,
            color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
            zorder=6,
        )


def build_fig0_schematic() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.1))
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 5.1)
    ax.axis("off")

    # Background group container for the anytime main loop
    loop_bg = FancyBboxPatch(
        (2.42, 0.78), 6.18, 3.66,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor="#f7f9fc", edgecolor="#627d98", linewidth=1.2,
        linestyle="--", zorder=1,
    )
    ax.add_patch(loop_bg)
    ax.text(
        5.51, 4.30,
        "Anytime LNS Main Loop  (while clock() < t0 + B; non-preemptive kernels)",
        ha="center", va="center", fontsize=7.9, fontweight="bold",
        color="#243b53", zorder=2,
    )

    # Top title strip
    ax.text(
        5.3, 4.82,
        "AG-LNS Framework: Exact Sparse Adjoint Evaluation and Turn-Constrained Multi-Neighborhood Search",
        ha="center", va="center", fontsize=10.4, fontweight="bold", color="#102a43",
    )

    # Column 1: Inputs & Warmstart
    _box(
        ax, 0.14, 2.74, 2.08, 1.56,
        "1. Sparse 2.5D Instance",
        "• Markov drift M (nnz ≤ 9N)\n"
        "• DEM zT, 3D ray-cast LoS,\n"
        "  FoV, slant range & angle\n"
        "• Edge-state graph G_turn\n"
        "  d_max(e) & R_dep (Prop. 3)",
        fc="#e8f1fa", ec="#2b5b84", tfs=7.9, align="left", bfs=6.6,
    )
    _box(
        ax, 0.14, 0.88, 2.08, 1.48,
        "2. 1-Sweep DP Warmstart",
        "• Adjoint-guided DP init\n"
        "• Cap: accept_dl = t0+0.15B\n"
        "• Init survival S, beliefs b,\n"
        "  adjoints q, prefix pref[t]\n"
        "• Init pheromone τ (4 epochs)",
        fc="#e6f4ea", ec="#2e7d32", tfs=7.8, align="left", bfs=6.5,
    )

    # Inside Main Loop - Row top: Candidate Windows & Outer Selector
    _box(
        ax, 2.66, 3.06, 2.48, 1.00,
        "3. Candidate Windows C",
        "6 scale-invariant tiers (L_w = 12):\n"
        "hotspot, tail, full, pair, escape;\n"
        "cached by plan version",
        fc="#ffffff", ec="#486581", tfs=8.3, bfs=6.9, title_h=0.30,
    )
    _box(
        ax, 5.42, 3.06, 2.94, 1.00,
        "4. Outer Selection Policy",
        "Canonical: UU (uniform, Op3 off)\n"
        "Controls: Random-LNS, Heuristic/Adaptive-\n"
        "ALNS, Hybrid-PPO (MLP / Static / Dyn. GNN)",
        fc="#fff8e1", ec="#b7791f", tfs=8.3, bfs=6.8, title_h=0.30,
    )

    # Inside Main Loop - Middle: Operators
    _box(
        ax, 2.66, 1.98, 1.78, 0.82,
        "Op0: Local-FBA",
        "Strip k in [ta, tb], RetreatQ,\n"
        "turn-safe bridge + FBA-BSRR\n"
        "(Alg. 1–2; 2–3 trials)",
        fc="#e3f2fd", ec="#1565c0", tfs=8.0, bfs=6.5, title_h=0.27,
    )
    _box(
        ax, 4.62, 1.98, 1.78, 0.82,
        "Op1: Single-DP",
        "Full-horizon edge-state\n"
        "adjoint DP + 1–2 FBA-BSRR\n"
        "polish sweeps",
        fc="#e3f2fd", ec="#1565c0", tfs=8.0, bfs=6.5, title_h=0.27,
    )
    _box(
        ax, 6.58, 1.98, 1.78, 0.82,
        "Op2: Coupled-Pair*",
        "Strip both & zero efforts,\n"
        "random order DP/bridge +\n"
        "joint FBA-BSRR (*optional)",
        fc="#f3e5f5", ec="#6a1b9a", tfs=8.0, bfs=6.5, title_h=0.27,
    )

    # Inside Main Loop - Bottom: Incremental Eval & Acceptance
    _box(
        ax, 2.66, 0.94, 2.74, 0.78,
        "5. Exact Local Engine (Cloned)",
        "Thm. 1 sensitivity O(|Vk|) + Cor. 1 effort\n"
        "EvalWindow O(L N d_M), RetreatQ (|ΔJ|<3e-15)",
        fc="#e0f7fa", ec="#00695c", tfs=7.5, bfs=6.1, title_h=0.26,
    )
    _box(
        ax, 5.66, 0.94, 2.70, 0.78,
        "6. In-Loop Accept & Commit",
        "Check path turns (if θ_max active), then\n"
        "t_chk ≤ t0 + B → CommitWindow & τ update",
        fc="#fdecea", ec="#b71c1c", tfs=7.5, bfs=6.1, title_h=0.26,
    )

    # Right Column: Post-Solve Audit & Outputs
    _box(
        ax, 8.86, 2.48, 1.62, 1.38,
        "7. Post-Solve Audit",
        "Full checker runs\n"
        "after return:\n"
        "• bounds & obstacles\n"
        "• adjacency & θ_max\n"
        "• effort budgets Qk",
        fc="#ede7f6", ec="#4527a0", tfs=7.8, bfs=6.5, title_h=0.30,
        align="left",
    )
    _box(
        ax, 8.86, 0.94, 1.62, 1.18,
        "8. Reported Metrics",
        "• Strict COS_budget\n"
        "  (accepted ≤ t0 + B)\n"
        "• Returned latency\n"
        "  & overrun tail\n"
        "• 100% feasible",
        fc="#f1f5f9", ec="#334e68", tfs=7.8, bfs=6.5, title_h=0.30,
        align="left",
    )

    # Arrows
    _arrow(ax, 1.17, 2.74, 1.17, 2.38)
    _arrow(ax, 2.18, 1.62, 2.66, 3.30, rad=-0.08, label="init\nstate", lx=2.34, ly=2.55, lfs=6.2)
    _arrow(ax, 5.14, 3.56, 5.42, 3.56)
    # Selector to operators
    _arrow(ax, 6.20, 3.06, 3.55, 2.82, rad=0.05)
    _arrow(ax, 6.60, 3.06, 5.51, 2.82)
    _arrow(ax, 7.25, 3.06, 7.47, 2.82)
    # Operators to Exact Local Engine
    _arrow(ax, 3.55, 1.98, 3.80, 1.74)
    _arrow(ax, 5.51, 1.98, 4.35, 1.74)
    _arrow(ax, 7.47, 1.98, 4.95, 1.74, rad=-0.04)
    # Local Engine to Accept
    _arrow(ax, 5.40, 1.33, 5.66, 1.33)
    # Clean orthogonal feedback path underneath back to C
    ax.plot([7.01, 7.01, 2.52, 2.52], [0.94, 0.56, 0.56, 3.56],
            color="#486581", lw=1.15, ls="--", zorder=2)
    _arrow(ax, 2.52, 3.56, 2.66, 3.56, color="#486581", lw=1.15, ls="--")
    ax.text(
        4.78, 0.44,
        "Next macro-step (updated incumbent plan, refreshed (b, q, pref), updated time EMA & pheromone τ; Op3 disabled in canonical UU)",
        ha="center", va="center", fontsize=6.9, color="#334e68", style="italic",
    )

    # Exit loop to post-solve audit
    _arrow(ax, 8.36, 1.50, 8.86, 3.00, color="#4527a0", lw=1.35, rad=-0.05,
           label="deadline\nreturn", lx=8.62, ly=2.30, lfs=5.9)
    _arrow(ax, 9.67, 2.48, 9.67, 2.14, color="#334e68", lw=1.35)

    # Subtle bottom footnote clarifying Op2 & deadline
    ax.text(
        5.3, 0.14,
        "*Op2 achieves 0/5 Holm-significant standalone ablation results (scene-dependent extension).  "
        "Full trajectory + effort verification runs post-solve (Step 7), separate from in-loop turn check (Step 6).",
        ha="center", va="center", fontsize=6.7, color="#52606d",
    )

    fig.savefig(os.path.join(OUT, "fig0_framework_schematic.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT, "fig0_framework_schematic.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote fig0_framework_schematic")


def _load_stage3_anytime():
    import glob
    data = {s: {} for s in ALL_FINAL_SUITES}
    for fp in sorted(glob.glob(os.path.join(S3, "final_nn_*.json"))):
        d = load_results(open(fp, encoding="utf-8"))
        for sn, blk in d["suites"].items():
            if sn in data:
                data[sn].setdefault(d["method"], []).append(blk)
    for fp in sorted(glob.glob(os.path.join(S3, "final_legacy_*.json"))):
        d = load_results(open(fp, encoding="utf-8"))
        for _, sdict in sorted(d["seeds"].items()):
            for sn, blk in sdict.items():
                if sn in data:
                    data[sn].setdefault(d["method"], []).append(blk)
    for fp in sorted(glob.glob(os.path.join(S3, "final_hybrid_s*.json"))):
        d = load_results(open(fp, encoding="utf-8"))
        for m, sdict in d["methods"].items():
            for sn, blk in sdict.items():
                if sn in data:
                    data[sn].setdefault(m, []).append(blk)
    return data


def build_fig1_anytime() -> None:
    s3 = _load_stage3_anytime()
    f1_suites = ["Vortex25_2s", "DEM25_2s", "Smooth64_5s", "Real-A_4s", "Real-B_4s", "ZeroShot_100x100_8s"]
    f1_methods = [
        ("AG-LNS (UU)", "AG-LNS (UU)", "#1f77b4", "-", 2.2),
        ("Classical FAB-DP", "Classical FAB-DP", "#d62728", "--", 1.9),
        ("Adaptive-ALNS (Full)", "Adaptive-ALNS", "#2ca02c", "-.", 1.6),
        ("Hybrid-Spec-GNN", "Hybrid-Spec-GNN", "#9467bd", ":", 1.9),
        ("NGASP (TEVC'26)", "NGASP", "#8c564b", "--", 1.3),
        ("CMV (ESWA'26)", "CMV", "#7f7f7f", ":", 1.3),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4), constrained_layout=True)
    for ax, sn in zip(axes.ravel(), f1_suites):
        first_m = next(iter(s3[sn]))
        b_s = float(s3[sn][first_m][0]["wall_budget_s"])
        fracs = np.array(s3[sn][first_m][0]["anytime_fracs"], dtype=np.float64)
        for m, lbl, col, ls, lw in f1_methods:
            if m not in s3[sn]:
                continue
            curves = [r["anytime_curve"] for blk in s3[sn][m] for r in blk["records"]]
            ys = np.asarray(curves, dtype=np.float64).mean(axis=0)
            ax.plot(fracs * b_s, ys, label=lbl, color=col, linestyle=ls, linewidth=lw)
        ax.set_title(sn.replace("_", " "), fontweight="bold")
        ax.set_xlabel("Wall-clock time (s)")
        ax.set_ylabel("Mean COS")
        ax.grid(alpha=0.28)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=True, fontsize=8.5)
    fig.savefig(os.path.join(OUT, "fig1_anytime_curves.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT, "fig1_anytime_curves.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote fig1_anytime_curves")


def build_fig2_forest() -> None:
    rows_c = list(csv.DictReader(open(os.path.join(PF, "paired_contrasts.csv"), encoding="utf-8-sig")))
    ps = load_results(open(os.path.join(PF, "paper_summary.json"), encoding="utf-8"))
    present_s = [s for s in ALL_FINAL_SUITES if s in ps["suites"]]
    y_pos = np.arange(len(present_s))[::-1]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.4, 5.4), sharey=True, constrained_layout=True)
    for yi, sn in zip(y_pos, present_s):
        unit = "crop" if sn.startswith("Real-") else "instance"
        ra = [r for r in rows_c if r["suite"] == sn and r["unit"] == unit and r["reference"] == "Classical FAB-DP" and r["method"] == "AG-LNS (UU)"]
        if ra:
            r = ra[0]
            d, lo, hi = float(r["delta_bp"]), float(r["lo_bp"]), float(r["hi_bp"])
            col = "#1f77b4" if d >= 0 else "#d62728"
            axL.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=3.5, lw=1.8, markersize=5.8)
            # Mark Holm < 0.05 with crisp star
            if float(r["holm_p"]) < 0.05:
                axL.text(hi + 4.5, yi, "*", va="center", ha="left", fontsize=11.5, color=col, fontweight="bold")
        for off, hm, lbl, col, mk in (
            (0.22, "Hybrid-Spec-MLP", "Hybrid-Spec-MLP", "#2ca02c", "s"),
            (0.00, "Hybrid-Spec-Static", "Hybrid-Spec-Static", "#ff7f0e", "^"),
            (-0.22, "Hybrid-Spec-GNN", "Hybrid-Spec-GNN", "#9467bd", "D"),
        ):
            rb = [r for r in rows_c if r["suite"] == sn and r["unit"] == unit and r["reference"] == "AG-LNS (UU)" and r["method"] == hm]
            if rb:
                r = rb[0]
                d, lo, hi = float(r["delta_bp"]), float(r["lo_bp"]), float(r["hi_bp"])
                axR.errorbar(d, yi + off, xerr=[[d - lo], [hi - d]], fmt=mk, color=col, capsize=2.8, lw=1.35, markersize=5.0, label=(lbl if yi == y_pos[0] else None))
    axL.axvline(0, color="k", lw=1.0, ls="--")
    axR.axvline(0, color="k", lw=1.0, ls="--")
    axL.set_yticks(y_pos)
    axL.set_yticklabels([
        (s.replace("_", " ") + " (5 crops)") if s.startswith("Real-") else s.replace("_", " ")
        for s in present_s
    ], fontsize=9.2)
    axL.set_xlabel("ΔCOS (bp) = UU − Classical FAB-DP\n(* Holm p < 0.05)", fontsize=9.5)
    axR.set_xlabel("ΔCOS (bp) = Hybrid − UU\n(no Holm p < 0.05 wins)", fontsize=9.5)
    axL.set_title("A. AG-LNS (UU) vs. Classical FAB-DP", fontweight="bold", fontsize=10.3)
    axR.set_title("B. Learned Hybrid Controllers vs. UU", fontweight="bold", fontsize=10.3)
    axR.legend(loc="lower left", frameon=True, fontsize=8.4)
    axL.grid(alpha=0.28, axis="x")
    axR.grid(alpha=0.28, axis="x")
    axL.set_xlim(-145, 168)
    fig.savefig(os.path.join(OUT, "fig2_paired_forest.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT, "fig2_paired_forest.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote fig2_paired_forest")


def build_fig3_ablation() -> None:
    csum = load_results(open(os.path.join(S12, "core_ablation_summary.json"), encoding="utf-8"))
    rcrop = load_results(open(os.path.join(S12, "core_ablation_real_crop.json"), encoding="utf-8"))
    c_suites = ["Vortex25_2s", "DEM25_2s", "Smooth64_5s", "Real-A_2s", "Real-C_2s"]
    c_labels = ["Vortex25\n(n=20)", "DEM25\n(n=20)", "Smooth64\n(n=12)", "Real-A\n(5 crops)", "Real-C\n(5 crops)"]
    c_vars = ["w/o Op0", "w/o Op1", "w/o Op2", "with Op3", "Single-DP Only", "w/o Adjoint Guidance", "w/o Incremental Eval", "Classical FAB-DP"]
    v_labels = ["w/o Op0", "w/o Op1", "w/o Op2†", "with Op3", "Single-DP Only", "w/o Adjoint", "w/o Inc. Eval", "Classical FAB-DP"]

    mat = np.zeros((len(c_vars), len(c_suites)))
    sig_mark = np.zeros((len(c_vars), len(c_suites)), dtype=bool)
    for vi, vm in enumerate(c_vars):
        for si, sn in enumerate(c_suites):
            if sn.startswith("Real-"):
                mat[vi, si] = rcrop[sn][vm]["bp"]
                sig_mark[vi, si] = (rcrop[sn][vm]["holm_p"] < 0.05)
            else:
                r = csum["suites"][sn]["methods"][vm]["vs_full"]
                mat[vi, si] = r["delta_bp"]
                sig_mark[vi, si] = (r["holm_p"] < 0.05)

    fig, (axH, axB) = plt.subplots(1, 2, figsize=(10.6, 4.7), gridspec_kw={"width_ratios": [1.52, 1.0]}, constrained_layout=True)
    norm = TwoSlopeNorm(vmin=-200, vcenter=0, vmax=50)
    im = axH.imshow(np.clip(mat, -200, 50), cmap="RdBu", norm=norm, aspect="auto")
    for vi in range(len(c_vars)):
        for si in range(len(c_suites)):
            v = mat[vi, si]
            txt_col = "white" if (v <= -120 or v >= 35) else "black"
            lbl = f"{v:+.1f}" + ("*" if sig_mark[vi, si] else "")
            axH.text(si, vi, lbl, ha="center", va="center", color=txt_col, fontsize=8.8, fontweight=("bold" if sig_mark[vi, si] else "normal"))
    axH.set_xticks(range(len(c_suites)))
    axH.set_xticklabels(c_labels, fontsize=8.8)
    axH.set_yticks(range(len(c_vars)))
    axH.set_yticklabels(v_labels, fontsize=9.2)
    axH.set_title("A. Core Ablation: ΔCOS (bp) vs. Full UU (* Holm p < 0.05)", fontweight="bold", fontsize=9.8)
    cbar = fig.colorbar(im, ax=axH, fraction=0.048, pad=0.03)
    cbar.set_label("ΔCOS (bp, clipped [-200, +50])", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.3)

    mb = load_results(open(os.path.join(S12, "inc_microbench.json"), encoding="utf-8"))
    xs = np.arange(len(mb))
    b1 = axB.bar(xs - 0.19, [r["eval_speedup"] for r in mb], width=0.36, label="Isolated Window Eval", color="#1f77b4")
    b2 = axB.bar(xs + 0.19, [r["op0_speedup"] for r in mb], width=0.36, label="Complete Op0 Call", color="#ff7f0e")
    for rect in b1:
        axB.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.2, f"{rect.get_height():.2f}×", ha="center", va="bottom", fontsize=7.6, color="#1f4e79")
    for rect in b2:
        axB.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.2, f"{rect.get_height():.2f}×", ha="center", va="bottom", fontsize=7.6, color="#a04c00")
    axB.set_xticks(xs)
    axB.set_xticklabels([r["config"].split("_")[0] for r in mb], fontsize=8.8)
    axB.set_ylabel("Speedup (×)", fontsize=9.3)
    axB.set_ylim(0, 13.7)
    axB.set_title("B. Evaluation Microbenchmark (|ΔJ| < 3e−15)", fontweight="bold", fontsize=9.8)
    axB.legend(frameon=True, fontsize=8.3, loc="upper right")
    axB.grid(alpha=0.28, axis="y")
    fig.savefig(os.path.join(OUT, "fig3_component_ablation.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT, "fig3_component_ablation.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote fig3_component_ablation")


def build_fig4_real_dem() -> None:
    tp = os.path.join(S3, "real_dem_trajs.npz")
    tb = np.load(tp)
    colors = ["#00e5ff", "#ffea00", "#ff3d00", "#76ff03"]
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 9.8), constrained_layout=True)
    for ri, grp in enumerate(("Real-A", "Real-B", "Real-C")):
        elev = tb[f"{grp}_elev"]
        occl = tb[f"{grp}_occl_pct"]
        meta = tb[f"{grp}_meta"]
        panels = [
            ("Terrain-Aware UU", tb[f"{grp}_uu_dem_paths"], f"COS={meta[0]:.4f}"),
            ("Flat-Terrain UU (Eval on Terrain)", tb[f"{grp}_uu_flt_paths"], f"raw={meta[1]:.4f}, unavail.={meta[3]:.1f}%"),
            ("Classical FAB-DP", tb[f"{grp}_fab_paths"], f"COS={meta[4]:.4f}"),
        ]
        for ci, (ttl, paths, sub) in enumerate(panels):
            ax = axes[ri, ci]
            ax.imshow(elev, cmap="terrain", origin="upper", alpha=0.88)
            ax.contour(occl, levels=[40, 70], colors=["#222222"], linewidths=0.55, alpha=0.58)
            for k in range(paths.shape[0]):
                rr = paths[k] // int(meta[7])
                cc = paths[k] % int(meta[7])
                ax.plot(cc, rr, color=colors[k % len(colors)], lw=1.7, alpha=0.94)
                ax.scatter(cc[0], rr[0], color=colors[k % len(colors)], s=24, marker="o", edgecolors="k", linewidths=0.55)
                ax.scatter(cc[-1], rr[-1], color=colors[k % len(colors)], s=28, marker="*", edgecolors="k", linewidths=0.45)
            ax.set_title(f"{grp}: {ttl}\n{sub}", fontsize=9.0, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.savefig(os.path.join(OUT, "fig4_real_dem_occlusion.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT, "fig4_real_dem_occlusion.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote fig4_real_dem_occlusion")


def main() -> None:
    build_fig0_schematic()
    build_fig1_anytime()
    build_fig2_forest()
    build_fig3_ablation()
    build_fig4_real_dem()
    print("[R1 Figures] Done in", OUT)


if __name__ == "__main__":
    main()
