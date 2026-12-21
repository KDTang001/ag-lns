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
    """Publication-scale (1:1 print width) mechanistic schematic of AG-LNS.

    Designed at 6.48 in width to embed at 1.00x in cas-sc (\\linewidth ~ 6.52 in),
    ensuring all printed text stays >= 7.5 pt and math subscripts >= 5.5 pt.
    """
    from matplotlib.patches import Arc, Circle, Ellipse, Polygon

    fig, ax = plt.subplots(figsize=(6.48, 4.66))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_xlim(0.0, 6.48)
    ax.set_ylim(0.0, 4.66)
    ax.axis("off")

    def _clean_arrow(x0: float, y0: float, x1: float, y1: float,
                     color: str = "#1d5b8e", lw: float = 1.5, ms: float = 11.0,
                     zorder: int = 5) -> None:
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=ms,
            color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=zorder,
        ))

    # =========================================================================
    # PANEL (a): Horizon Decomposition & Exact Incremental Window Evaluation
    # =========================================================================
    ax.text(
        0.06, 4.54,
        "(a) Horizon decomposition and exact incremental window evaluation",
        ha="left", va="center", fontsize=9.4, fontweight="bold", color="#102a43",
    )

    y_bot, y_top = 2.94, 4.36
    h_zone = y_top - y_bot

    # 1. Left zone: Unmodified prefix [0, t_a - 1]
    left_box = FancyBboxPatch(
        (0.06, y_bot), 1.50, h_zone,
        boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor="#edf4fb", edgecolor="#3b719f", linewidth=1.1, zorder=1,
    )
    ax.add_patch(left_box)
    ax.text(0.81, 4.18, "Unmodified prefix", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="#163a5f", zorder=3)
    ax.text(0.81, 3.96, r"$t \in \{0, \dots, t_a - 1\}$", ha="center", va="center",
            fontsize=8.0, color="#334e68", zorder=3)
    _clean_arrow(0.18, 3.63, 1.44, 3.63, color="#1d5b8e", lw=1.6, ms=11.0)
    ax.text(0.81, 3.43, r"Forward belief $b_t$", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#1d5b8e", zorder=3)
    ax.text(0.81, 3.12, "Cached left boundary", ha="center", va="center",
            fontsize=7.8, color="#486581", style="italic", zorder=3)

    # 2. Right zone: Unmodified suffix [t_b + 1, T - 1]
    right_box = FancyBboxPatch(
        (4.92, y_bot), 1.50, h_zone,
        boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor="#e8f6f3", edgecolor="#2b7a78", linewidth=1.1, zorder=1,
    )
    ax.add_patch(right_box)
    ax.text(5.67, 4.18, "Unmodified suffix", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="#134e4a", zorder=3)
    ax.text(5.67, 3.96, r"$t \in \{t_b + 1, \dots, T - 1\}$", ha="center", va="center",
            fontsize=8.0, color="#334e68", zorder=3)
    _clean_arrow(6.30, 3.63, 5.04, 3.63, color="#1b6b68", lw=1.6, ms=11.0)
    ax.text(5.67, 3.43, r"Backward adjoint $q_t$", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#1b6b68", zorder=3)
    ax.text(5.67, 3.12, "Cached right boundary", ha="center", va="center",
            fontsize=7.8, color="#486581", style="italic", zorder=3)

    # 3. Center zone: Selected modification window [t_a, t_b]
    win_box = FancyBboxPatch(
        (2.24, y_bot), 2.16, h_zone,
        boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor="#fff9ec", edgecolor="#c05621", linewidth=1.35,
        linestyle="--", zorder=2,
    )
    ax.add_patch(win_box)
    ax.text(3.32, 4.19, r"Selected window $[t_a, t_b]$", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#9c4221", zorder=4)

    # Interior sub-steps inside [t_a, t_b]
    sub1 = FancyBboxPatch(
        (2.33, 3.76), 1.98, 0.28,
        boxstyle="round,pad=0.015,rounding_size=0.04",
        facecolor="#ffffff", edgecolor="#d9a066", linewidth=0.85, zorder=3,
    )
    ax.add_patch(sub1)
    ax.text(3.32, 3.90, "Destroy & repair path / effort",
            ha="center", va="center", fontsize=8.0, color="#1f2933", zorder=4)

    sub2 = FancyBboxPatch(
        (2.33, 3.41), 1.98, 0.27,
        boxstyle="round,pad=0.015,rounding_size=0.04",
        facecolor="#ffffff", edgecolor="#d9a066", linewidth=0.85, zorder=3,
    )
    ax.add_patch(sub2)
    ax.text(3.32, 3.545, r"Interior sweep: $b_\tau \rightarrow$  and  $\leftarrow q_\tau$",
            ha="center", va="center", fontsize=8.0, color="#334e68", zorder=4)

    sub3 = FancyBboxPatch(
        (2.33, 3.02), 1.98, 0.30,
        boxstyle="round,pad=0.015,rounding_size=0.04",
        facecolor="#fde8d0", edgecolor="#c05621", linewidth=1.0, zorder=3,
    )
    ax.add_patch(sub3)
    ax.text(3.32, 3.17, r"Exact scoring $\Delta J$ on $[t_a, t_b]$",
            ha="center", va="center", fontsize=8.2, fontweight="bold",
            color="#9c4221", zorder=4)

    # Boundary pills cleanly placed in the gaps feeding into exact local scoring
    _clean_arrow(1.58, 3.17, 2.31, 3.17, color="#1d5b8e", lw=1.35, ms=9.5, zorder=4)
    ax.text(
        1.90, 3.46, r"$(b_{t_a}, J_{<t_a})$",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#163a5f",
        bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="#1d5b8e", lw=0.95),
        zorder=6,
    )
    ax.plot([1.90, 1.90], [3.18, 3.31], color="#1d5b8e", lw=0.9, zorder=4)

    _clean_arrow(4.90, 3.17, 4.33, 3.17, color="#1b6b68", lw=1.35, ms=9.5, zorder=4)
    ax.text(4.66, 3.46, r"$q_{t_b}$",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#134e4a",
            bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec="#1b6b68", lw=0.95),
            zorder=6)
    ax.plot([4.66, 4.66], [3.18, 3.31], color="#1b6b68", lw=0.9, zorder=4)

    # Time axis bar beneath the 3 zones (ticks + non-overlapping labels)
    y_axis = 2.76
    _clean_arrow(0.08, y_axis, 6.40, y_axis, color="#486581", lw=1.0, ms=9.0, zorder=3)
    for tx, tlbl, col in [
        (0.14, r"$t=0$", "#334e68"),
        (2.24, r"$t_a$", "#163a5f"),
        (4.40, r"$t_b$", "#134e4a"),
        (6.16, r"$T-1$", "#334e68"),
    ]:
        ax.plot([tx, tx], [y_axis - 0.045, y_axis + 0.045], color=col, lw=1.1, zorder=4)
        ax.text(tx, y_axis - 0.125, tlbl, ha="center", va="center",
                fontsize=8.0, color=col, fontweight="bold" if tx in (2.24, 4.40) else "normal")
    ax.text(
        3.32, 2.48,
        "Exterior horizon segments stay fixed; no full-horizon recomputation during scoring",
        ha="center", va="center", fontsize=8.0, color="#486581", style="italic",
    )

    # Subtle divider between Panel (a) and Panel (b)
    ax.plot([0.06, 6.42], [2.36, 2.36], color="#cbd5e1", lw=0.8, zorder=1)

    # =========================================================================
    # PANEL (b): Spatial Multi-UAV Trajectory Repair Before & After Update
    # =========================================================================
    ax.text(
        0.06, 2.23,
        "(b) Multi-UAV trajectory repair before and after window update",
        ha="left", va="center", fontsize=9.4, fontweight="bold", color="#102a43",
    )

    def _draw_spatial_map(x0: float, y0: float, w: float, h: float, title: str, repaired: bool) -> None:
        # Map frame
        frame = FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.015,rounding_size=0.05",
            facecolor="#f9fbfd", edgecolor="#9fb3c8", linewidth=1.0, zorder=1,
        )
        ax.add_patch(frame)
        ax.text(x0 + w / 2, y0 + h + 0.115, title, ha="center", va="center",
                fontsize=8.4, fontweight="bold", color="#102a43")

        # Subtle grid lines
        for gx in np.linspace(x0 + 0.35, x0 + w - 0.35, 5):
            ax.plot([gx, gx], [y0 + 0.02, y0 + h - 0.02], color="#e2e8f0", lw=0.55, zorder=1)
        for gy in np.linspace(y0 + 0.28, y0 + h - 0.28, 4):
            ax.plot([x0 + 0.02, x0 + w - 0.02], [gy, gy], color="#e2e8f0", lw=0.55, zorder=1)

        # 2.5D terrain ridge contours + LoS occlusion shadow (upper-left ridge)
        rx, ry = x0 + 0.72, y0 + 1.06
        for rw, rh, al in [(0.74, 0.44, 0.35), (0.52, 0.30, 0.50), (0.30, 0.17, 0.65)]:
            el = Ellipse((rx, ry), rw, rh, angle=-18, facecolor="#d6d3cd",
                         edgecolor="#8d877c", lw=0.7, alpha=al, zorder=2)
            ax.add_patch(el)
        shadow = Polygon(
            [(rx + 0.10, ry - 0.08), (rx + 0.52, ry - 0.28),
             (rx + 0.32, ry - 0.42), (rx - 0.06, ry - 0.18)],
            closed=True, facecolor="#94a3b8", edgecolor="#64748b",
            lw=0.6, linestyle=":", alpha=0.35, zorder=2,
        )
        ax.add_patch(shadow)
        ax.text(rx, ry, "Ridge", ha="center", va="center", fontsize=7.9,
                color="#4a463f", fontweight="bold", zorder=3)

        # High adjoint-value target hotspot (lower-right unoccluded valley)
        hx, hy = x0 + 1.72, y0 + 0.54
        for rad_h, al_h in [(0.44, 0.14), (0.30, 0.24), (0.17, 0.38)]:
            ax.add_patch(Circle((hx, hy), rad_h, facecolor="#f59e0b",
                                edgecolor="none", alpha=al_h, zorder=2))
        ax.text(hx + 0.02, hy - 0.36, r"High $b_t \odot q_t$", ha="center", va="center",
                fontsize=7.9, color="#9c4221", fontweight="bold", zorder=4)

        # UAV 2 (other UAV, fixed path across upper-right)
        u2_x = x0 + np.array([0.36, 0.92, 1.48, 2.02, 2.46])
        u2_y = y0 + np.array([1.36, 1.24, 1.12, 1.18, 1.34])
        ax.plot(u2_x, u2_y, color="#1d5b8e", lw=1.65, zorder=4)
        ax.scatter(u2_x[1:-1], u2_y[1:-1], s=14, color="#1d5b8e", zorder=5)
        for fx, fy in [(u2_x[2], u2_y[2]), (u2_x[3], u2_y[3])]:
            ax.add_patch(Circle((fx, fy), 0.25, facecolor="#3b82f6",
                                edgecolor="#1d5b8e", lw=0.65, ls=":", alpha=0.14, zorder=3))
        ax.text(x0 + 2.26, y0 + 1.39, "UAV 2", ha="center", va="center",
                fontsize=8.0, fontweight="bold", color="#1d5b8e", zorder=6)

        # UAV 1 fixed exterior segments
        p_pre_x = x0 + np.array([0.20, 0.52, 0.86])
        p_pre_y = y0 + np.array([0.26, 0.38, 0.56])
        p_post_x = x0 + np.array([2.10, 2.38, 2.54])
        p_post_y = y0 + np.array([0.84, 0.96, 1.12])
        ax.plot(p_pre_x, p_pre_y, color="#1f2933", lw=1.8, zorder=5)
        ax.plot(p_post_x, p_post_y, color="#1f2933", lw=1.8, zorder=5)
        ax.text(x0 + 0.36, y0 + 0.14, "UAV 1", ha="center", va="center",
                fontsize=8.0, fontweight="bold", color="#1f2933", zorder=6)

        # Original (destroyed) window segment [t_a, t_b]
        p_old_x = x0 + np.array([0.86, 1.18, 1.54, 1.84, 2.10])
        p_old_y = y0 + np.array([0.56, 0.80, 0.98, 0.96, 0.84])

        if not repaired:
            ax.plot(p_old_x, p_old_y, color="#64748b", lw=1.7, ls="--", zorder=5)
            ax.scatter(p_old_x[1:-1], p_old_y[1:-1], s=18, facecolors="white",
                       edgecolors="#64748b", lw=1.1, zorder=6)
            ax.text(x0 + 1.48, y0 + 0.78, "Destroyed", ha="center", va="center",
                    fontsize=7.9, color="#475569", style="italic",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82),
                    zorder=6)
        else:
            ax.plot(p_old_x, p_old_y, color="#94a3b8", lw=1.2, ls="--", alpha=0.55, zorder=4)
            p_new_x = x0 + np.array([0.86, 1.24, 1.66, 1.94, 2.10])
            p_new_y = y0 + np.array([0.56, 0.49, 0.55, 0.67, 0.84])
            ax.plot(p_new_x, p_new_y, color="#c0392b", lw=2.0, zorder=6)
            ax.scatter(p_new_x[1:-1], p_new_y[1:-1], s=18, color="#c0392b", zorder=7)
            ax.add_patch(Circle((p_new_x[2], p_new_y[2]), 0.25, facecolor="#ef4444",
                                edgecolor="#c0392b", lw=0.7, ls=":", alpha=0.16, zorder=3))
            # Heading turn angle bound illustration at p_new[2]
            ax.plot([p_new_x[1], p_new_x[2] + 0.28], [p_new_y[1], p_new_y[2] + 0.04],
                    color="#c0392b", lw=0.85, ls=":", alpha=0.85, zorder=6)
            arc = Arc((p_new_x[2], p_new_y[2]), 0.30, 0.30, angle=0,
                      theta1=8, theta2=25, color="#c0392b", lw=1.15, zorder=7)
            ax.add_patch(arc)
            ax.text(p_new_x[2] - 0.04, p_new_y[2] + 0.30, r"$\theta \leq \theta_{\max}$",
                    ha="center", va="center", fontsize=8.0, color="#c0392b",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82),
                    zorder=7)

        # Fixed boundary anchors p_{1,t_a} and p_{1,t_b}
        ax.scatter([p_pre_x[-1], p_post_x[0]], [p_pre_y[-1], p_post_y[0]],
                   s=28, color="#102a43", edgecolor="white", lw=0.8, zorder=8)
        ax.text(p_pre_x[-1] - 0.16, p_pre_y[-1] + 0.15, r"$p_{1,t_a}$",
                ha="center", va="center", fontsize=8.1, fontweight="bold",
                color="#102a43",
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82),
                zorder=8)
        ax.text(p_post_x[0] + 0.26, p_post_y[0] - 0.15, r"$p_{1,t_b}$",
                ha="center", va="center", fontsize=8.1, fontweight="bold",
                color="#102a43",
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82),
                zorder=8)

    _draw_spatial_map(0.06, 0.38, 2.64, 1.54, r"Before repair (incumbent plan)", repaired=False)
    _draw_spatial_map(3.78, 0.38, 2.64, 1.54, r"After repair (updated $[t_a, t_b]$)", repaired=True)

    # Center bridge arrow between before/after maps
    _clean_arrow(2.82, 1.15, 3.66, 1.15, color="#c05621", lw=2.0, ms=13.5, zorder=6)
    ax.text(3.24, 1.44, "Adjoint-guided\nrepair", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#102a43", linespacing=1.18)
    ax.text(3.24, 0.91, r"Exact $\Delta J$", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#9c4221")

    # Compact bottom legend bar with clean spacing (all >= 8.0 pt)
    y_leg = 0.14
    leg_items = [
        (0.08, "line", "#1f2933", "-", "Fixed segments"),
        (1.48, "line", "#64748b", "--", "Destroyed window"),
        (3.04, "line", "#c0392b", "-", "Repaired path"),
        (4.28, "line", "#1d5b8e", "-", "Other UAV"),
        (5.32, "patch", "#94a3b8", ":", "LoS shadow"),
    ]
    for lx, kind, col, ls, txt in leg_items:
        if kind == "line":
            ax.plot([lx, lx + 0.22], [y_leg, y_leg], color=col, lw=1.8, ls=ls, zorder=4)
        else:
            ax.add_patch(FancyBboxPatch(
                (lx, y_leg - 0.05), 0.20, 0.10,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                facecolor=col, edgecolor="#64748b", lw=0.6, ls=ls, alpha=0.40, zorder=4,
            ))
        ax.text(lx + 0.27, y_leg, txt, ha="left", va="center", fontsize=8.0, color="#334e68")

    fig.savefig(os.path.join(OUT, "fig0_framework_schematic.pdf"))
    fig.savefig(os.path.join(OUT, "fig0_framework_schematic.png"), dpi=240)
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
