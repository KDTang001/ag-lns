"""Generate redesigned publication-grade Fig. 1 for DyNA-LNS (ESWA manuscript).

Visual design synthesizes:
  - Single-canvas spatial overlay of incumbent vs. repaired trajectory with
    discrete waypoints and heading directions (inspired by RACER Fig. 9 & LRAE Fig. 2);
  - Authentic Mapzen/SRTM 30 m DEM elevation contours, 3D LoS-occluded sensor FOVs,
    and strictly turn-feasible discrete trajectories from `Real-A` (crop 1, scenario 0,
    Grand Canyon, K=3, T=28, theta_max=60 deg, window [t_a, t_b] = [6, 13]);
  - Clean top LNS control flow (inspired by FALCON Fig. 2 & NGASP Fig. 2) paired
    with a dedicated temporal panel distinguishing forward candidate scoring from
    interior adjoint refresh and post-acceptance cache synchronization.

Physical width is 160 mm (6.30 in) for 1:1 embedding in Elsevier cas-sc so all
primary typography prints at 8.0-9.0 pt with zero downscaling.

Outputs (inside `paper_eswa/figures/`):
  - fig1_framework_mechanism.pdf  (vector PDF, Type 42 fonts)
  - fig1_framework_mechanism.svg  (editable vector SVG)
  - fig1_framework_mechanism.png  (300 dpi preview PNG)
"""
from __future__ import annotations

import os
import sys

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dyna_search.env.real_dem import generate_real_dem_pair
from dyna_search.solvers.absrr import (
    TimeStratifiedPheromone,
    construct_greedy_initial_plan,
    eval_window_cos,
    perturb_and_repair,
    populate_cache,
)
from dyna_search.solvers.feasibility import check_trajectory_feasibility

OUT_DIR = os.path.join(ROOT, "paper_eswa", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Exact user-approved colorblind-safe / grayscale-friendly palette
C_TERRAIN = "#94A3B8"     # Terrain contours & fixed exterior segments
C_FIXED_LINE = "#64748B"  # Slightly darker slate for crisp grayscale path contrast
C_ORIG = "#E69F00"        # Original segment (orange dashed)
C_CAND = "#0072B2"        # Candidate segment & forward belief (deep blue solid)
C_ADJOINT = "#8B5AA5"     # Backward adjoint (purple dashed)
C_WIN_BG = "#EAF3FA"      # Modification window light blue fill
C_FOV = "#009E73"         # Sensing FOV coverage (semi-transparent teal)
C_TEXT = "#1E293B"        # Primary dark slate typography
C_MUTED = "#475569"       # Secondary annotations
C_BORDER = "#CBD5E1"      # Subtle structural dividers

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",  # Keep text editable in SVG!
})


def _extract_real_dem_case():
    """Extract authentic turn-feasible window repair from Real-A (crop 1, scen 0)."""
    inst_dem, inst_flat = generate_real_dem_pair("Real-A", 1, 0)
    plan0 = construct_greedy_initial_plan(
        inst_dem, polish=False, use_global_multistart=False
    )
    populate_cache(inst_dem, plan0)
    pher = TimeStratifiedPheromone(inst_dem)

    k, j = 0, 1
    t_a, t_b, t_star = 6, 13, 7
    cand, _ = perturb_and_repair(
        inst_dem, plan0, pher, np.random.default_rng(7),
        repair_sweeps=2, forced_window=(k, t_a, t_b, True),
    )

    # Verify exact feasibility and incremental evaluation equivalence
    f0 = check_trajectory_feasibility(inst_dem, plan0.paths)
    f1 = check_trajectory_feasibility(inst_dem, cand.paths)
    assert f0.feasible and f1.feasible, "Expected strictly feasible real DEM plans"
    j_inc = float(eval_window_cos(inst_dem, cand, t_a, t_b))
    j_full = float(populate_cache(inst_dem, cand.clone()).cos)
    assert abs(j_inc - j_full) < 1e-12, f"Incremental mismatch: {abs(j_inc - j_full)}"

    H, W = inst_dem.grid_h, inst_dem.grid_w
    Z = inst_dem.elevation.reshape(H, W)
    p0_k = np.array([(int(c) % W, int(c) // W) for c in plan0.paths[k]], dtype=float)
    p1_k = np.array([(int(c) % W, int(c) // W) for c in cand.paths[k]], dtype=float)
    p1_j = np.array([(int(c) % W, int(c) // W) for c in cand.paths[j]], dtype=float)

    tk = inst_dem.agent_tables(k)
    tk_flat = inst_flat.agent_tables(k)
    tj = inst_dem.agent_tables(j)
    pk_s = int(cand.paths[k, t_star])
    pj_s = int(cand.paths[j, t_star])
    vis_k = set(tk.vis_nbrs[pk_s, :tk.vis_deg[pk_s]].tolist())
    vis_k_flat = set(tk_flat.vis_nbrs[pk_s, :tk_flat.vis_deg[pk_s]].tolist())
    vis_j = set(tj.vis_nbrs[pj_s, :tj.vis_deg[pj_s]].tolist())
    # Flat-only coverage: cells visible under flat-terrain geometry (z_T = 0)
    # that become unavailable under the 2.5D DEM sensor model due to combined
    # elevation, conical FoV, slant-range/weight, and 3D LoS effects (71 cells:
    # 29 above-UAV elevation, 15 conical FoV, 11 slant/weight, 16 pure 3D LoS).
    flat_only_k = vis_k_flat - vis_k
    ov_kj = vis_k & vis_j

    return {
        "H": H, "W": W, "Z": Z,
        "p0_k": p0_k, "p1_k": p1_k, "p1_j": p1_j,
        "t_a": t_a, "t_b": t_b, "t_star": t_star,
        "vis_k": vis_k, "vis_j": vis_j, "flat_only_k": flat_only_k, "ov_kj": ov_kj,
        "T": inst_dem.horizon, "max_turn_deg": inst_dem.max_turn_deg,
        "dj": j_inc - float(plan0.cos), "err": abs(j_inc - j_full),
    }


def _arrow(ax, x0, y0, x1, y1, color=C_TEXT, lw=1.35, ls="-", ms=9.5,
           rad=0.0, zorder=5):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0, shrinkB=0, zorder=zorder,
    ))


def _pill(ax, x, y, w, h, text, fc="#FFFFFF", ec=C_FIXED_LINE, lw=1.05,
          tc=C_TEXT, fs=8.2, bold=True, ls="-", zorder=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc, linespacing=1.15, zorder=zorder + 1,
    )


def build_fig1_mechanism() -> dict:
    data = _extract_real_dem_case()

    # Physical print size: 160 mm = 6.30 in width; height 3.92 in (~100 mm)
    fig_w, fig_h = 6.30, 3.92
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    # Root full-canvas overlay axes for top LNS workflow + panel frames + right panel (b)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, fig_w)
    ax.set_ylim(0.0, fig_h)
    ax.axis("off")

    # =========================================================================
    # TOP BAND (~20% height, y = 3.08 .. 3.88): Concise Anytime LNS Main Loop
    # =========================================================================
    y_box = 3.37
    h_box = 0.44

    # Subtle light container around iterative LNS flow
    ax.add_patch(FancyBboxPatch(
        (0.06, 3.07), 6.18, 0.80,
        boxstyle="round,pad=0.015,rounding_size=0.07",
        facecolor="#FAFCFF", edgecolor=C_BORDER, linewidth=0.85, zorder=1,
    ))

    # 4 Main Loop Nodes + standalone Output Node (cleanly spaced, zero overlaps)
    _pill(ax, 0.14, y_box, 0.74, h_box, "Initial\nplan",
          fc="#FFFFFF", ec=C_FIXED_LINE, fs=8.0)

    # Select operator & window with generous width so text sits cleanly inside
    ax.add_patch(FancyBboxPatch(
        (1.06, y_box), 1.58, h_box,
        boxstyle="round,pad=0.015,rounding_size=0.06",
        facecolor="#FFFFFF", edgecolor=C_FIXED_LINE, linewidth=1.05, zorder=3,
    ))
    ax.text(1.85, y_box + 0.295, "Select operator & window",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_TEXT, zorder=4)
    ax.text(1.85, y_box + 0.115, "(uniform / adaptive / neural)",
            ha="center", va="center", fontsize=6.9, color=C_MUTED, style="italic", zorder=4)

    _pill(ax, 2.82, y_box, 0.98, h_box, "Repair &\nevaluate",
          fc=C_WIN_BG, ec=C_CAND, lw=1.35, tc="#004C78", fs=8.0)

    _pill(ax, 3.98, y_box, 0.82, h_box, "Acceptance",
          fc="#FFFFFF", ec=C_FIXED_LINE, fs=8.0)

    _pill(ax, 5.18, y_box, 0.98, h_box, "Best feasible\nplan",
          fc="#F0FAF6", ec=C_FOV, lw=1.15, tc="#00664B", fs=8.0)

    # Forward arrows along top flow
    ym = y_box + h_box / 2
    _arrow(ax, 0.90, ym, 1.04, ym, color=C_FIXED_LINE, lw=1.25, ms=9.0)
    _arrow(ax, 2.66, ym, 2.80, ym, color=C_CAND, lw=1.35, ms=9.5)
    _arrow(ax, 3.82, ym, 3.96, ym, color=C_CAND, lw=1.35, ms=9.5)
    _arrow(ax, 4.82, ym, 5.16, ym, color=C_FOV, lw=1.30, ms=9.0)
    ax.text(4.99, ym + 0.125, "Done", ha="center", va="center",
            fontsize=7.2, color="#00664B", style="italic")

    # Orthogonal iteration return loop from Acceptance -> Select operator & window
    y_loop = 3.17
    ax.plot([4.39, 4.39, 1.85, 1.85], [y_box - 0.015, y_loop, y_loop, y_box - 0.09],
            color=C_FIXED_LINE, lw=1.15, zorder=3)
    _arrow(ax, 1.85, y_box - 0.10, 1.85, y_box - 0.015, color=C_FIXED_LINE, lw=1.15, ms=8.5)
    ax.text(3.16, y_loop, "  Iterate within time budget  ",
            ha="center", va="center", fontsize=7.5, color=C_MUTED, style="italic",
            bbox=dict(boxstyle="square,pad=0.04", fc="#FAFCFF", ec="none"), zorder=4)

    # Subtle link from "Repair & evaluate" downward to panels (a) and (b)
    ax.plot([3.31, 3.31], [3.07, 2.965], color=C_CAND, lw=1.0, ls=":", zorder=2)
    ax.plot([1.56, 4.70], [2.965, 2.965], color=C_CAND, lw=1.0, ls=":", zorder=2)
    _arrow(ax, 1.56, 2.965, 1.56, 2.885, color=C_CAND, lw=1.0, ls=":", ms=7.5)
    _arrow(ax, 4.70, 2.965, 4.70, 2.885, color=C_CAND, lw=1.0, ls=":", ms=7.5)

    # =========================================================================
    # BOTTOM BAND (~80% height, y = 0.05 .. 2.88): Two Core Mechanism Panels
    # =========================================================================
    # Left panel container (a)
    ax.add_patch(FancyBboxPatch(
        (0.06, 0.06), 3.00, 2.81,
        boxstyle="round,pad=0.012,rounding_size=0.06",
        facecolor="#FFFFFF", edgecolor=C_BORDER, linewidth=0.9, zorder=1,
    ))
    ax.text(0.14, 2.75, "(a) Local trajectory repair",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_TEXT)
    ax.text(2.98, 2.75, "Real-A DEM",
            ha="right", va="center", fontsize=7.3, color=C_MUTED, style="italic")

    # Right panel container (b)
    ax.add_patch(FancyBboxPatch(
        (3.16, 0.06), 3.08, 2.81,
        boxstyle="round,pad=0.012,rounding_size=0.06",
        facecolor="#FFFFFF", edgecolor=C_BORDER, linewidth=0.9, zorder=1,
    ))
    ax.text(3.25, 2.75, "(b) Exact window evaluation",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_TEXT)
    ax.text(6.16, 2.75, "Temporal reuse",
            ha="right", va="center", fontsize=7.3, color=C_MUTED, style="italic")

    # =========================================================================
    # PANEL (a): Authentic Real-A DEM Spatial Trajectory & Terrain LoS View
    # =========================================================================
    # Dedicated inset axes for real 20x20 DEM grid subregion
    ax_map = fig.add_axes([0.14 / fig_w, 0.44 / fig_h, 2.84 / fig_w, 2.18 / fig_h])
    ax_map.set_facecolor("#F8FAFC")

    H, W, Z = data["H"], data["W"], data["Z"]
    p0_k, p1_k, p1_j = data["p0_k"], data["p1_k"], data["p1_j"]
    t_a, t_b, t_star = data["t_a"], data["t_b"], data["t_star"]

    # Clean zoom window framing both UAVs, canyon contours, FOVs & occlusion
    x_min, x_max = 3.2, 23.2
    y_min, y_max = 2.6, 22.0
    ax_map.set_xlim(x_min, x_max)
    ax_map.set_ylim(y_min, y_max)
    ax_map.set_aspect("equal", adjustable="box")

    # 1. Subtle gray-blue DEM elevation shading + contour lines
    xs = np.arange(W)
    ys = np.arange(H)
    levels = np.linspace(Z[2:24, 3:24].min(), Z[2:24, 3:24].max(), 11)
    ax_map.contourf(xs, ys, Z, levels=levels, cmap="Greys", alpha=0.14, zorder=1)
    ax_map.contour(xs, ys, Z, levels=levels, colors=C_TERRAIN, linewidths=0.55, alpha=0.72, zorder=2)

    # 2. Real 3D terrain-occluded sensor FOVs at t_star = 7
    def _mask(cells):
        m = np.zeros((H, W), dtype=float)
        for c in cells:
            m[c // W, c % W] = 1.0
        return m

    m_vk = _mask(data["vis_k"])
    m_vj = _mask(data["vis_j"])
    m_ov = _mask(data["ov_kj"])
    m_flat_only = _mask(data["flat_only_k"])

    # Semi-transparent teal visible FOVs + stronger overlap pocket
    ax_map.contourf(xs, ys, m_vk, levels=[0.5, 1.5], colors=[C_FOV], alpha=0.20, zorder=3)
    ax_map.contour(xs, ys, m_vk, levels=[0.5], colors=[C_FOV], linewidths=0.75, alpha=0.65, zorder=3)
    ax_map.contourf(xs, ys, m_vj, levels=[0.5, 1.5], colors=[C_FOV], alpha=0.18, zorder=3)
    ax_map.contour(xs, ys, m_vj, levels=[0.5], colors=[C_FOV], linewidths=0.75, alpha=0.55, linestyles=":", zorder=3)
    ax_map.contourf(xs, ys, m_ov, levels=[0.5, 1.5], colors=[C_FOV], alpha=0.34, zorder=4)

    # Flat-only coverage region (unavailable under 2.5D DEM sensor geometry)
    ax_map.contourf(xs, ys, m_flat_only, levels=[0.5, 1.5], colors=["#CBD5E1"], alpha=0.34, zorder=3)
    cs_occ = ax_map.contourf(xs, ys, m_flat_only, levels=[0.5, 1.5], colors=["none"], hatches=["////"], zorder=3)
    for coll in getattr(cs_occ, "collections", []):
        coll.set_edgecolor(C_TERRAIN)
        coll.set_linewidth(0.45)
    # Matplotlib 3.8+ QuadContourSet edge styling
    try:
        cs_occ.set_edgecolor(C_TERRAIN)
        cs_occ.set_linewidth(0.45)
    except Exception:
        pass
    ax_map.contour(xs, ys, m_flat_only, levels=[0.5], colors=[C_TERRAIN], linewidths=0.65, linestyles="--", alpha=0.85, zorder=3)

    # 3. UAV 2 trajectory (fixed cooperative teammate, gray-blue)
    u2_seg = p1_j[3:16]
    ax_map.plot(u2_seg[:, 0], u2_seg[:, 1], color=C_FIXED_LINE, lw=1.35, zorder=5)
    ax_map.scatter(u2_seg[:, 0], u2_seg[:, 1], s=8, color=C_FIXED_LINE, zorder=6)
    # UAV 2 marker at t_star
    ax_map.scatter([p1_j[t_star, 0]], [p1_j[t_star, 1]], s=34, marker="D",
                   facecolor="#FFFFFF", edgecolor=C_FIXED_LINE, lw=1.35, zorder=9)
    # Direction arrow on UAV 2
    ax_map.annotate(
        "", xy=(u2_seg[6, 0], u2_seg[6, 1]), xytext=(u2_seg[5, 0], u2_seg[5, 1]),
        arrowprops=dict(arrowstyle="-|>", color=C_FIXED_LINE, lw=1.1, mutation_scale=8.5),
        zorder=7,
    )

    # 4. UAV 1 unmodified prefix (t <= t_a - 1) & suffix (t >= t_b) in gray-blue
    pre_seg = p0_k[3:t_a]       # t=3,4,5 -> ends at (12,10)
    post_seg = p0_k[t_b:17]     # t=13..16 -> starts at (20,18)
    ax_map.plot(pre_seg[:, 0], pre_seg[:, 1], color=C_FIXED_LINE, lw=1.55, zorder=5)
    ax_map.scatter(pre_seg[:, 0], pre_seg[:, 1], s=10, color=C_FIXED_LINE, zorder=6)
    ax_map.plot(post_seg[:, 0], post_seg[:, 1], color=C_FIXED_LINE, lw=1.55, zorder=5)
    ax_map.scatter(post_seg[:, 0], post_seg[:, 1], s=10, color=C_FIXED_LINE, zorder=6)
    # Entry/exit direction arrows on UAV 1 fixed segments
    ax_map.annotate(
        "", xy=(pre_seg[1, 0], pre_seg[1, 1]), xytext=(pre_seg[0, 0], pre_seg[0, 1]),
        arrowprops=dict(arrowstyle="-|>", color=C_FIXED_LINE, lw=1.2, mutation_scale=8.5),
        zorder=7,
    )
    ax_map.annotate(
        "", xy=(post_seg[2, 0], post_seg[2, 1]), xytext=(post_seg[1, 0], post_seg[1, 1]),
        arrowprops=dict(arrowstyle="-|>", color=C_FIXED_LINE, lw=1.2, mutation_scale=8.5),
        zorder=7,
    )

    # 5. Original window segment (t_a-1 .. t_b): ORANGE DASHED (#E69F00)
    orig_win = p0_k[t_a - 1:t_b + 1]
    ax_map.plot(orig_win[:, 0], orig_win[:, 1], color=C_ORIG, lw=1.65, ls="--", zorder=6)
    ax_map.scatter(orig_win[1:-1, 0], orig_win[1:-1, 1], s=13,
                   facecolor="#FFFFFF", edgecolor=C_ORIG, lw=1.1, zorder=7)
    ax_map.annotate(
        "", xy=(orig_win[4, 0], orig_win[4, 1]), xytext=(orig_win[3, 0], orig_win[3, 1]),
        arrowprops=dict(arrowstyle="-|>", color=C_ORIG, lw=1.25, mutation_scale=9.0),
        zorder=7,
    )

    # 6. Candidate repaired window segment (t_a-1 .. t_b): DEEP BLUE SOLID (#0072B2)
    cand_win = p1_k[t_a - 1:t_b + 1]
    ax_map.plot(cand_win[:, 0], cand_win[:, 1], color=C_CAND, lw=1.95, ls="-", zorder=8)
    ax_map.scatter(cand_win[1:-1, 0], cand_win[1:-1, 1], s=14,
                   color=C_CAND, zorder=9)
    # UAV 1 marker at t_star = 7 (FOV origin)
    ax_map.scatter([p1_k[t_star, 0]], [p1_k[t_star, 1]], s=38, marker="o",
                   facecolor="#FFFFFF", edgecolor=C_CAND, lw=1.6, zorder=10)
    # Mid-segment direction arrow on candidate path
    ax_map.annotate(
        "", xy=(cand_win[6, 0], cand_win[6, 1]), xytext=(cand_win[5, 0], cand_win[5, 1]),
        arrowprops=dict(arrowstyle="-|>", color=C_CAND, lw=1.4, mutation_scale=9.5),
        zorder=10,
    )

    # 7. Window seam markers (t_a and t_b) & exact seam turn-angle arc at t_b (45 deg <= theta_max)
    # Entry window node t_a = 6 at (12, 12), exit seam node t_b = 13 at (20, 18)
    ax_map.scatter([p1_k[t_a, 0], p1_k[t_b, 0]], [p1_k[t_a, 1], p1_k[t_b, 1]],
                   s=32, color=C_TEXT, edgecolor="#FFFFFF", lw=0.8, zorder=11)
    ax_map.text(p1_k[t_a, 0] - 1.55, p1_k[t_a, 1] + 0.15, r"$t_a$",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_TEXT,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82),
                zorder=12)
    ax_map.text(p1_k[t_b, 0] + 1.55, p1_k[t_b, 1] - 0.55, r"$t_b$",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_TEXT,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82),
                zorder=12)

    # Exact 45 deg heading-turn arc at exit seam t_b = (20, 18):
    # Incoming candidate heading is NE (45 deg), fixed suffix heading is N (90 deg)
    bx, by = p1_k[t_b, 0], p1_k[t_b, 1]
    ax_map.plot([bx, bx + 1.85], [by, by + 1.85], color=C_CAND, lw=0.85, ls=":", zorder=9)
    ax_map.add_patch(Arc((bx, by), 3.1, 3.1, angle=0, theta1=45, theta2=90,
                         color=C_CAND, lw=1.25, zorder=10))
    ax_map.text(bx - 2.35, by + 2.45, r"$\theta \leq \theta_{\max}$",
                ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_CAND,
                bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.86),
                zorder=12)

    # Clean, non-overlapping spatial annotations
    ax_map.text(12.2, 4.1, "UAV 1", ha="center", va="center", fontsize=7.6,
                fontweight="bold", color=C_TEXT,
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82), zorder=12)
    ax_map.text(5.3, 6.2, "UAV 2", ha="center", va="center", fontsize=7.6,
                fontweight="bold", color=C_FIXED_LINE,
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82), zorder=12)
    ax_map.text(11.3, 19.3, "Flat-only coverage", ha="center", va="center", fontsize=7.2,
                color="#334155", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.84), zorder=12)
    ax_map.annotate(
        "Overlap", xy=(9.5, 10.2), xytext=(5.6, 12.6),
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#00664B",
        bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.84),
        arrowprops=dict(arrowstyle="-|>", color="#00664B", lw=0.85, mutation_scale=7.0),
        zorder=12,
    )

    ax_map.set_xticks([])
    ax_map.set_yticks([])
    for sp in ax_map.spines.values():
        sp.set_edgecolor(C_BORDER)
        sp.set_linewidth(0.8)

    # Compact two-row legend right beneath Panel (a) map (all >= 7.2 pt)
    y_l1, y_l2 = 0.285, 0.14
    leg_row1 = [
        (0.15, "line", C_FIXED_LINE, "-", "Fixed"),
        (0.95, "line", C_ORIG, "--", "Original"),
        (1.92, "line", C_CAND, "-", "Candidate"),
    ]
    leg_row2 = [
        (0.15, "patch", C_FOV, None, "Visible FOV"),
        (1.22, "patch_ov", C_FOV, None, "Overlap"),
        (2.04, "hatch", "#CBD5E1", "////", "Flat-only"),
    ]
    for lx, _, col, ls, lbl in leg_row1:
        ax.plot([lx, lx + 0.19], [y_l1, y_l1], color=col, lw=1.7, ls=ls, zorder=4)
        ax.text(lx + 0.23, y_l1, lbl, ha="left", va="center", fontsize=7.3, color=C_TEXT)
    for lx, kind, col, hpat, lbl in leg_row2:
        if kind == "patch":
            ax.add_patch(FancyBboxPatch((lx, y_l2 - 0.045), 0.17, 0.09,
                                        boxstyle="square,pad=0", fc=col, ec=col, alpha=0.25, lw=0.6))
        elif kind == "patch_ov":
            ax.add_patch(FancyBboxPatch((lx, y_l2 - 0.045), 0.17, 0.09,
                                        boxstyle="square,pad=0", fc=col, ec=col, alpha=0.52, lw=0.6))
        else:
            ax.add_patch(FancyBboxPatch((lx, y_l2 - 0.045), 0.17, 0.09,
                                        boxstyle="square,pad=0", fc=col, ec=C_TERRAIN,
                                        hatch=hpat, alpha=0.45, lw=0.6))
        ax.text(lx + 0.22, y_l2, lbl, ha="left", va="center", fontsize=7.3, color=C_TEXT)

    # =========================================================================
    # PANEL (b): Temporal Horizon & Exact Incremental Window Evaluation
    # =========================================================================
    bx0, bx1 = 3.28, 6.08
    x_ta, x_tb = 3.92, 5.50

    # Shaded light-blue window band spanning [t_a, t_b] through Steps 1 & 2
    ax.add_patch(FancyBboxPatch(
        (x_ta, 0.96), x_tb - x_ta, 1.56,
        boxstyle="round,pad=0.0,rounding_size=0.04",
        facecolor=C_WIN_BG, edgecolor=C_CAND, linewidth=0.85, linestyle=":", zorder=2,
    ))
    ax.text((x_ta + x_tb) / 2, 2.43, r"Modified window $[t_a, t_b]$",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#004C78", zorder=4)

    # Fixed exterior labels above timeline
    ax.text((bx0 + x_ta) / 2, 2.43, "Fixed\nprefix",
            ha="center", va="center", fontsize=7.5, color=C_MUTED, linespacing=1.1, zorder=4)
    ax.text((x_tb + bx1) / 2, 2.43, "Fixed\nsuffix",
            ha="center", va="center", fontsize=7.5, color=C_MUTED, linespacing=1.1, zorder=4)

    # Main horizontal planning timeline (y = 2.15)
    y_tl = 2.15
    ax.plot([bx0, x_ta], [y_tl, y_tl], color=C_TERRAIN, lw=2.4, solid_capstyle="round", zorder=3)
    ax.plot([x_tb, bx1], [y_tl, y_tl], color=C_TERRAIN, lw=2.4, solid_capstyle="round", zorder=3)
    ax.plot([x_ta, x_tb], [y_tl, y_tl], color=C_CAND, lw=3.0, solid_capstyle="butt", zorder=4)

    # Timeline endpoint markers & labels
    for tx, lbl, is_win in [
        (bx0, r"$0$", False),
        (x_ta, r"$t_a$", True),
        (x_tb, r"$t_b$", True),
        (bx1, r"$T-1$", False),
    ]:
        ax.scatter([tx], [y_tl], s=26 if is_win else 18,
                   color=C_CAND if is_win else C_FIXED_LINE,
                   edgecolor="#FFFFFF", lw=0.7, zorder=6)
        ax.text(tx, y_tl + 0.125, lbl, ha="center", va="center",
                fontsize=7.9 if is_win else 7.4,
                fontweight="bold" if is_win else "normal",
                color=C_TEXT if is_win else C_MUTED, zorder=6)

    # Cached boundary reuse badges cleanly positioned outside [t_a, t_b]
    ax.text(
        3.55, 1.84, "Reused\n" + r"$b_{t_a}, J_{<t_a}$",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#004C78",
        linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=C_CAND, lw=0.9),
        zorder=6,
    )
    _arrow(ax, 3.81, 1.77, x_ta + 0.07, 1.66, color=C_CAND, lw=1.15, ms=8.0, zorder=5)

    ax.text(
        5.84, 1.84, "Reused\n" + r"$q_{t_b}$",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#5B3573",
        linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=C_ADJOINT, lw=0.9),
        zorder=6,
    )
    _arrow(ax, 5.62, 1.77, x_tb - 0.07, 1.66, color=C_ADJOINT, lw=1.15, ms=8.0, zorder=5)

    # -------------------------------------------------------------------------
    # STEP 1 (Distinct): Forward Candidate Scoring -> Exact Delta J (BLUE SOLID)
    # -------------------------------------------------------------------------
    y_s1 = 1.64
    ax.text((x_ta + x_tb) / 2, y_s1 + 0.145, "1. Forward scoring",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_CAND, zorder=5)
    _arrow(ax, x_ta + 0.10, y_s1, x_tb - 0.10, y_s1, color=C_CAND, lw=2.0, ls="-", ms=10.5, zorder=5)
    ax.text((x_ta + x_tb) / 2, y_s1 - 0.145, r"Forward $b_\tau$ $\rightarrow$ Exact $\Delta J$",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#004C78",
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec=C_CAND, lw=0.75),
            zorder=6)

    # -------------------------------------------------------------------------
    # STEP 2 (Distinct): Interior Adjoint Refresh (PURPLE DASHED, ONLY for repair)
    # -------------------------------------------------------------------------
    y_s2 = 1.15
    ax.text((x_ta + x_tb) / 2, y_s2 + 0.135, "2. Interior adjoint refresh",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_ADJOINT, zorder=5)
    _arrow(ax, x_tb - 0.10, y_s2, x_ta + 0.10, y_s2, color=C_ADJOINT, lw=1.75, ls="--", ms=10.0, zorder=5)
    ax.text((x_ta + x_tb) / 2, y_s2 - 0.115, r"Backward $q_\tau$ (local repair only)",
            ha="center", va="center", fontsize=7.1, color="#5B3573", style="italic", zorder=5)

    # -------------------------------------------------------------------------
    # STEP 3 (Post-Acceptance): Sync Affected Exterior Caches (avoids false invariance)
    # -------------------------------------------------------------------------
    ax.plot([3.26, 6.14], [0.85, 0.85], color=C_BORDER, lw=0.75, ls="-", zorder=2)
    ax.text(4.70, 0.725, "Accepted move: affected exterior caches",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_TEXT, zorder=4)

    y_sync = 0.44
    # Mini timeline showing where exterior caches are affected after committing [t_a, t_b]
    ax.plot([bx0, bx1], [y_sync, y_sync], color=C_BORDER, lw=2.0, zorder=2)
    ax.plot([x_ta, x_tb], [y_sync, y_sync], color=C_WIN_BG, lw=5.5, zorder=2)
    ax.plot([x_ta, x_tb], [y_sync, y_sync], color=C_CAND, lw=1.2, ls=":", zorder=3)
    for tx, lbl in [(bx0, r"$0$"), (x_ta, r"$t_a$"), (x_tb, r"$t_b$"), (bx1, r"$T-1$")]:
        ax.plot([tx, tx], [y_sync - 0.045, y_sync + 0.045], color=C_FIXED_LINE, lw=0.95, zorder=4)
        ax.text(tx, y_sync - 0.125, lbl, ha="center", va="center", fontsize=7.1, color=C_MUTED)

    # Purple leftward arrow showing affected upstream adjoints q_tau (tau < t_a)
    _arrow(ax, x_ta - 0.04, y_sync + 0.09, bx0 + 0.04, y_sync + 0.09,
           color=C_ADJOINT, lw=1.45, ls="--", ms=8.5, zorder=5)
    ax.text((bx0 + x_ta) / 2, y_sync + 0.19, r"Sync $q_\tau$",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_ADJOINT)

    # Blue rightward arrow showing affected downstream beliefs b_tau (tau > t_b)
    _arrow(ax, x_tb + 0.04, y_sync + 0.09, bx1 - 0.04, y_sync + 0.09,
           color=C_CAND, lw=1.45, ls="-", ms=8.5, zorder=5)
    ax.text((x_tb + bx1) / 2, y_sync + 0.19, r"Sync $b_\tau$",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_CAND)

    ax.text(4.70, 0.16, "Full cache synchronization runs only after acceptance",
            ha="center", va="center", fontsize=7.2, color=C_MUTED, style="italic")

    # Save vector PDF, editable SVG, and 300 dpi PNG
    pdf_path = os.path.join(OUT_DIR, "fig1_framework_mechanism.pdf")
    svg_path = os.path.join(OUT_DIR, "fig1_framework_mechanism.svg")
    png_path = os.path.join(OUT_DIR, "fig1_framework_mechanism.png")
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"SAVED PDF: {pdf_path}")
    print(f"SAVED SVG: {svg_path}")
    print(f"SAVED PNG: {png_path}")
    print(f"VERIFIED REAL CASE: Real-A crop=1 scen=0 window=[{t_a},{t_b}] dJ={data['dj']:.5f} err={data['err']:.1e}")
    return data


if __name__ == "__main__":
    build_fig1_mechanism()
