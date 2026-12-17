"""Render smooth, large-scale 3-way animated comparison GIFs for DyNA-Search simulations.

Fixes discrete zig-zag appearance via:
  1. Realistic large maps (64x64 to 100x100 = 4,096..10,000 cells) instead of toy 25x25 grids.
  2. Planner-level kinematic heading continuity (max_turn_deg <= 55-60 deg) eliminating hairpin jerks.
  3. Catmull-Rom spline sub-frame interpolation (20 fps, 2 sub-frames/step) + directional headings.
  4. Fair 3-way comparison (recalibrated NGASP TEVC'26 | CMV ESWA'26 | DyNA-Search Ours) on clean seeds.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Tuple

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from PIL import Image

from dyna_search.env.adjoint import forward_belief
from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.instance import SparseSearchInstance
from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
from dyna_search.solvers.absrr import PlanState, populate_cache
from dyna_search.solvers.baselines import solve_cmv
from dyna_search.solvers.feasibility import check_plan_feasibility
from dyna_search.solvers.dyna_solver import solve_dyna_search, solve_ngasp


AGENT_COLORS = [
    "#00E5FF",  # cyan
    "#FF4081",  # magenta
    "#76FF03",  # lime
    "#FFAB00",  # amber
    "#B388FF",  # lavender
    "#FF6E40",  # coral
]


def _catmull_rom_path(xy: np.ndarray, sub_steps: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a smooth C1 Catmull-Rom spline through waypoint coordinates (T, 2).

    Returns (pts_dense ((T-1)*sub_steps + 1, 2), headings_deg ((T-1)*sub_steps + 1,)).
    """
    T = len(xy)
    if T < 2:
        return xy.copy(), np.zeros(T, dtype=np.float64)

    pts_list: List[np.ndarray] = []
    vel_list: List[np.ndarray] = []
    padded = np.vstack([2 * xy[0] - xy[1], xy, 2 * xy[-1] - xy[-2]])

    for i in range(T - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        for s in range(sub_steps):
            u = s / sub_steps
            u2, u3 = u * u, u * u * u
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * u
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
            )
            vel = 0.5 * (
                (-p0 + p2)
                + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u
                + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u2
            )
            pts_list.append(pos)
            vel_list.append(vel)

    pts_list.append(xy[-1])
    vel_list.append(xy[-1] - xy[-2])
    pts = np.asarray(pts_list, dtype=np.float64)
    vel = np.asarray(vel_list, dtype=np.float64)
    headings = np.rad2deg(np.arctan2(vel[:, 1], vel[:, 0]))
    return pts, headings


def _compute_step_series(inst: SparseSearchInstance, plan: PlanState) -> Tuple[np.ndarray, np.ndarray]:
    if plan.S is None:
        populate_cache(inst, plan)
    _, b_plus = forward_belief(inst, plan.S)
    cum_cos = 1.0 - b_plus.sum(axis=1)
    H, W = inst.grid_h, inst.grid_w
    return b_plus.reshape(-1, H, W), cum_cos


def render_threeway_smooth_gif(
    inst: SparseSearchInstance,
    plans: List[Tuple[str, PlanState, str]],  # [(label, plan, curve_color), ...]
    title: str,
    out_gif_path: str,
    out_preview_path: str,
    sub_steps: int = 2,
    fps: int = 16,
    figsize: Tuple[float, float] = (15.8, 7.6),
    dpi: int = 84,
) -> None:
    """Render 3-way side-by-side silky-smooth animated comparison GIF + final preview PNG."""
    H, W, T, K = inst.grid_h, inst.grid_w, inst.horizon, inst.num_agents
    series = [_compute_step_series(inst, pl) for _, pl, _ in plans]

    poc_vmax = float(max(np.percentile(inst.poc0, 99.4), inst.poc0.max() * 0.65, 1e-6))
    obs_2d = inst.obstacle_mask.reshape(H, W)
    has_dem = inst.elevation is not None
    elev_2d = inst.elevation.reshape(H, W) if has_dem else None

    # Precompute Catmull-Rom dense paths & headings for every method & agent
    splines = []
    for _, pl, _ in plans:
        method_sp = []
        for k in range(K):
            pk = pl.paths[k]
            xy = np.stack([pk % W, pk // W], axis=1).astype(np.float64)
            method_sp.append(_catmull_rom_path(xy, sub_steps=sub_steps))
        splines.append(method_sp)

    # Drift quiver subgrid aligned with (x=col, y=row)
    q_step = max(4, H // 11)
    rr_q = np.arange(q_step // 2, H, q_step)
    cc_q = np.arange(q_step // 2, W, q_step)
    CC_q, RR_q = np.meshgrid(cc_q, rr_q, indexing="xy")
    fx_2d = inst.drift_field[:, 0].reshape(H, W)
    fy_2d = inst.drift_field[:, 1].reshape(H, W)
    FX_q, FY_q = fx_2d[RR_q, CC_q], fy_2d[RR_q, CC_q]

    if has_dem and elev_2d is not None:
        ls = LightSource(azdeg=315, altdeg=42)
        dem_rgb = ls.shade(elev_2d, cmap=plt.get_cmap("terrain"), vert_exag=0.14, blend_mode="soft")
    else:
        dem_rgb = None

    obs_rgba = np.zeros((H, W, 4), dtype=np.float32)
    obs_rgba[obs_2d] = [0.17, 0.21, 0.28, 0.94]

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#0B111E")
    gs = GridSpec(
        2, 3, height_ratios=[3.6, 1.15], hspace=0.35, wspace=0.09,
        left=0.04, right=0.98, top=0.87, bottom=0.07,
    )
    axes_top = [fig.add_subplot(gs[0, j]) for j in range(3)]
    ax_curve = fig.add_subplot(gs[1, :])

    legend_handles = []
    for k in range(min(K, 6)):
        atype = inst.agents[k].agent_type
        role = "Scout UAV" if (inst.metadata.get("heterogeneous") and atype == 0) else "Fine Searcher"
        legend_handles.append(
            Line2D([0], [0], marker="^", color=AGENT_COLORS[k % len(AGENT_COLORS)],
                   label=f"A{k} ({role}, Q={inst.agents[k].effort_budget})", markersize=6.5, lw=1.8)
        )

    n_total_frames = (T - 1) * sub_steps + 1
    pil_frames: List[Image.Image] = []
    cmap_b = plt.get_cmap("inferno")

    for fidx in range(n_total_frames):
        t0 = min(T - 1, fidx // sub_steps)
        t1 = min(T - 1, t0 + 1)
        alpha_u = (fidx % sub_steps) / sub_steps if t0 < T - 1 else 0.0
        t_float = t0 + alpha_u

        for j, ((label, pl, _), (bplus_cur, cos_cur), sp_list, ax) in enumerate(
            zip(plans, series, splines, axes_top)
        ):
            ax.clear()
            ax.set_facecolor("#0E1726")

            belief_f = (1.0 - alpha_u) * bplus_cur[t0] + alpha_u * bplus_cur[t1]
            cos_now = (1.0 - alpha_u) * cos_cur[t0] + alpha_u * cos_cur[t1]

            if has_dem and dem_rgb is not None and elev_2d is not None:
                ax.imshow(dem_rgb, origin="lower", extent=[-0.5, W - 0.5, -0.5, H - 0.5], interpolation="bilinear")
                ax.contour(np.arange(W), np.arange(H), elev_2d, levels=7, colors="#FFFFFF", alpha=0.20, linewidths=0.55)
                norm_b = np.clip(belief_f / poc_vmax, 0.0, 1.0)
                b_rgba = cmap_b(norm_b)
                b_rgba[..., 3] = np.clip(norm_b ** 0.65 * 0.88, 0.0, 0.88)
                ax.imshow(b_rgba, origin="lower", extent=[-0.5, W - 0.5, -0.5, H - 0.5], interpolation="bilinear")
            else:
                ax.imshow(
                    belief_f, origin="lower", cmap="inferno", vmin=0.0, vmax=poc_vmax,
                    extent=[-0.5, W - 0.5, -0.5, H - 0.5], interpolation="bilinear",
                )
                if np.any(obs_2d):
                    ax.imshow(obs_rgba, origin="lower", extent=[-0.5, W - 0.5, -0.5, H - 0.5], interpolation="nearest")

            ax.quiver(
                CC_q, RR_q, FX_q, FY_q,
                color="#93C5FD", alpha=0.33, scale=None, width=0.0030, headwidth=3.5, pivot="mid",
            )

            # Live FoV footprint at current discrete step t0
            vis_mask_rgba = np.zeros((H, W, 4), dtype=np.float32)
            for k in range(K):
                col_rgb = matplotlib.colors.to_rgb(AGENT_COLORS[k % len(AGENT_COLORS)])
                tbl = inst.agent_tables(k)
                pos = int(pl.paths[k, t0])
                if pos >= 0:
                    dv = int(tbl.vis_deg[pos])
                    vn = tbl.vis_nbrs[pos, :dv]
                    ek_t = pl.efforts[k][t0, :dv]
                    for slot_i in range(dv):
                        rc = int(vn[slot_i])
                        rr_v, cc_v = divmod(rc, W)
                        av = 0.16 if ek_t[slot_i] <= 0.0 else min(0.55, 0.24 + 0.10 * float(ek_t[slot_i]))
                        if av > vis_mask_rgba[rr_v, cc_v, 3]:
                            vis_mask_rgba[rr_v, cc_v, :3] = col_rgb
                            vis_mask_rgba[rr_v, cc_v, 3] = av
            ax.imshow(vis_mask_rgba, origin="lower", extent=[-0.5, W - 0.5, -0.5, H - 0.5], interpolation="bilinear")

            # Smooth spline trajectories + directional aircraft/vessel markers
            for k in range(K):
                col_hex = AGENT_COLORS[k % len(AGENT_COLORS)]
                pts, hdgs = sp_list[k]
                sub_pts = pts[: fidx + 1]
                ax.plot(sub_pts[:, 0], sub_pts[:, 1], color=col_hex, lw=1.7, alpha=0.90, zorder=4)
                ax.scatter(pts[0, 0], pts[0, 1], s=20, color=col_hex, marker="s", edgecolor="#0B111E", lw=0.6, alpha=0.75, zorder=5)

                mk = MarkerStyle("^")
                mk._transform = mk.get_transform().rotate_deg(float(hdgs[fidx]) - 90.0)
                ax.scatter(
                    pts[fidx, 0], pts[fidx, 1], s=92, color=col_hex,
                    marker=mk, edgecolor="white", lw=0.9, zorder=6,
                )

            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(-0.5, H - 0.5)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(1.0)
            ax.set_title(f"{label}  |  COS = {cos_now:.4f}", color="#F8FAFC", fontsize=10.8, fontweight="bold", pad=6)

        fig.legends.clear()
        fig.legend(
            handles=legend_handles, loc="center", bbox_to_anchor=(0.51, 0.302),
            fontsize=7.8, facecolor="#0B111E", edgecolor="#334155", labelcolor="#E2E8F0",
            framealpha=0.92, ncol=min(K, 6),
        )

        ax_curve.clear()
        ax_curve.set_facecolor("#101829")
        ts_grid = np.linspace(0.0, t_float, fidx + 1)
        ymax = 0.05
        for (label, _, ccol), (_, cos_cur), sp_idx in zip(plans, series, range(3)):
            cos_dense = np.interp(ts_grid, np.arange(T), cos_cur)
            ymax = max(ymax, float(cos_cur.max()) * 1.12)
            ls_style = "-" if "DyNA" in label else ("--" if "CMV" in label else ":")
            lw_val = 2.6 if "DyNA" in label else 2.0
            ax_curve.plot(ts_grid, cos_dense, color=ccol, lw=lw_val, ls=ls_style, label=f"{label} (Final={cos_cur[-1]:.4f})")
            ax_curve.scatter([t_float], [cos_dense[-1]], color=ccol, s=34, zorder=5)

        ax_curve.set_xlim(0, T - 1)
        ax_curve.set_ylim(0.0, ymax)
        ax_curve.set_xlabel("Mission Time Step t", color="#CBD5E1", fontsize=9.2)
        ax_curve.set_ylabel("Cumulative COS(t)", color="#CBD5E1", fontsize=9.2)
        ax_curve.tick_params(colors="#94A3B8", labelsize=8.4)
        ax_curve.grid(True, color="#1E293B", lw=0.7, alpha=0.9)
        for sp in ax_curve.spines.values():
            sp.set_edgecolor("#334155")
        ax_curve.legend(loc="upper left", fontsize=8.4, facecolor="#0B111E", edgecolor="#334155", labelcolor="#E2E8F0")

        fig.suptitle(
            f"{title}  |  t = {t_float:4.1f} / {T - 1}",
            color="#FFFFFF", fontsize=11.8, fontweight="bold", y=0.96,
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        img = Image.fromarray(buf[..., :3], mode="RGB")
        pil_frames.append(img)
        if fidx == n_total_frames - 1:
            img.save(out_preview_path)

    plt.close(fig)

    durations = [int(1000 / fps)] * len(pil_frames)
    durations[-1] = 2000
    os.makedirs(os.path.dirname(out_gif_path), exist_ok=True)
    pal_frames = [f.convert("P", palette=Image.ADAPTIVE, colors=256) for f in pil_frames]
    pal_frames[0].save(
        out_gif_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_kb = os.path.getsize(out_gif_path) / 1024.0
    summary = ", ".join(
        f"{lbl}={s[1][-1]:.5f} (turn={check_plan_feasibility(inst, p).max_turn_deg:.1f}deg, "
        f"feas={check_plan_feasibility(inst, p).feasible})"
        for (lbl, p, _), s in zip(plans, series)
    )
    print(f"Saved smooth GIF: {out_gif_path} ({len(pil_frames)} frames, {size_kb:.1f} KB) | {summary}", flush=True)


def main() -> None:
    device = torch.device("cpu")
    ckpt_dir = os.path.join("runs", "final_journal")
    out_dir = os.path.join(ckpt_dir, "visuals_smooth")
    os.makedirs(out_dir, exist_ok=True)

    dyna_model = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
    dyna_model.load_state_dict(torch.load(os.path.join(ckpt_dir, "dyna_best.pt"), map_location=device, weights_only=True))

    ngasp_path = os.path.join(ckpt_dir, "ngasp_fixed.pt")
    if not os.path.exists(ngasp_path):
        ngasp_path = os.path.join(ckpt_dir, "ngasp.pt")
    ngasp_model = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
    ngasp_model.load_state_dict(torch.load(ngasp_path, map_location=device, weights_only=True))

    # Sim 1: Large-Scale 64x64 Open-Ocean Vortex Drift + Reef Obstacles (smooth turn <= 60 deg)
    inst1 = generate_ma_ospv_instance(
        grid_h=64, grid_w=64, horizon=75, num_agents=4, heterogeneous=True,
        obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
        effort_budget=4, alpha=1.45, nu=3.2, sensor_gain=0.22, max_turn_deg=60.0, seed=3001,
    )
    p1_ng, _ = solve_ngasp(inst1, ngasp_model, device, num_iters=32, num_ants=8, seed=101)
    p1_cm = solve_cmv(inst1, competitive=True)
    p1_dy, _, _ = solve_dyna_search(inst1, dyna_model, device, seed=101)
    render_threeway_smooth_gif(
        inst1,
        [("NGASP (TEVC'26)", p1_ng, "#A78BFA"), ("CMV (ESWA'26)", p1_cm, "#F59E0B"), ("DyNA-Search (Ours)", p1_dy, "#00E5FF")],
        "Sim 1: 64x64 Heterogeneous Vortex Search & Islands (Turn <= 60 deg)",
        os.path.join(out_dir, "sim1_smooth_vortex_64x64_K4.gif"),
        os.path.join(out_dir, "sim1_smooth_vortex_64x64_K4_final.png"),
        sub_steps=2, fps=16,
    )

    # Sim 2: Large-Scale 64x64 (1.92km x 1.92km) 2.5D Mountainous DEM + 3D LoS Occlusion (smooth turn <= 60 deg)
    inst2 = generate_ma_ospv_instance(
        grid_h=64, grid_w=64, horizon=75, num_agents=4, heterogeneous=True,
        cell_size=30.0, alpha=43.5, nu=125.0, obstacle_ratio=0.0,
        num_modes=5, drift_mode="uniform", drift_strength=2.0, effort_budget=4,
        sensor_gain=1.1, use_25d_dem=True, dem_relief_m=240.0,
        uav_altitude_agl=65.0, fov_half_angle_deg=68.0, max_turn_deg=60.0, seed=3101,
    )
    p2_ng, _ = solve_ngasp(inst2, ngasp_model, device, num_iters=32, num_ants=8, seed=102)
    p2_cm = solve_cmv(inst2, competitive=True)
    p2_dy, _, _ = solve_dyna_search(inst2, dyna_model, device, seed=102)
    render_threeway_smooth_gif(
        inst2,
        [("NGASP (TEVC'26)", p2_ng, "#A78BFA"), ("CMV (ESWA'26)", p2_cm, "#F59E0B"), ("DyNA-Search (Ours)", p2_dy, "#00E5FF")],
        "Sim 2: 64x64 (1.92km) 2.5D Mountainous DEM & 3D LoS (Turn <= 60 deg)",
        os.path.join(out_dir, "sim2_smooth_dem25d_64x64_K4.gif"),
        os.path.join(out_dir, "sim2_smooth_dem25d_64x64_K4_final.png"),
        sub_steps=2, fps=16,
    )

    # Sim 3: Ultra-Large 100x100 (10,000 cells, 100km x 100km) Zero-Shot Swarm (smooth turn <= 55 deg)
    inst3 = generate_ma_ospv_instance(
        grid_h=100, grid_w=100, horizon=85, num_agents=6, heterogeneous=True,
        obstacle_ratio=0.05, num_modes=6, drift_mode="shear", drift_strength=2.4,
        effort_budget=4, alpha=1.45, nu=3.8, sensor_gain=0.28, max_turn_deg=55.0, seed=3201,
    )
    p3_ng, _ = solve_ngasp(inst3, ngasp_model, device, num_iters=24, num_ants=6, seed=103)
    p3_cm = solve_cmv(inst3, competitive=True)
    p3_dy, _, _ = solve_dyna_search(inst3, dyna_model, device, num_macro_steps=6, inner_iters=4, num_ants=6, seed=103)
    render_threeway_smooth_gif(
        inst3,
        [("NGASP (TEVC'26)", p3_ng, "#A78BFA"), ("CMV (ESWA'26)", p3_cm, "#F59E0B"), ("DyNA-Search (Zero-Shot)", p3_dy, "#00E5FF")],
        "Sim 3: 100x100 (10,000 cells) Zero-Shot Maritime Swarm (Turn <= 55 deg)",
        os.path.join(out_dir, "sim3_smooth_swarm_100x100_K6.gif"),
        os.path.join(out_dir, "sim3_smooth_swarm_100x100_K6_final.png"),
        sub_steps=2, fps=18,
    )


if __name__ == "__main__":
    main()
