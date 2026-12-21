"""Generate Publication-Grade Fig. 1 Framework Diagram via Local PowerPoint COM.

Outputs (preserving the original `fig0_framework_schematic.pdf` untouched):
  - paper_eswa/figures/fig1_framework_v2.pptx  (100% natively editable PowerPoint)
  - paper_eswa/figures/fig1_framework_v2.pdf   (true vector PDF exported by PowerPoint)
  - paper_eswa/figures/fig1_framework_v2.svg   (editable vector SVG with text)
  - paper_eswa/figures/fig1_framework_v2.png   (300 dpi RGB preview)

Data provenance:
  Panel (a) uses the real Mapzen Skadi 30 m elevation patch and turn-feasible
  multi-UAV bridge repair event extracted directly from `Real-A` (crop 3,
  scenario 2, T=28, max_turn=60 deg, window [13, 20], agent 0 repaired near
  agent 2 with genuine 2.5D terrain LoS occlusion and overlapping FOVs;
  incremental evaluation matches full-horizon COS to 5.6e-16).

Visual grammar & palette harmonized from:
  - FALCON (IEEE T-RO, Fig. 2): pastel dashed module containers, saturated rounded
    header pills, white inner map cards, orthogonal dark connectors, minimalist
    quadrotor icons
  - RACER (IEEE T-RO 2023, Fig. 9): orange-dashed original vs. sky-blue solid
    candidate path overlay on one map, translucent dashed FOV footprints, hatched
    LoS occlusion
  - LRAE (IEEE RA-L 2024, Fig. 2): soft sage-green top control framing, warm peach
    planning panel, clean neutral output block
"""
from __future__ import annotations

import math
import os
import sys
from typing import List, Sequence, Tuple

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from scipy.ndimage import gaussian_filter, zoom
import win32com.client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ag_lns.env.adjoint import evaluate_cos
from ag_lns.env.real_dem import generate_real_dem_pair
from ag_lns.solvers.absrr import (
    LNSWorkspace,
    TimeStratifiedPheromone,
    WallClockBudget,
    construct_dp_warmstart_plan,
    populate_cache,
)
from ag_lns.solvers.lns_ops import (
    OP_LOCAL_FBA,
    execute_lns_operator,
    generate_candidate_windows,
)

OUT_DIR = os.path.join(ROOT, "paper_eswa", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Slide Geometry & PowerPoint COM Constants (160 mm x 108 mm -> 1:1 ESWA print)
# ---------------------------------------------------------------------------
MM_TO_PT = 72.0 / 25.4
SLIDE_W_MM = 160.0
SLIDE_H_MM = 108.0
FONT_NAME = "Arial"

MSO_SHAPE_RECTANGLE = 1
MSO_SHAPE_ROUNDED_RECTANGLE = 5
MSO_SHAPE_OVAL = 9
MSO_EDITING_AUTO = 0
MSO_SEGMENT_LINE = 0

MSO_LINE_SOLID = 1
MSO_LINE_SQUARE_DOT = 2
MSO_LINE_ROUND_DOT = 3
MSO_LINE_DASH = 4

MSO_ARROWHEAD_TRIANGLE = 2
MSO_ARROWHEAD_NARROW = 1
MSO_ARROWHEAD_MEDIUM = 2
MSO_ARROWHEAD_SHORT = 1

PP_ALIGN_LEFT = 1
PP_ALIGN_CENTER = 2
PP_ALIGN_RIGHT = 3
MSO_ANCHOR_TOP = 1
MSO_ANCHOR_MIDDLE = 3
MSO_ANCHOR_BOTTOM = 4

PP_LAYOUT_BLANK = 12
PP_SAVE_AS_PDF = 32


def mm(val: float) -> float:
    return float(val) * MM_TO_PT


def rgb(hex_str: str) -> int:
    """Convert '#RRGGBB' to PowerPoint OLE BGR integer."""
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return r + (g << 8) + (b << 16)


# Reference-matched color palette (strictly harmonized from FALCON + RACER + LRAE)
PAL = {
    "white":       "#FFFFFF",
    "ink":         "#1F2933",
    "ink_sub":     "#475569",
    "arrow_dark":  "#334155",
    "card_edge":   "#475569",
    "fixed_gray":  "#64748B",
    "fixed_fill":  "#F4F6F9",
    "fixed_edge":  "#CBD5E1",
    # LRAE Sage Green (Top LNS loop, Acceptance, Post-accept cache sync)
    "green_bg":    "#F2F8EE",
    "green_dash":  "#6CA94E",
    "green_pill":  "#4D9440",
    "green_dark":  "#2B5E22",
    # FALCON / RACER Warm Orange (Panel a, Original window)
    "orange_bg":   "#FEF5ED",
    "orange_dash": "#EA7212",
    "orange_pill": "#E8701A",
    "orange_line": "#E86414",
    "orange_dark": "#B34808",
    "win_tint":    "#FFF6EC",
    # FALCON / RACER Sky / Cerulean Blue (Panel b, Repaired path, Forward belief)
    "blue_bg":     "#EBF6FD",
    "blue_dash":   "#06A2EA",
    "blue_pill":   "#0094DC",
    "blue_line":   "#008CD6",
    "blue_dark":   "#005A8F",
    "blue_soft":   "#E4F4FD",
    # FALCON Violet / Purple (Backward adjoint refresh, UAV 2 FOV, Optional selector)
    "purple_bg":   "#F4EAF9",
    "purple_dash": "#7E36BA",
    "purple_line": "#7E36BA",
    "purple_dark": "#5A1F8A",
    # Slate (Initial plan & Best feasible plan)
    "slate_pill":  "#52657A",
    "out_bg":      "#F8FAFC",
    "out_edge":    "#2C3E50",
    # DEM Terrain Contours & LoS Occlusion
    "dem_band_1":  "#F8F9FA",
    "dem_band_2":  "#EFF2F5",
    "dem_band_3":  "#E4E8EE",
    "dem_band_4":  "#D7DDE5",
    "dem_line":    "#B2BAC6",
    "dem_index":   "#8A94A3",
    "occ_fill":    "#94A3B8",
    "occ_hatch":   "#526071",
    "turn_arc":    "#D9383A",
}


# ---------------------------------------------------------------------------
# Extract Real DEM & Turn-Feasible Bridge Repair Event
# ---------------------------------------------------------------------------
def extract_real_dem_case() -> dict:
    """Run frozen solver read-only on Real-A (crop 3, scen 2) to extract exact geometry."""
    real_inst, blind_inst = generate_real_dem_pair("Real-A", 3, 2)
    rng = np.random.default_rng(132)
    budget = WallClockBudget(3.0)
    plan = construct_dp_warmstart_plan(real_inst, max_sweeps=1, budget=budget)
    populate_cache(real_inst, plan)
    ws = LNSWorkspace.from_plan(real_inst, plan)
    phero = TimeStratifiedPheromone(real_inst)
    cands = generate_candidate_windows(real_inst, plan, window_len=8, max_pairs=3)

    cand = None
    for cw in cands:
        if cw.is_bridge and cw.agent_b < 0 and cw.agent_a == 0 and cw.t_a == 13 and cw.t_b == 21:
            for ti in (0, 1, 2):
                c_try, _, _ = execute_lns_operator(
                    real_inst, ws, plan, phero, OP_LOCAL_FBA, cw, ti, rng, budget
                )
                if ti == 1:
                    cand = c_try
            break

    assert cand is not None, "Expected real DEM bridge candidate not found."
    full_old = float(evaluate_cos(real_inst, plan.paths, plan.efforts))
    full_new = float(evaluate_cos(real_inst, cand.paths, cand.efforts))
    inc_err = abs(full_new - float(cand.cos))
    assert inc_err < 1e-14, f"Incremental eval mismatch: {inc_err}"

    H, W = real_inst.grid_h, real_inst.grid_w
    elev = real_inst.elevation.reshape(H, W).astype(np.float64)

    k1, k2 = 0, 2
    ta, tb = 13, 20  # exact departure (17,14) and rejoin (23,21)
    t_snap = 18      # snapshot time with overlapping FOVs + canyon LoS occlusion

    p1_old = [(int(s // W), int(s % W)) for s in plan.paths[k1]]
    p1_new = [(int(s // W), int(s % W)) for s in cand.paths[k1]]
    p2 = [(int(s // W), int(s % W)) for s in plan.paths[k2]]

    rtbl1 = real_inst.agent_tables(k1)
    btbl1 = blind_inst.agent_tables(k1)
    rtbl2 = real_inst.agent_tables(k2)

    s1 = int(cand.paths[k1, t_snap])
    s2 = int(plan.paths[k2, t_snap])

    vis1_idx = set(rtbl1.vis_nbrs[s1, :rtbl1.vis_deg[s1]].tolist())
    fvis1_idx = set(btbl1.vis_nbrs[s1, :btbl1.vis_deg[s1]].tolist())
    vis2_idx = set(rtbl2.vis_nbrs[s2, :rtbl2.vis_deg[s2]].tolist())
    occ1_idx = fvis1_idx - vis1_idx

    def mask_from_cells(cells: set[int]) -> np.ndarray:
        m = np.zeros((H, W), dtype=np.float64)
        for c in cells:
            m[c // W, c % W] = 1.0
        return m

    return {
        "elev": elev,
        "H": H,
        "W": W,
        "p1_old": p1_old,
        "p1_new": p1_new,
        "p2": p2,
        "ta": ta,
        "tb": tb,
        "t_snap": t_snap,
        "max_turn_deg": float(real_inst.max_turn_deg),
        "vis1_mask": mask_from_cells(vis1_idx),
        "occ1_mask": mask_from_cells(occ1_idx),
        "vis2_mask": mask_from_cells(vis2_idx),
        "ov_count": len(vis1_idx & vis2_idx),
        "occ_count": len(occ1_idx),
        "dJ": full_new - full_old,
        "inc_err": inc_err,
    }


# ---------------------------------------------------------------------------
# Pure Geometry Helpers (Contours, Mask Polygons, Clipping, Hatches)
# ---------------------------------------------------------------------------
def simplify_polyline(pts: np.ndarray, eps: float = 0.08) -> np.ndarray:
    if len(pts) <= 2:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        dists = np.linalg.norm(pts - a, axis=1)
    else:
        t = np.clip(np.dot(pts - a, ab) / denom, 0.0, 1.0)
        proj = a + t[:, None] * ab
        dists = np.linalg.norm(pts - proj, axis=1)
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = simplify_polyline(pts[: idx + 1], eps)
        right = simplify_polyline(pts[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clip_polygon_rect(
    pts: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float
) -> np.ndarray:
    poly = [tuple(p) for p in pts]

    def clip_edge(p_list, inside_fn, intersect_fn):
        if not p_list:
            return []
        out = []
        s = p_list[-1]
        s_in = inside_fn(s)
        for e in p_list:
            e_in = inside_fn(e)
            if e_in:
                if not s_in:
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif s_in:
                out.append(intersect_fn(s, e))
            s, s_in = e, e_in
        return out

    def ix_x(x_val):
        def fn(a, b):
            t = (x_val - a[0]) / (b[0] - a[0] + 1e-12)
            return (x_val, a[1] + t * (b[1] - a[1]))
        return fn

    def ix_y(y_val):
        def fn(a, b):
            t = (y_val - a[1]) / (b[1] - a[1] + 1e-12)
            return (a[0] + t * (b[0] - a[0]), y_val)
        return fn

    poly = clip_edge(poly, lambda p: p[0] >= xmin, ix_x(xmin))
    poly = clip_edge(poly, lambda p: p[0] <= xmax, ix_x(xmax))
    poly = clip_edge(poly, lambda p: p[1] >= ymin, ix_y(ymin))
    poly = clip_edge(poly, lambda p: p[1] <= ymax, ix_y(ymax))
    return np.array(poly, dtype=np.float64) if poly else np.empty((0, 2))


def clip_polyline_rect(
    pts: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float
) -> List[np.ndarray]:
    pieces: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []

    def clip_seg(x0, y0, x1, y1):
        dx, dy = x1 - x0, y1 - y0
        p = [-dx, dx, -dy, dy]
        q = [x0 - xmin, xmax - x0, y0 - ymin, ymax - y0]
        u1, u2 = 0.0, 1.0
        for pi, qi in zip(p, q):
            if abs(pi) < 1e-12:
                if qi < 0:
                    return None
            else:
                t = qi / pi
                if pi < 0:
                    u1 = max(u1, t)
                else:
                    u2 = min(u2, t)
        if u1 > u2:
            return None
        return (x0 + u1 * dx, y0 + u1 * dy), (x0 + u2 * dx, y0 + u2 * dy)

    for i in range(len(pts) - 1):
        res = clip_seg(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1])
        if res is None:
            if len(cur) >= 2:
                pieces.append(cur)
            cur = []
        else:
            a, b = res
            if cur and math.hypot(cur[-1][0] - a[0], cur[-1][1] - a[1]) < 1e-6:
                cur.append(b)
            else:
                if len(cur) >= 2:
                    pieces.append(cur)
                cur = [a, b]
    if len(cur) >= 2:
        pieces.append(cur)
    return [np.array(p, dtype=np.float64) for p in pieces]


def extract_mask_polygons(
    mask: np.ndarray, cmin: float, cmax: float, rmin: float, rmax: float, smooth: float = 0.50
) -> List[np.ndarray]:
    up = 4
    H, W = mask.shape
    c0 = max(0, int(math.floor(cmin)) - 1)
    c1 = min(W, int(math.ceil(cmax)) + 2)
    r0 = max(0, int(math.floor(rmin)) - 1)
    r1 = min(H, int(math.ceil(rmax)) + 2)
    sub = mask[r0:r1, c0:c1]
    sub_up = zoom(sub, up, order=1)
    sub_sm = gaussian_filter(sub_up, sigma=smooth * up)

    xs = np.linspace(c0, c1 - 1, sub_sm.shape[1])
    ys = np.linspace(r0, r1 - 1, sub_sm.shape[0])
    fig, ax = plt.subplots()
    cs = ax.contour(xs, ys, sub_sm, levels=[0.46])
    polys: List[np.ndarray] = []
    for seg in cs.allsegs[0]:
        if len(seg) < 6:
            continue
        clipped = clip_polygon_rect(seg, cmin, cmax, rmin, rmax)
        if len(clipped) >= 3 and polygon_area(clipped) > 1.2:
            simp = simplify_polyline(clipped, eps=0.07)
            if len(simp) >= 3:
                polys.append(simp)
    plt.close(fig)
    return polys


def extract_dem_contours(
    elev: np.ndarray, cmin: float, cmax: float, rmin: float, rmax: float, levels: Sequence[float]
) -> Tuple[List[Tuple[float, List[np.ndarray]]], List[Tuple[int, List[np.ndarray]]]]:
    H, W = elev.shape
    elev_sm = gaussian_filter(elev, sigma=0.75)
    xs = np.arange(W, dtype=np.float64)
    ys = np.arange(H, dtype=np.float64)

    fig, ax = plt.subplots()
    cs = ax.contour(xs, ys, elev_sm, levels=levels)
    lines_out: List[Tuple[float, List[np.ndarray]]] = []
    for lvl, segs in zip(levels, cs.allsegs):
        clipped_segs: List[np.ndarray] = []
        for seg in segs:
            for piece in clip_polyline_rect(seg, cmin, cmax, rmin, rmax):
                if len(piece) >= 2:
                    simp = simplify_polyline(piece, eps=0.06)
                    if len(simp) >= 2:
                        clipped_segs.append(simp)
        lines_out.append((float(lvl), clipped_segs))

    band_lvls = np.linspace(float(levels[0]), float(levels[-1]), 5)
    bands_out: List[Tuple[int, List[np.ndarray]]] = []
    for bi in range(4):
        lo = band_lvls[bi]
        c0 = max(0, int(math.floor(cmin)))
        c1 = min(W - 1, int(math.ceil(cmax)))
        r0 = max(0, int(math.floor(rmin)))
        r1 = min(H - 1, int(math.ceil(rmax)))
        crop = elev_sm[r0 : r1 + 1, c0 : c1 + 1]
        up = 3
        crop_up = zoom(crop, up, order=1)
        pad = np.full((crop_up.shape[0] + 2, crop_up.shape[1] + 2), lo - 100.0)
        pad[1:-1, 1:-1] = crop_up
        px = np.concatenate([[c0 - 0.5], np.linspace(c0, c1, crop_up.shape[1]), [c1 + 0.5]])
        py = np.concatenate([[r0 - 0.5], np.linspace(r0, r1, crop_up.shape[0]), [r1 + 0.5]])
        cb = ax.contour(px, py, pad, levels=[lo])
        bpolys = []
        for seg in cb.allsegs[0]:
            clipped = clip_polygon_rect(seg, cmin, cmax, rmin, rmax)
            if len(clipped) >= 3 and polygon_area(clipped) > 1.0:
                simp = simplify_polyline(clipped, eps=0.08)
                if len(simp) >= 3:
                    bpolys.append(simp)
        bands_out.append((bi, bpolys))

    plt.close(fig)
    return lines_out, bands_out


def hatch_polygon_lines(
    poly: np.ndarray, spacing: float = 0.72
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    if len(poly) < 3:
        return []
    c45 = math.sqrt(0.5)
    R = np.array([[c45, c45], [-c45, c45]])
    rot = poly @ R.T
    ymin, ymax = float(rot[:, 1].min()), float(rot[:, 1].max())
    segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    n = len(rot)
    y = ymin + spacing * 0.5
    while y < ymax:
        xs: List[float] = []
        for i in range(n):
            p1, p2 = rot[i], rot[(i + 1) % n]
            if (p1[1] <= y < p2[1]) or (p2[1] <= y < p1[1]):
                t = (y - p1[1]) / (p2[1] - p1[1])
                xs.append(float(p1[0] + t * (p2[0] - p1[0])))
        xs.sort()
        for j in range(0, len(xs) - 1, 2):
            if xs[j + 1] - xs[j] > 0.15:
                q1 = np.array([xs[j], y]) @ R
                q2 = np.array([xs[j + 1], y]) @ R
                segs.append(((float(q1[0]), float(q1[1])), (float(q2[0]), float(q2[1]))))
        y += spacing
    return segs


# ---------------------------------------------------------------------------
# PowerPoint COM Drawing Primitives (zero vertical-anchor drift)
# ---------------------------------------------------------------------------
class PPTCanvas:
    def __init__(self, slide):
        self.slide = slide

    def rect(
        self,
        x_mm: float,
        y_mm: float,
        w_mm: float,
        h_mm: float,
        *,
        rounded: bool = True,
        radius: float = 0.10,
        fill: str | None = "#FFFFFF",
        fill_transp: float = 0.0,
        edge: str | None = "#334155",
        edge_w: float = 1.0,
        dash: int = MSO_LINE_SOLID,
    ):
        kind = MSO_SHAPE_ROUNDED_RECTANGLE if rounded else MSO_SHAPE_RECTANGLE
        shp = self.slide.Shapes.AddShape(kind, mm(x_mm), mm(y_mm), mm(w_mm), mm(h_mm))
        if rounded:
            shp.Adjustments[1] = radius
        if fill is None:
            shp.Fill.Visible = False
        else:
            shp.Fill.Visible = True
            shp.Fill.Solid()
            shp.Fill.ForeColor.RGB = rgb(fill)
            if fill_transp > 0:
                shp.Fill.Transparency = fill_transp
        if edge is None:
            shp.Line.Visible = False
        else:
            shp.Line.Visible = True
            shp.Line.ForeColor.RGB = rgb(edge)
            shp.Line.Weight = edge_w
            shp.Line.DashStyle = dash
        return shp

    def circle(
        self,
        cx_mm: float,
        cy_mm: float,
        r_mm: float,
        *,
        fill: str | None = "#FFFFFF",
        fill_transp: float = 0.0,
        edge: str | None = "#1F2933",
        edge_w: float = 1.0,
        dash: int = MSO_LINE_SOLID,
    ):
        shp = self.slide.Shapes.AddShape(
            MSO_SHAPE_OVAL, mm(cx_mm - r_mm), mm(cy_mm - r_mm), mm(2 * r_mm), mm(2 * r_mm)
        )
        if fill is None:
            shp.Fill.Visible = False
        else:
            shp.Fill.Visible = True
            shp.Fill.Solid()
            shp.Fill.ForeColor.RGB = rgb(fill)
            if fill_transp > 0:
                shp.Fill.Transparency = fill_transp
        if edge is None:
            shp.Line.Visible = False
        else:
            shp.Line.Visible = True
            shp.Line.ForeColor.RGB = rgb(edge)
            shp.Line.Weight = edge_w
            shp.Line.DashStyle = dash
        return shp

    def line(
        self,
        x1_mm: float,
        y1_mm: float,
        x2_mm: float,
        y2_mm: float,
        *,
        color: str = "#334155",
        weight: float = 1.1,
        dash: int = MSO_LINE_SOLID,
        end_arrow: bool = False,
        start_arrow: bool = False,
        arrow_len: int = MSO_ARROWHEAD_SHORT,
        arrow_wid: int = MSO_ARROWHEAD_NARROW,
        transp: float = 0.0,
    ):
        shp = self.slide.Shapes.AddLine(mm(x1_mm), mm(y1_mm), mm(x2_mm), mm(y2_mm))
        shp.Line.ForeColor.RGB = rgb(color)
        shp.Line.Weight = weight
        shp.Line.DashStyle = dash
        if transp > 0:
            shp.Line.Transparency = transp
        if end_arrow:
            shp.Line.EndArrowheadStyle = MSO_ARROWHEAD_TRIANGLE
            shp.Line.EndArrowheadLength = arrow_len
            shp.Line.EndArrowheadWidth = arrow_wid
        if start_arrow:
            shp.Line.BeginArrowheadStyle = MSO_ARROWHEAD_TRIANGLE
            shp.Line.BeginArrowheadLength = arrow_len
            shp.Line.BeginArrowheadWidth = arrow_wid
        return shp

    def polyline(
        self,
        pts_mm: Sequence[Tuple[float, float]],
        *,
        closed: bool = False,
        fill: str | None = None,
        fill_transp: float = 0.0,
        color: str | None = "#334155",
        weight: float = 1.2,
        dash: int = MSO_LINE_SOLID,
        end_arrow: bool = False,
        arrow_len: int = MSO_ARROWHEAD_SHORT,
        arrow_wid: int = MSO_ARROWHEAD_NARROW,
        line_transp: float = 0.0,
    ):
        if len(pts_mm) < 2:
            return None
        ff = self.slide.Shapes.BuildFreeform(
            MSO_EDITING_AUTO, mm(pts_mm[0][0]), mm(pts_mm[0][1])
        )
        for x, y in pts_mm[1:]:
            ff.AddNodes(MSO_SEGMENT_LINE, MSO_EDITING_AUTO, mm(x), mm(y))
        if closed:
            ff.AddNodes(MSO_SEGMENT_LINE, MSO_EDITING_AUTO, mm(pts_mm[0][0]), mm(pts_mm[0][1]))
        shp = ff.ConvertToShape()
        if fill is None or not closed:
            shp.Fill.Visible = False
        else:
            shp.Fill.Visible = True
            shp.Fill.Solid()
            shp.Fill.ForeColor.RGB = rgb(fill)
            if fill_transp > 0:
                shp.Fill.Transparency = fill_transp
        if color is None:
            shp.Line.Visible = False
        else:
            shp.Line.Visible = True
            shp.Line.ForeColor.RGB = rgb(color)
            shp.Line.Weight = weight
            shp.Line.DashStyle = dash
            if line_transp > 0:
                shp.Line.Transparency = line_transp
            if end_arrow and not closed:
                shp.Line.EndArrowheadStyle = MSO_ARROWHEAD_TRIANGLE
                shp.Line.EndArrowheadLength = arrow_len
                shp.Line.EndArrowheadWidth = arrow_wid
        return shp

    def text_runs(
        self,
        x_mm: float,
        y_mm: float,
        w_mm: float,
        h_mm: float,
        runs: Sequence[Tuple[str, dict]],
        *,
        align: int = PP_ALIGN_CENTER,
        valign: int = MSO_ANCHOR_MIDDLE,
        fill: str | None = None,
        fill_transp: float = 0.0,
        edge: str | None = None,
        edge_w: float = 0.75,
        dash: int = MSO_LINE_SOLID,
        rounded: bool = False,
        radius: float = 0.16,
        pad_lr: float = 0.8,
        pad_tb: float = 0.0,
        word_wrap: bool = True,
    ):
        """Create a rectangle/pill with exact zero-drift vertical centering & rich runs."""
        shp = self.rect(
            x_mm, y_mm, w_mm, h_mm,
            rounded=rounded, radius=radius,
            fill=fill, fill_transp=fill_transp,
            edge=edge, edge_w=edge_w, dash=dash,
        )
        # Use TextFrame2 for exact margin & vertical anchor control (avoids AddTextbox drift)
        tf2 = shp.TextFrame2
        tf2.WordWrap = -1 if word_wrap else 0
        tf2.AutoSize = 0
        tf2.MarginLeft = pad_lr
        tf2.MarginRight = pad_lr
        tf2.MarginTop = pad_tb
        tf2.MarginBottom = pad_tb
        tf2.VerticalAnchor = valign

        tf = shp.TextFrame
        full_text = "".join(r[0] for r in runs)
        tr = tf.TextRange
        tr.Text = full_text
        tr.ParagraphFormat.Alignment = align
        tr.Font.Name = FONT_NAME

        pos = 1
        for seg_txt, style in runs:
            n = len(seg_txt)
            if n == 0:
                continue
            cr = tr.Characters(pos, n)
            cr.Font.Name = style.get("font", FONT_NAME)
            cr.Font.Size = style.get("size", 8.5)
            cr.Font.Bold = -1 if style.get("bold", False) else 0
            cr.Font.Italic = -1 if style.get("italic", False) else 0
            cr.Font.Color.RGB = rgb(style.get("color", PAL["ink"]))
            if style.get("sub", False):
                cr.Font.Subscript = -1
            if style.get("sup", False):
                cr.Font.Superscript = -1
            pos += n
        return shp

    def quadrotor_icon(self, cx_mm: float, cy_mm: float, scale: float, color: str):
        """Draw a crisp FALCON-style minimalist quadrotor icon natively in PowerPoint."""
        d = 1.65 * scale
        r_rot = 0.86 * scale
        r_hub = 0.60 * scale
        self.line(cx_mm - d, cy_mm - d, cx_mm + d, cy_mm + d, color=PAL["ink"], weight=1.15)
        self.line(cx_mm - d, cy_mm + d, cx_mm + d, cy_mm - d, color=PAL["ink"], weight=1.15)
        for sx in (-1, 1):
            for sy in (-1, 1):
                self.circle(
                    cx_mm + sx * d, cy_mm + sy * d, r_rot,
                    fill="#FFFFFF", fill_transp=0.12, edge=color, edge_w=0.95
                )
        self.circle(cx_mm, cy_mm, r_hub, fill=color, edge=PAL["ink"], edge_w=0.75)

    def directional_chevron(
        self, x0: float, y0: float, x1: float, y1: float, frac: float, color: str, size_mm: float = 1.45
    ):
        """Place a clean tiny directional arrowhead along a path segment to clarify travel direction."""
        mx = x0 + frac * (x1 - x0)
        my = y0 + frac * (y1 - y0)
        ang = math.atan2(y1 - y0, x1 - x0)
        a_l = ang + math.radians(150)
        a_r = ang - math.radians(150)
        tip = (mx + 0.45 * size_mm * math.cos(ang), my + 0.45 * size_mm * math.sin(ang))
        p_l = (mx + size_mm * math.cos(a_l), my + size_mm * math.sin(a_l))
        p_r = (mx + size_mm * math.cos(a_r), my + size_mm * math.sin(a_r))
        self.polyline([p_l, tip, p_r], closed=True, fill=color, color=color, weight=0.4)


# ---------------------------------------------------------------------------
# Build Complete Fig. 1 Slide
# ---------------------------------------------------------------------------
def build_fig1_powerpoint() -> None:
    print("[Fig1-PPT] Extracting real DEM & feasible bridge repair event (Real-A c3 s2)...")
    case = extract_real_dem_case()
    print(
        f"  Real-A c3 s2 verified: win=[{case['ta']},{case['tb']}], "
        f"ov={case['ov_count']} cells, occ={case['occ_count']} cells, "
        f"dJ={case['dJ']:+.5f}, inc_err={case['inc_err']:.2e}"
    )

    ppt = win32com.client.Dispatch("PowerPoint.Application")
    pres = ppt.Presentations.Add(WithWindow=False)
    try:
        pres.PageSetup.SlideWidth = mm(SLIDE_W_MM)
        pres.PageSetup.SlideHeight = mm(SLIDE_H_MM)
        slide = pres.Slides.Add(1, PP_LAYOUT_BLANK)
        cv = PPTCanvas(slide)

        # Pure white background
        cv.rect(0, 0, SLIDE_W_MM, SLIDE_H_MM, rounded=False, fill=PAL["white"], edge=None)

        # =====================================================================
        # TOP (~21%): Concise LNS Iterative Main Loop (LRAE / FALCON style)
        # =====================================================================
        cv.rect(
            2.0, 1.8, 126.4, 22.8,
            rounded=True, radius=0.14,
            fill=PAL["green_bg"], edge=PAL["green_dash"],
            edge_w=1.15, dash=MSO_LINE_DASH,
        )
        cv.text_runs(
            3.8, 2.8, 28.0, 4.8,
            [("Anytime LNS loop", {"size": 8.0, "bold": True, "color": PAL["green_dark"]})],
            align=PP_ALIGN_LEFT, word_wrap=False,
        )

        # 4 Main pipeline pills (single-line, 8.3–8.5 pt bold)
        py, ph = 10.6, 7.6
        p1 = (3.8,   py, 21.0, ph)   # Initial plan
        p2 = (29.4,  py, 38.6, ph)   # Select operator & window
        p3 = (72.6,  py, 28.0, ph)   # Repair & evaluate
        p4 = (105.2, py, 21.4, ph)   # Acceptance

        # Optional outer selector pill (centered cleanly above p2, generous gap from title!)
        opt_w, opt_h = 50.5, 4.8
        opt_x = 34.8
        opt_y = 3.0
        cv.text_runs(
            opt_x, opt_y, opt_w, opt_h,
            [("Optional: adaptive / learned selector", {"size": 7.7, "color": PAL["purple_dark"]})],
            fill=PAL["purple_bg"], edge=PAL["purple_dash"],
            edge_w=0.95, dash=MSO_LINE_DASH, rounded=True, radius=0.48, word_wrap=False,
        )
        # Clean vertical dashed connector into Select operator & window
        x_opt_arr = p2[0] + p2[2] / 2
        cv.line(
            x_opt_arr, opt_y + opt_h, x_opt_arr, py,
            color=PAL["purple_dash"], weight=0.95, dash=MSO_LINE_DASH,
            end_arrow=True, arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )

        cv.text_runs(
            *p1, [("Initial plan", {"size": 8.5, "bold": True, "color": PAL["white"]})],
            fill=PAL["slate_pill"], edge=None, rounded=True, radius=0.26, word_wrap=False,
        )
        cv.text_runs(
            *p2, [("Select operator & window", {"size": 8.3, "bold": True, "color": PAL["white"]})],
            fill=PAL["blue_pill"], edge=None, rounded=True, radius=0.26, word_wrap=False,
        )
        cv.text_runs(
            *p3, [("Repair & evaluate", {"size": 8.4, "bold": True, "color": PAL["white"]})],
            fill=PAL["orange_pill"], edge=None, rounded=True, radius=0.26, word_wrap=False,
        )
        cv.text_runs(
            *p4, [("Acceptance", {"size": 8.5, "bold": True, "color": PAL["white"]})],
            fill=PAL["green_pill"], edge=None, rounded=True, radius=0.26, word_wrap=False,
        )

        ym = py + ph / 2
        for a_box, b_box in [(p1, p2), (p2, p3), (p3, p4)]:
            cv.line(
                a_box[0] + a_box[2], ym, b_box[0], ym,
                color=PAL["arrow_dark"], weight=1.15, end_arrow=True,
                arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
            )

        # Clean iteration return loop underneath
        x_acc_c = p4[0] + p4[2] / 2
        x_sel_c = p2[0] + p2[2] / 2
        y_loop = 21.8
        cv.polyline(
            [(x_acc_c, py + ph), (x_acc_c, y_loop), (x_sel_c, y_loop), (x_sel_c, py + ph)],
            color=PAL["arrow_dark"], weight=1.1, end_arrow=True,
            arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        cv.text_runs(
            (x_sel_c + x_acc_c) / 2 - 20.0, y_loop - 2.1, 40.0, 4.2,
            [("Iterate within time budget", {"size": 7.8, "italic": True, "color": PAL["ink_sub"]})],
            fill=PAL["green_bg"], edge=None, pad_lr=0.4, word_wrap=False,
        )

        # Separate Best feasible plan output box on far right (clean Stop label ABOVE arrow)
        out_box = (135.2, 9.2, 22.8, 10.4)
        cv.line(
            p4[0] + p4[2], ym, out_box[0], ym,
            color=PAL["arrow_dark"], weight=1.2, end_arrow=True,
            arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        cv.text_runs(
            127.0, ym - 4.7, 8.0, 3.8,
            [("Stop", {"size": 7.6, "color": PAL["ink_sub"]})],
            word_wrap=False,
        )
        cv.text_runs(
            *out_box,
            [("Best feasible\nplan", {"size": 8.5, "bold": True, "color": PAL["ink"]})],
            fill=PAL["out_bg"], edge=PAL["out_edge"], edge_w=1.25, rounded=True, radius=0.18,
        )

        # Clean orthogonal downward dashed connectors linking `Repair & evaluate` -> (a) & (b)
        x_rep_c = p3[0] + p3[2] / 2
        y_bus = 26.4
        cv.line(x_rep_c, 24.6, x_rep_c, y_bus, color=PAL["orange_dash"], weight=1.05, dash=MSO_LINE_DASH)
        cv.polyline(
            [(x_rep_c, y_bus), (40.5, y_bus), (40.5, 28.6)],
            color=PAL["orange_dash"], weight=1.05, dash=MSO_LINE_DASH,
            end_arrow=True, arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        cv.polyline(
            [(x_rep_c, y_bus), (119.5, y_bus), (119.5, 28.6)],
            color=PAL["blue_dash"], weight=1.05, dash=MSO_LINE_DASH,
            end_arrow=True, arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )

        # =====================================================================
        # BOTTOM-LEFT (~79%): (a) Local trajectory repair (Spatial, Real-A DEM)
        # =====================================================================
        ax_x, ax_y, ax_w, ax_h = 2.0, 28.6, 76.5, 77.4
        cv.rect(
            ax_x, ax_y, ax_w, ax_h,
            rounded=True, radius=0.055,
            fill=PAL["orange_bg"], edge=PAL["orange_dash"],
            edge_w=1.2, dash=MSO_LINE_DASH,
        )
        cv.text_runs(
            ax_x + 2.0, ax_y + 1.6, ax_w - 4.0, 5.9,
            [("(a) Local trajectory repair", {"size": 9.0, "bold": True, "color": PAL["white"]})],
            fill=PAL["orange_pill"], edge=None, rounded=True, radius=0.28, word_wrap=False,
        )

        # Inner pure white DEM map card
        mx, my, mw, mh = ax_x + 2.0, ax_y + 8.7, ax_w - 4.0, 54.4
        cv.rect(mx, my, mw, mh, rounded=True, radius=0.03, fill=PAL["white"], edge=PAL["card_edge"], edge_w=0.85)

        cmin, cmax = 9.8, 25.8
        rmin, rmax = 14.0, 26.0
        inner_pad = 0.6

        def g2mm(c: float, r: float) -> Tuple[float, float]:
            px = (mx + inner_pad) + (c - cmin) / (cmax - cmin) * (mw - 2 * inner_pad)
            py_ = (my + inner_pad) + (r - rmin) / (rmax - rmin) * (mh - 2 * inner_pad)
            return px, py_

        # 1. Real DEM topographic shading bands + crisp light-gray contours
        elev = case["elev"]
        c0i, c1i = int(math.floor(cmin)), int(math.ceil(cmax))
        r0i, r1i = int(math.floor(rmin)), int(math.ceil(rmax))
        e_crop = elev[r0i : r1i + 1, c0i : c1i + 1]
        lvls = np.linspace(float(e_crop.min()) + 35.0, float(e_crop.max()) - 35.0, 10)
        contour_lines, elev_bands = extract_dem_contours(elev, cmin, cmax, rmin, rmax, lvls)

        band_cols = [PAL["dem_band_1"], PAL["dem_band_2"], PAL["dem_band_3"], PAL["dem_band_4"]]
        for bi, bpolys in elev_bands:
            for poly in bpolys:
                pts = [g2mm(p[0], p[1]) for p in poly]
                cv.polyline(pts, closed=True, fill=band_cols[bi], color=None)

        for idx_l, (_, segs) in enumerate(contour_lines):
            is_idx = (idx_l % 3 == 0)
            col = PAL["dem_index"] if is_idx else PAL["dem_line"]
            wt = 0.62 if is_idx else 0.40
            for seg in segs:
                pts = [g2mm(p[0], p[1]) for p in seg]
                cv.polyline(pts, closed=False, color=col, weight=wt)

        # 2. Semi-transparent real DEM FOV footprints & Terrain LoS occlusion
        vis1_polys = extract_mask_polygons(case["vis1_mask"], cmin, cmax, rmin, rmax, smooth=0.50)
        vis2_polys = extract_mask_polygons(case["vis2_mask"], cmin, cmax, rmin, rmax, smooth=0.50)
        occ1_polys = extract_mask_polygons(case["occ1_mask"], cmin, cmax, rmin, rmax, smooth=0.50)

        for poly in occ1_polys:
            pts = [g2mm(p[0], p[1]) for p in poly]
            cv.polyline(
                pts, closed=True, fill=PAL["occ_fill"], fill_transp=0.70,
                color=PAL["occ_hatch"], weight=0.65, dash=MSO_LINE_SQUARE_DOT, line_transp=0.25,
            )
            for s1_pt, s2_pt in hatch_polygon_lines(poly, spacing=0.75):
                p_a = g2mm(*s1_pt)
                p_b = g2mm(*s2_pt)
                cv.line(p_a[0], p_a[1], p_b[0], p_b[1], color=PAL["occ_hatch"], weight=0.38, transp=0.50)

        for poly in vis2_polys:
            pts = [g2mm(p[0], p[1]) for p in poly]
            cv.polyline(
                pts, closed=True, fill=PAL["purple_line"], fill_transp=0.76,
                color=PAL["purple_line"], weight=0.85, dash=MSO_LINE_DASH,
            )

        for poly in vis1_polys:
            pts = [g2mm(p[0], p[1]) for p in poly]
            cv.polyline(
                pts, closed=True, fill=PAL["blue_line"], fill_transp=0.72,
                color=PAL["blue_line"], weight=0.90, dash=MSO_LINE_DASH,
            )

        # 3. Discrete real trajectories
        ta, tb, t_snap = case["ta"], case["tb"], case["t_snap"]
        p1_old, p1_new, p2 = case["p1_old"], case["p1_new"], case["p2"]

        # Unmodified UAV 2 path (t=14..21)
        u2_pts = [g2mm(p2[t][1], p2[t][0]) for t in range(14, 22)]
        cv.polyline(u2_pts, color=PAL["fixed_gray"], weight=1.35)
        for t in range(14, 22):
            if t == t_snap:
                continue
            cx_, cy_ = g2mm(p2[t][1], p2[t][0])
            cv.circle(cx_, cy_, 0.65, fill=PAL["white"], edge=PAL["fixed_gray"], edge_w=0.85)

        # Unmodified UAV 1 prefix & suffix
        pre_pts = [g2mm(p1_old[t][1], p1_old[t][0]) for t in range(10, ta + 1)]
        suf_pts = [g2mm(p1_old[t][1], p1_old[t][0]) for t in range(tb, 24)]
        cv.polyline(pre_pts, color=PAL["fixed_gray"], weight=1.65)
        cv.polyline(suf_pts, color=PAL["fixed_gray"], weight=1.65)
        # Tiny directional chevron on UAV 1 prefix showing forward flight direction
        cv.directional_chevron(*pre_pts[1], *pre_pts[2], 0.55, PAL["fixed_gray"], size_mm=1.6)
        for t in list(range(11, ta)) + list(range(tb + 1, 23)):
            cx_, cy_ = g2mm(p1_old[t][1], p1_old[t][0])
            cv.circle(cx_, cy_, 0.65, fill=PAL["fixed_gray"], edge=PAL["white"], edge_w=0.5)

        # Original UAV 1 segment on [t_a, t_b] -> ORANGE DASHED (RACER Fig. 9)
        old_pts = [g2mm(p1_old[t][1], p1_old[t][0]) for t in range(ta, tb + 1)]
        cv.polyline(old_pts, color=PAL["orange_line"], weight=1.85, dash=MSO_LINE_DASH)
        cv.directional_chevron(*old_pts[1], *old_pts[2], 0.55, PAL["orange_line"], size_mm=1.65)
        for t in range(ta + 1, tb):
            cx_, cy_ = g2mm(p1_old[t][1], p1_old[t][0])
            cv.circle(cx_, cy_, 0.80, fill=PAL["white"], edge=PAL["orange_line"], edge_w=1.0)

        # Candidate repaired UAV 1 segment on [t_a, t_b] -> SKY-BLUE SOLID (RACER Fig. 9)
        new_pts = [g2mm(p1_new[t][1], p1_new[t][0]) for t in range(ta, tb + 1)]
        cv.polyline(new_pts, color=PAL["blue_line"], weight=2.05)
        cv.directional_chevron(*new_pts[2], *new_pts[3], 0.55, PAL["blue_line"], size_mm=1.7)
        for t in range(ta + 1, tb):
            if t == t_snap:
                continue
            cx_, cy_ = g2mm(p1_new[t][1], p1_new[t][0])
            cv.circle(cx_, cy_, 0.85, fill=PAL["blue_line"], edge=PAL["ink"], edge_w=0.65)

        # 4. Seam heading-turn angle arcs (exact 45 deg <= 60 deg)
        def draw_turn_arc(p_prev, p_cur, p_next, arc_r_mm: float = 5.2, ext_mm: float = 7.4):
            x0, y0 = g2mm(p_prev[1], p_prev[0])
            x1, y1 = g2mm(p_cur[1], p_cur[0])
            x2, y2 = g2mm(p_next[1], p_next[0])
            ang1 = math.atan2(y1 - y0, x1 - x0)
            ang2 = math.atan2(y2 - y1, x2 - x1)
            cv.line(
                x1, y1,
                x1 + ext_mm * math.cos(ang1), y1 + ext_mm * math.sin(ang1),
                color=PAL["turn_arc"], weight=0.85, dash=MSO_LINE_ROUND_DOT,
            )
            da = (ang2 - ang1 + math.pi) % (2 * math.pi) - math.pi
            arc_pts = [
                (x1 + arc_r_mm * math.cos(ang1 + da * s), y1 + arc_r_mm * math.sin(ang1 + da * s))
                for s in np.linspace(0.0, 1.0, 14)
            ]
            cv.polyline(arc_pts, color=PAL["turn_arc"], weight=1.2)

        draw_turn_arc(p1_new[ta - 1], p1_new[ta], p1_new[ta + 1], arc_r_mm=5.4, ext_mm=7.6)
        draw_turn_arc(p1_new[tb - 2], p1_new[tb - 1], p1_new[tb], arc_r_mm=4.3, ext_mm=6.2)

        # 5. Window endpoint nodes t_a and t_b
        xa_mm, ya_mm = g2mm(p1_new[ta][1], p1_new[ta][0])
        xb_mm, yb_mm = g2mm(p1_new[tb][1], p1_new[tb][0])
        cv.circle(xa_mm, ya_mm, 1.45, fill=PAL["white"], edge=PAL["ink"], edge_w=1.5)
        cv.circle(xb_mm, yb_mm, 1.45, fill=PAL["white"], edge=PAL["ink"], edge_w=1.5)

        # 6. Minimalist FALCON quadrotor icons at snapshot t_snap=18
        u1x, u1y = g2mm(p1_new[t_snap][1], p1_new[t_snap][0])
        u2x, u2y = g2mm(p2[t_snap][1], p2[t_snap][0])
        cv.quadrotor_icon(u1x, u1y, scale=0.90, color=PAL["blue_line"])
        cv.quadrotor_icon(u2x, u2y, scale=0.90, color=PAL["purple_line"])

        # 7. Zero-overlap crisp labels inside map card
        # High ridge (clean open contour zone below t_a and above UAV 2, zero collision!)
        cv.text_runs(
            mx + 1.4, my + 20.6, 16.5, 4.4,
            [("High ridge", {"size": 7.6, "bold": True, "color": PAL["ink_sub"]})],
            align=PP_ALIGN_LEFT, fill=PAL["white"], fill_transp=0.18, rounded=True, radius=0.25,
            word_wrap=False,
        )
        # Real-A DEM provenance (clean single line, bottom-left corner)
        cv.text_runs(
            mx + 1.2, my + mh - 4.7, 25.0, 4.0,
            [("Real-A DEM (30 m)", {"size": 7.2, "italic": True, "color": PAL["ink_sub"]})],
            align=PP_ALIGN_LEFT, fill=PAL["white"], fill_transp=0.12, rounded=True, radius=0.20,
            word_wrap=False,
        )
        # Terrain LoS occlusion badge (upper-right hatched shadow)
        cv.text_runs(
            mx + 47.2, my + 2.8, 23.8, 8.2,
            [("Terrain LoS\nocclusion", {"size": 7.9, "bold": True, "color": PAL["ink"]})],
            fill=PAL["white"], fill_transp=0.08, edge=PAL["occ_hatch"], edge_w=0.70,
            rounded=True, radius=0.20,
        )
        # t_a label
        cv.text_runs(
            xa_mm - 7.8, ya_mm - 2.3, 5.8, 4.6,
            [
                ("t", {"size": 8.6, "bold": True, "italic": True, "color": PAL["ink"]}),
                ("a", {"size": 7.6, "bold": True, "italic": True, "sub": True, "color": PAL["ink"]}),
            ],
            fill=PAL["white"], fill_transp=0.10, rounded=True, radius=0.25, pad_lr=0.2, word_wrap=False,
        )
        # t_b label
        cv.text_runs(
            xb_mm + 2.2, yb_mm - 2.3, 5.8, 4.6,
            [
                ("t", {"size": 8.6, "bold": True, "italic": True, "color": PAL["ink"]}),
                ("b", {"size": 7.6, "bold": True, "italic": True, "sub": True, "color": PAL["ink"]}),
            ],
            fill=PAL["white"], fill_transp=0.10, rounded=True, radius=0.25, pad_lr=0.2, word_wrap=False,
        )
        # Turn-feasibility callout above repaired departure arc at t_a
        cv.text_runs(
            xa_mm + 5.0, ya_mm - 6.2, 16.5, 4.8,
            [
                ("θ", {"size": 8.2, "bold": True, "italic": True, "color": PAL["turn_arc"]}),
                (" ≤ ", {"size": 8.2, "bold": True, "color": PAL["turn_arc"]}),
                ("θ", {"size": 8.2, "bold": True, "italic": True, "color": PAL["turn_arc"]}),
                ("max", {"size": 7.4, "bold": True, "sub": True, "color": PAL["turn_arc"]}),
            ],
            fill=PAL["white"], fill_transp=0.06, edge=PAL["turn_arc"], edge_w=0.65,
            rounded=True, radius=0.30, pad_lr=0.4, word_wrap=False,
        )
        # UAV 1 label (cleanly right of UAV 1 quadrotor)
        cv.text_runs(
            u1x + 3.2, u1y - 2.3, 13.4, 4.6,
            [("UAV 1", {"size": 8.1, "bold": True, "color": PAL["blue_dark"]})],
            fill=PAL["white"], fill_transp=0.08, rounded=True, radius=0.24, pad_lr=0.3, word_wrap=False,
        )
        # UAV 2 label (cleanly left of UAV 2 quadrotor)
        cv.text_runs(
            u2x - 16.8, u2y - 2.3, 13.4, 4.6,
            [("UAV 2", {"size": 8.1, "bold": True, "color": PAL["purple_dark"]})],
            fill=PAL["white"], fill_transp=0.08, rounded=True, radius=0.24, pad_lr=0.3, word_wrap=False,
        )
        # FOV overlap badge + clean short pointer into purple-blue overlap zone
        ov_x, ov_y = g2mm(18.7, 22.8)
        lbl_ov_x, lbl_ov_y = mx + 1.8, my + 39.2
        cv.text_runs(
            lbl_ov_x, lbl_ov_y, 20.5, 5.0,
            [("FOV overlap", {"size": 7.8, "bold": True, "color": PAL["purple_dark"]})],
            fill=PAL["white"], fill_transp=0.05, edge=PAL["purple_dash"], edge_w=0.68,
            rounded=True, radius=0.28, word_wrap=False,
        )
        cv.line(
            lbl_ov_x + 20.5, lbl_ov_y + 2.4, ov_x, ov_y,
            color=PAL["purple_dark"], weight=0.90, end_arrow=True,
            arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )

        # Crisp outer map frame drawn on top
        cv.rect(mx, my, mw, mh, rounded=True, radius=0.03, fill=None, edge=PAL["card_edge"], edge_w=0.90)

        # ---- Perfectly Aligned 2-Row Legend inside Panel (a) (y = 92.8 .. 104.8) ----
        ly1, ly2 = 95.8, 101.6
        col1_x, col2_x, col3_x = ax_x + 2.4, ax_x + 27.6, ax_x + 56.8

        # Row 1: trajectories
        cv.line(col1_x, ly1, col1_x + 5.4, ly1, color=PAL["orange_line"], weight=1.85, dash=MSO_LINE_DASH)
        cv.text_runs(
            col1_x + 6.0, ly1 - 2.3, 19.0, 4.6,
            [("Original seg.", {"size": 7.8, "color": PAL["ink"]})], align=PP_ALIGN_LEFT, word_wrap=False,
        )
        cv.line(col2_x, ly1, col2_x + 5.4, ly1, color=PAL["blue_line"], weight=2.0)
        cv.text_runs(
            col2_x + 6.0, ly1 - 2.3, 23.0, 4.6,
            [("Candidate repair", {"size": 7.8, "color": PAL["ink"]})], align=PP_ALIGN_LEFT, word_wrap=False,
        )
        cv.line(col3_x, ly1, col3_x + 5.0, ly1, color=PAL["fixed_gray"], weight=1.5)
        cv.text_runs(
            col3_x + 5.6, ly1 - 2.3, 13.0, 4.6,
            [("Fixed", {"size": 7.8, "color": PAL["ink"]})], align=PP_ALIGN_LEFT, word_wrap=False,
        )

        # Row 2: FOVs & Occlusion
        cv.rect(
            col1_x, ly2 - 1.6, 5.4, 3.2, rounded=False,
            fill=PAL["blue_line"], fill_transp=0.68, edge=PAL["blue_line"], edge_w=0.8, dash=MSO_LINE_DASH,
        )
        cv.text_runs(
            col1_x + 6.0, ly2 - 2.3, 19.0, 4.6,
            [("UAV 1 FOV", {"size": 7.8, "color": PAL["ink"]})], align=PP_ALIGN_LEFT, word_wrap=False,
        )
        cv.rect(
            col2_x, ly2 - 1.6, 5.4, 3.2, rounded=False,
            fill=PAL["purple_line"], fill_transp=0.72, edge=PAL["purple_line"], edge_w=0.8, dash=MSO_LINE_DASH,
        )
        cv.text_runs(
            col2_x + 6.0, ly2 - 2.3, 20.0, 4.6,
            [("UAV 2 FOV", {"size": 7.8, "color": PAL["ink"]})], align=PP_ALIGN_LEFT, word_wrap=False,
        )
        cv.rect(
            col3_x, ly2 - 1.6, 5.0, 3.2, rounded=False,
            fill=PAL["occ_fill"], fill_transp=0.65, edge=PAL["occ_hatch"], edge_w=0.7, dash=MSO_LINE_SQUARE_DOT,
        )
        for dx in (0.5, 1.8, 3.1):
            cv.line(col3_x + dx, ly2 + 1.6, col3_x + dx + 1.4, ly2 - 1.6, color=PAL["occ_hatch"], weight=0.45)
        cv.text_runs(
            col3_x + 5.6, ly2 - 2.3, 14.5, 4.6,
            [("Occluded", {"size": 7.8, "color": PAL["ink"]})], align=PP_ALIGN_LEFT, word_wrap=False,
        )

        # =====================================================================
        # BOTTOM-RIGHT (~79%): (b) Exact window evaluation (Temporal)
        # =====================================================================
        bx_x, bx_y, bx_w, bx_h = 81.5, 28.6, 76.5, 77.4
        cv.rect(
            bx_x, bx_y, bx_w, bx_h,
            rounded=True, radius=0.055,
            fill=PAL["blue_bg"], edge=PAL["blue_dash"],
            edge_w=1.2, dash=MSO_LINE_DASH,
        )
        cv.text_runs(
            bx_x + 2.0, bx_y + 1.6, bx_w - 4.0, 5.9,
            [("(b) Exact window evaluation", {"size": 9.0, "bold": True, "color": PAL["white"]})],
            fill=PAL["blue_pill"], edge=None, rounded=True, radius=0.28, word_wrap=False,
        )

        # White inner evaluation canvas (y = 37.3 .. 89.3, h = 52.0 mm)
        ex, ey, ew, eh = bx_x + 2.0, bx_y + 8.7, bx_w - 4.0, 52.0
        cv.rect(ex, ey, ew, eh, rounded=True, radius=0.03, fill=PAL["white"], edge=PAL["card_edge"], edge_w=0.85)

        x_t0 = ex + 2.8
        x_ta = ex + 19.4
        x_tb = ex + 53.2
        x_tT = ex + 69.7
        x_win_c = (x_ta + x_tb) / 2

        # Soft gray exterior fixed zones
        cv.rect(
            ex + 1.2, ey + 1.6, x_ta - ex - 2.0, eh - 3.2,
            rounded=True, radius=0.08, fill=PAL["fixed_fill"], edge=PAL["fixed_edge"], edge_w=0.6,
        )
        cv.rect(
            x_tb + 0.8, ey + 1.6, ex + ew - x_tb - 2.0, eh - 3.2,
            rounded=True, radius=0.08, fill=PAL["fixed_fill"], edge=PAL["fixed_edge"], edge_w=0.6,
        )
        # Highlighted inclusive window [t_a, t_b] (echoing orange window of Panel a)
        cv.rect(
            x_ta, ey + 1.6, x_tb - x_ta, eh - 3.2,
            rounded=True, radius=0.06, fill=PAL["win_tint"], edge=PAL["orange_dash"],
            edge_w=1.1, dash=MSO_LINE_DASH,
        )

        # Zone headers
        cv.text_runs(
            ex + 1.2, ey + 2.3, x_ta - ex - 2.0, 4.8,
            [("Fixed prefix", {"size": 8.0, "bold": True, "color": PAL["fixed_gray"]})],
            word_wrap=False,
        )
        cv.text_runs(
            x_ta + 0.4, ey + 2.3, x_tb - x_ta - 0.8, 4.8,
            [
                ("Window [", {"size": 8.2, "bold": True, "color": PAL["orange_dark"]}),
                ("t", {"size": 8.2, "bold": True, "italic": True, "color": PAL["orange_dark"]}),
                ("a", {"size": 7.2, "bold": True, "italic": True, "sub": True, "color": PAL["orange_dark"]}),
                (", ", {"size": 8.2, "bold": True, "color": PAL["orange_dark"]}),
                ("t", {"size": 8.2, "bold": True, "italic": True, "color": PAL["orange_dark"]}),
                ("b", {"size": 7.2, "bold": True, "italic": True, "sub": True, "color": PAL["orange_dark"]}),
                ("]", {"size": 8.2, "bold": True, "color": PAL["orange_dark"]}),
            ],
            word_wrap=False,
        )
        cv.text_runs(
            x_tb + 0.8, ey + 2.3, ex + ew - x_tb - 2.0, 4.8,
            [("Fixed suffix", {"size": 8.0, "bold": True, "color": PAL["fixed_gray"]})],
            word_wrap=False,
        )

        # ---- STAGE 1 (Upper Lane): Candidate Scoring (Forward Pass ONLY -> Exact ΔJ) ----
        y_fwd = ey + 14.6

        # Left boundary reused box: b_{t_a}, J_{<t_a}
        lb_x, lb_y, lb_w, lb_h = ex + 1.7, y_fwd - 4.8, 15.8, 11.4
        cv.text_runs(
            lb_x, lb_y, lb_w, lb_h,
            [
                ("b", {"size": 8.4, "bold": True, "italic": True, "color": PAL["blue_dark"]}),
                ("t", {"size": 7.2, "bold": True, "italic": True, "sub": True, "color": PAL["blue_dark"]}),
                ("a", {"size": 6.2, "bold": True, "italic": True, "sub": True, "color": PAL["blue_dark"]}),
                (", ", {"size": 8.2, "bold": True, "color": PAL["blue_dark"]}),
                ("J", {"size": 8.4, "bold": True, "italic": True, "color": PAL["blue_dark"]}),
                ("<t", {"size": 7.2, "bold": True, "italic": True, "sub": True, "color": PAL["blue_dark"]}),
                ("a", {"size": 6.2, "bold": True, "italic": True, "sub": True, "color": PAL["blue_dark"]}),
                ("\nReused left", {"size": 7.3, "color": PAL["ink_sub"]}),
            ],
            fill=PAL["blue_soft"], edge=PAL["blue_line"], edge_w=0.95, rounded=True, radius=0.18,
        )
        # Right boundary reused box: q_{t_b} (aligned so horizontal arrow feeds straight into Exact ΔJ)
        rb_x, rb_y, rb_w, rb_h = x_tb + 1.8, y_fwd - 2.6, 15.8, 11.4
        cv.text_runs(
            rb_x, rb_y, rb_w, rb_h,
            [
                ("q", {"size": 8.6, "bold": True, "italic": True, "color": PAL["purple_dark"]}),
                ("t", {"size": 7.3, "bold": True, "italic": True, "sub": True, "color": PAL["purple_dark"]}),
                ("b", {"size": 6.3, "bold": True, "italic": True, "sub": True, "color": PAL["purple_dark"]}),
                ("\nReused right", {"size": 7.3, "color": PAL["ink_sub"]}),
            ],
            fill=PAL["purple_bg"], edge=PAL["purple_dash"], edge_w=0.95, rounded=True, radius=0.18,
        )

        # Stage 1 single-line label cleanly centered with generous side margins inside window
        cv.text_runs(
            x_ta + 0.8, ey + 8.0, x_tb - x_ta - 1.6, 4.6,
            [
                ("1. Forward scoring (", {"size": 7.8, "bold": True, "color": PAL["blue_dark"]}),
                ("b", {"size": 7.8, "bold": True, "italic": True, "color": PAL["blue_dark"]}),
                ("τ", {"size": 7.1, "bold": True, "italic": True, "sub": True, "color": PAL["blue_dark"]}),
                (")", {"size": 7.8, "bold": True, "color": PAL["blue_dark"]}),
            ],
            word_wrap=False,
        )
        # Left reused input arrow -> start of forward pass
        cv.line(
            lb_x + lb_w, y_fwd, x_ta + 1.4, y_fwd,
            color=PAL["blue_line"], weight=1.2, end_arrow=True,
            arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        # Bold BLUE SOLID rightward arrow across window
        x_fwd_end = x_tb - 2.2
        cv.line(
            x_ta + 1.8, y_fwd, x_fwd_end, y_fwd,
            color=PAL["blue_line"], weight=2.25, end_arrow=True,
            arrow_len=MSO_ARROWHEAD_MEDIUM, arrow_wid=MSO_ARROWHEAD_NARROW,
        )

        # Exact ΔJ output pill (fed by forward pass + straight horizontal arrow from q_{t_b})
        dj_w, dj_h = 18.8, 5.8
        dj_x = x_win_c - dj_w / 2 - 1.2
        dj_y = y_fwd + 4.0
        cv.text_runs(
            dj_x, dj_y, dj_w, dj_h,
            [
                ("Exact ", {"size": 8.3, "bold": True, "color": PAL["orange_dark"]}),
                ("ΔJ", {"size": 8.5, "bold": True, "italic": True, "color": PAL["orange_dark"]}),
            ],
            fill=PAL["white"], edge=PAL["orange_pill"], edge_w=1.2, rounded=True, radius=0.35,
            word_wrap=False,
        )
        # Short vertical blue arrow from forward pass into top of Exact ΔJ
        cv.line(
            dj_x + dj_w / 2, y_fwd + 0.5, dj_x + dj_w / 2, dj_y,
            color=PAL["blue_line"], weight=1.1, end_arrow=True,
            arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        # Pure straight horizontal purple input arrow from right boundary q_{t_b} -> Exact ΔJ!
        y_q_in = dj_y + dj_h / 2
        cv.line(
            rb_x, y_q_in, dj_x + dj_w, y_q_in,
            color=PAL["purple_line"], weight=1.2, end_arrow=True,
            arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )

        # ---- MIDDLE HORIZONTAL TIMELINE AXIS (0 -> t_a -> t_b -> T-1) ----
        y_tl = ey + 29.8
        cv.line(x_t0, y_tl, x_ta, y_tl, color=PAL["fixed_gray"], weight=2.0)
        cv.line(x_tb, y_tl, x_tT, y_tl, color=PAL["fixed_gray"], weight=2.0)
        cv.line(x_ta, y_tl, x_tb, y_tl, color=PAL["blue_line"], weight=2.8)
        for s_frac in (0.20, 0.40, 0.60, 0.80):
            xt = x_ta + s_frac * (x_tb - x_ta)
            cv.line(xt, y_tl - 0.9, xt, y_tl + 0.9, color=PAL["blue_dark"], weight=0.9)

        cv.circle(x_t0, y_tl, 1.0, fill=PAL["fixed_gray"], edge=PAL["fixed_gray"], edge_w=0.6)
        cv.circle(x_tT, y_tl, 1.0, fill=PAL["fixed_gray"], edge=PAL["fixed_gray"], edge_w=0.6)
        cv.circle(x_ta, y_tl, 1.45, fill=PAL["white"], edge=PAL["ink"], edge_w=1.45)
        cv.circle(x_tb, y_tl, 1.45, fill=PAL["white"], edge=PAL["ink"], edge_w=1.45)

        # Clean axis labels with white halo over dashed window boundary so zero collision!
        cv.text_runs(x_t0 - 2.5, y_tl + 1.8, 5.0, 4.2, [("0", {"size": 8.2, "color": PAL["ink_sub"]})], word_wrap=False)
        cv.text_runs(
            x_ta - 2.9, y_tl + 1.7, 5.8, 4.4,
            [
                ("t", {"size": 8.5, "bold": True, "italic": True, "color": PAL["ink"]}),
                ("a", {"size": 7.5, "bold": True, "italic": True, "sub": True, "color": PAL["ink"]}),
            ],
            fill=PAL["white"], pad_lr=0.2, word_wrap=False,
        )
        cv.text_runs(
            x_tb - 2.9, y_tl + 1.7, 5.8, 4.4,
            [
                ("t", {"size": 8.5, "bold": True, "italic": True, "color": PAL["ink"]}),
                ("b", {"size": 7.5, "bold": True, "italic": True, "sub": True, "color": PAL["ink"]}),
            ],
            fill=PAL["white"], pad_lr=0.2, word_wrap=False,
        )
        cv.text_runs(
            x_tT - 5.5, y_tl + 1.8, 9.5, 4.2,
            [
                ("T", {"size": 8.2, "italic": True, "color": PAL["ink_sub"]}),
                ("−1", {"size": 8.2, "color": PAL["ink_sub"]}),
            ],
            word_wrap=False,
        )

        # ---- STAGE 2 (Lower Lane): Interior Backward Adjoint Refresh (STRICTLY SEPARATE!) ----
        y_bwd = ey + 38.6
        cv.line(
            x_tb - 2.0, y_bwd, x_ta + 1.8, y_bwd,
            color=PAL["purple_line"], weight=1.95, dash=MSO_LINE_DASH,
            end_arrow=True, arrow_len=MSO_ARROWHEAD_MEDIUM, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        cv.text_runs(
            x_ta + 0.6, y_bwd + 1.6, x_tb - x_ta - 1.2, 8.8,
            [
                ("2. Adjoint refresh (", {"size": 7.9, "bold": True, "color": PAL["purple_dark"]}),
                ("q", {"size": 7.9, "bold": True, "italic": True, "color": PAL["purple_dark"]}),
                ("τ", {"size": 7.2, "bold": True, "italic": True, "sub": True, "color": PAL["purple_dark"]}),
                (")\n", {"size": 7.9, "bold": True, "color": PAL["purple_dark"]}),
                ("Only for inner repair", {"size": 7.5, "italic": True, "color": PAL["purple_dark"]}),
            ],
        )
        cv.text_runs(
            ex + 1.4, y_bwd + 0.8, x_ta - ex - 2.4, 8.8,
            [("Fixed during\nevaluation", {"size": 7.4, "italic": True, "color": PAL["fixed_gray"]})],
        )
        cv.text_runs(
            x_tb + 1.0, y_bwd + 0.8, ex + ew - x_tb - 2.2, 8.8,
            [("Fixed during\nevaluation", {"size": 7.4, "italic": True, "color": PAL["fixed_gray"]})],
        )

        # ---- POST-ACCEPTANCE CACHE SYNCHRONIZATION BAR (Bottom of Panel b) ----
        sy = ey + eh + 1.8
        sh = (bx_y + bx_h) - sy - 1.6  # 13.3 mm
        cv.rect(
            ex, sy, ew, sh,
            rounded=True, radius=0.14,
            fill=PAL["green_bg"], edge=PAL["green_dash"], edge_w=1.05, dash=MSO_LINE_SOLID,
        )
        cv.text_runs(
            ex + 2.0, sy + 0.8, ew - 4.0, 4.4,
            [
                ("After acceptance: ", {"size": 8.0, "bold": True, "color": PAL["green_dark"]}),
                ("sync affected exterior caches", {"size": 8.0, "color": PAL["ink"]}),
            ],
            align=PP_ALIGN_LEFT, word_wrap=False,
        )
        # Mini sync timeline cleanly separated below title!
        y_ms = sy + 9.2
        cv.text_runs(
            x_ta, y_ms - 2.2, x_tb - x_ta, 4.4,
            [
                ("Accepted [", {"size": 7.5, "bold": True, "color": PAL["orange_dark"]}),
                ("t", {"size": 7.5, "bold": True, "italic": True, "color": PAL["orange_dark"]}),
                ("a", {"size": 6.6, "bold": True, "italic": True, "sub": True, "color": PAL["orange_dark"]}),
                (", ", {"size": 7.5, "bold": True, "color": PAL["orange_dark"]}),
                ("t", {"size": 7.5, "bold": True, "italic": True, "color": PAL["orange_dark"]}),
                ("b", {"size": 6.6, "bold": True, "italic": True, "sub": True, "color": PAL["orange_dark"]}),
                ("]", {"size": 7.5, "bold": True, "color": PAL["orange_dark"]}),
            ],
            fill=PAL["win_tint"], edge=PAL["orange_dash"], edge_w=0.90,
            rounded=True, radius=0.30, word_wrap=False,
        )
        # Leftward purple sync arrow on prefix (refresh q_{t < t_a})
        cv.line(
            x_ta - 0.8, y_ms, x_t0, y_ms,
            color=PAL["purple_line"], weight=1.5, dash=MSO_LINE_DASH,
            end_arrow=True, arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        cv.text_runs(
            x_t0 - 1.2, sy + 4.8, x_ta - x_t0 + 0.4, 3.8,
            [
                ("Sync ", {"size": 7.4, "color": PAL["purple_dark"]}),
                ("q", {"size": 7.6, "bold": True, "italic": True, "color": PAL["purple_dark"]}),
                ("t<ta", {"size": 6.6, "italic": True, "sub": True, "color": PAL["purple_dark"]}),
            ],
            word_wrap=False,
        )
        # Rightward blue sync arrow on suffix (refresh b_{t > t_b})
        cv.line(
            x_tb + 0.8, y_ms, x_tT, y_ms,
            color=PAL["blue_line"], weight=1.6,
            end_arrow=True, arrow_len=MSO_ARROWHEAD_SHORT, arrow_wid=MSO_ARROWHEAD_NARROW,
        )
        cv.text_runs(
            x_tb + 0.8, sy + 4.8, x_tT - x_tb + 0.4, 3.8,
            [
                ("Sync ", {"size": 7.4, "color": PAL["blue_dark"]}),
                ("b", {"size": 7.6, "bold": True, "italic": True, "color": PAL["blue_dark"]}),
                ("t>tb", {"size": 6.6, "italic": True, "sub": True, "color": PAL["blue_dark"]}),
            ],
            word_wrap=False,
        )

        # =====================================================================
        # Save Editable PPTX + Export Vector PDF + Editable SVG + 300 dpi PNG
        # =====================================================================
        out_pptx = os.path.join(OUT_DIR, "fig1_framework_v2.pptx")
        out_pdf = os.path.join(OUT_DIR, "fig1_framework_v2.pdf")
        out_svg = os.path.join(OUT_DIR, "fig1_framework_v2.svg")
        out_png = os.path.join(OUT_DIR, "fig1_framework_v2.png")

        pres.SaveAs(out_pptx)
        pres.SaveAs(out_pdf, PP_SAVE_AS_PDF)
        print("Saved PPTX:", out_pptx)
        print("Saved PDF :", out_pdf)
    finally:
        pres.Close()
        if ppt.Presentations.Count == 0:
            ppt.Quit()

    doc = pymupdf.open(out_pdf)
    page = doc[0]
    svg_text = page.get_svg_image(text_as_path=False)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg_text)
    pix = page.get_pixmap(dpi=300, alpha=False)
    pix.save(out_png)
    doc.close()

    print(f"Saved SVG : {out_svg} ({os.path.getsize(out_svg)} bytes)")
    print(f"Saved PNG : {out_png} ({pix.width}x{pix.height} px @ 300 dpi)")


if __name__ == "__main__":
    build_fig1_powerpoint()
