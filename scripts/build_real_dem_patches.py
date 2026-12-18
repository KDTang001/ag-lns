"""Build nominal 30 m search grids from Mapzen Terrain Tiles (Skadi HGT).

Skadi is a composite elevation product. The upstream data for each crop have
not been verified. Keep the legacy NPZ filename for existing experiment scripts.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from typing import Any, Dict, List

import numpy as np
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyna_search.env.instance import build_agent_sparse_tables

TILE_SPECS: Dict[str, Dict[str, Any]] = {
    "Real-A": {
        "terrain_type": "Mountain Canyon",
        "purpose": "Terrain-aware sensing",
        "region": "Grand Canyon, Arizona, USA",
        "tile_id": "N36W113",
        "url": "https://s3.amazonaws.com/elevation-tiles-prod/skadi/N36/N36W113.hgt.gz",
        "lat0": 36.0,
        "lon0": 113.0,
        "ew_hemi": "W",
        "crops": [
            {"r0": 2790, "c0": 3010},
            {"r0": 2350, "c0": 2130},
            {"r0": 2570, "c0": 1690},
            {"r0": 2570, "c0": 2570},
            {"r0": 3230, "c0": 3010},
        ],
    },
    "Real-B": {
        "terrain_type": "Rolling Hills & Ridges",
        "purpose": "Multi-Agent Spatial Coordination",
        "region": "Blue Ridge Mountains, North Carolina, USA",
        "tile_id": "N35W083",
        "url": "https://s3.amazonaws.com/elevation-tiles-prod/skadi/N35/N35W083.hgt.gz",
        "lat0": 35.0,
        "lon0": 83.0,
        "ew_hemi": "W",
        "crops": [
            {"r0": 370, "c0": 1690},
            {"r0": 150, "c0": 370},
            {"r0": 1030, "c0": 3230},
            {"r0": 2570, "c0": 150},
            {"r0": 1470, "c0": 1250},
        ],
    },
    "Real-C": {
        "terrain_type": "Complex Alpine Mountain",
        "purpose": "Joint Heading-Turn & Effort Optimization",
        "region": "Rocky Mountains (Sawatch/Mosquito Range), Colorado, USA",
        "tile_id": "N39W106",
        "url": "https://s3.amazonaws.com/elevation-tiles-prod/skadi/N39/N39W106.hgt.gz",
        "lat0": 39.0,
        "lon0": 106.0,
        "ew_hemi": "W",
        "crops": [
            {"r0": 1470, "c0": 1250},
            {"r0": 1030, "c0": 810},
            {"r0": 590, "c0": 1030},
            {"r0": 2350, "c0": 1690},
            {"r0": 1910, "c0": 3010},
        ],
    },
}


def build_patches(
    grid_n: int = 40,
    cell_size_m: float = 30.0,
    out_dir: str = os.path.join("dyna_search", "data"),
    cache_dir: str | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    tmp_ctx = tempfile.TemporaryDirectory() if cache_dir is None else None
    dl_dir = cache_dir if cache_dir is not None else tmp_ctx.name

    arrays: Dict[str, np.ndarray] = {}
    manifest: Dict[str, Any] = {
        "source": "Mapzen Terrain Tiles (Skadi HGT, 1 arc-second) via AWS Open Data elevation-tiles-prod/skadi",
        "source_documentation": "https://github.com/tilezen/joerd/blob/master/docs/data-sources.md",
        "attribution": "https://github.com/tilezen/joerd/blob/master/docs/attribution.md",
        "lineage": "Composite product. Upstream elevation sources have not been verified per crop.",
        "resampling": "Bilinear interpolation of geographic crops to a nominal metric grid using tile-midpoint latitude.",
        "visibility_metric": "Net reduction in positive-weight sensor links relative to the flat reference sensor (%).",
        "grid_h": grid_n,
        "grid_w": grid_n,
        "cell_size_m": cell_size_m,
        "groups": {},
    }

    obs = np.zeros(grid_n * grid_n, dtype=bool)
    t_cone_ref = build_agent_sparse_tables(
        grid_n, grid_n, cell_size_m, obs, alpha=43.5, nu=165.0, sensor_gain=1.0,
        elevation=np.zeros(grid_n * grid_n, dtype=np.float32),
        altitude_agl=55.0, fov_half_angle_deg=74.0,
    )
    cone_deg_sum = max(1.0, float(t_cone_ref.vis_deg.sum()))

    try:
        for group, spec in TILE_SPECS.items():
            gz_path = os.path.join(dl_dir, f"{spec['tile_id']}.hgt.gz")
            if not os.path.exists(gz_path):
                print(f"Downloading {spec['url']} -> {gz_path} ...", flush=True)
                urllib.request.urlretrieve(spec["url"], gz_path)
            with open(gz_path, "rb") as compressed:
                tile_sha256 = hashlib.sha256(compressed.read()).hexdigest()
            with gzip.open(gz_path, "rb") as f:
                tile = np.frombuffer(f.read(), dtype=">i2").reshape(3601, 3601).astype(np.float32)

            lat0 = float(spec["lat0"])
            lon0 = float(spec["lon0"])
            dy_m = 30.87
            dx_m = 30.87 * float(np.cos(np.deg2rad(abs(lat0) + 0.5)))
            raw_h = int(round(grid_n * cell_size_m / dy_m))
            raw_w = int(round(grid_n * cell_size_m / dx_m))

            crop_records: List[Dict[str, Any]] = []
            for idx, cspec in enumerate(spec["crops"]):
                r0, c0 = int(cspec["r0"]), int(cspec["c0"])
                sub = tile[r0 : r0 + raw_h, c0 : c0 + raw_w]
                if np.any(sub < -1000.0):
                    raise RuntimeError(f"Elevation void detected in {group} crop {idx} ({r0}, {c0})")
                met = zoom(sub, (grid_n / raw_h, grid_n / raw_w), order=1).astype(np.float32)

                gy, gx = np.gradient(met, cell_size_m)
                sl = np.rad2deg(np.arctan(np.hypot(gx, gy)))
                t_dem = build_agent_sparse_tables(
                    grid_n, grid_n, cell_size_m, obs, alpha=43.5, nu=165.0, sensor_gain=1.0,
                    elevation=met.reshape(-1), altitude_agl=55.0, fov_half_angle_deg=74.0,
                )
                reduction = 100.0 * (1.0 - float(t_dem.vis_deg.sum()) / cone_deg_sum)
                clat = (lat0 + 1.0) - (r0 + 0.5 * raw_h) / 3600.0
                clon = (
                    -(lon0 - (c0 + 0.5 * raw_w) / 3600.0)
                    if spec["ew_hemi"] == "W"
                    else (lon0 + (c0 + 0.5 * raw_w) / 3600.0)
                )

                pid = f"{group}_crop_{idx}"
                arrays[pid] = met
                crop_records.append(
                    {
                        "patch_id": pid,
                        "crop_idx": idx,
                        "tile_id": spec["tile_id"],
                        "r0": r0,
                        "c0": c0,
                        "raw_h": raw_h,
                        "raw_w": raw_w,
                        "center_lat": round(float(clat), 5),
                        "center_lon": round(float(clon), 5),
                        "elev_min_m": round(float(met.min()), 2),
                        "elev_max_m": round(float(met.max()), 2),
                        "relief_m": round(float(met.max() - met.min()), 2),
                        "mean_slope_deg": round(float(sl.mean()), 2),
                        "max_slope_deg": round(float(sl.max()), 2),
                        "reference_link_reduction_pct": round(float(reduction), 2),
                    }
                )
                print(
                    f"  {pid}: center=({clat:.4f}, {clon:.4f}) elev=[{met.min():.0f}, {met.max():.0f}]m "
                    f"relief={met.max() - met.min():.1f}m slope={sl.mean():.1f}deg link_reduction={reduction:.1f}%",
                    flush=True,
                )

            manifest["groups"][group] = {
                "terrain_type": spec["terrain_type"],
                "purpose": spec["purpose"],
                "region": spec["region"],
                "tile_id": spec["tile_id"],
                "tile_url": spec["url"],
                "tile_gz_sha256": tile_sha256,
                "patches": crop_records,
            }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    npz_path = os.path.join(out_dir, "real_dem_srtm_patches.npz")
    np.savez_compressed(npz_path, **arrays)
    man_path = os.path.join(out_dir, "real_dem_manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {len(arrays)} patches -> {npz_path} ({os.path.getsize(npz_path) / 1024:.1f} KB) and {man_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=os.path.join("dyna_search", "data"))
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()
    build_patches(out_dir=args.out_dir, cache_dir=args.cache_dir)
