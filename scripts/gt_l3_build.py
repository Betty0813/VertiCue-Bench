#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gt_l3_build.py

According to tasks.md Medium L3 THREE MANDATE DEFINITIONS, FROM data/ Down CHM-NAIP Data generation GT And Preview。
- General segment (matching discovery)、CHM/NAIP Read and match) gt_l1_build.py。
- L3-1 Special structural location: five types of structure（L3-1 Special structural rules.md），The whole picture is four unicoded, the dotted unidimensional limit (only) RGB，CHM Do not draw quadrant lines）；jsonl Press L3-1 List of data for special structure records；debug The image rendering lead and sub-structure position。
- L3-2 Overall height: no rehearsing ROI；Differentiate between left and right/Top to Bottom；jsonl Ham trend_direction And slash, etc.；debug Charting curves to determine trends。
- L3-3 Specialized structure with maximum distribution: five types of structure（L3-3 Special structural rules.md），Preview and multi_image Medium CHM Do not draw quadrant lines；jsonl Press L3-3 List of data for special structure records；debug Icon to show the correct quadrant and the target pixels in the second quadrant。
- _Other Organiser（L3-1/、L3-2/、L3-3/）、previews/、debug/、gt_l3_*.jsonl。Every single one. jsonl The first three fields are id/chm_path/naip_path，The last two are options/gt。
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg

from gt_multi_image import save_multi_rgb_chm_3col

CHM_NODATA = 65535

# Uniform previews Output Size (Wide), High）
PREVIEW_TARGET_SIZE = (1755, 761)

# CHM Render Colour (through CLI Overwrite）
DEFAULT_CMAP = "terrain"
CMAP_CHOICES = ["terrain", "gray", "viridis", "turbo"]
COLORBAR_MODE_CHOICES = {"normal", "blank", "tick_shift_plus2", "tick_scale_x1_5", "tick_scale_x2"}
LEGEND_DIR_NAMES = ("legend2", "legend3_1", "legend3_2", "legend3_3")
ABLATION_CMAP_DIR_TO_NAME = {
    "gray": "gray",
    "viridis": "viridis",
    "turbo": "turbo",
}


def normalize_preview_png(out_path: Path, target_size: Tuple[int, int] = PREVIEW_TARGET_SIZE) -> None:
    """Will preview PNG Regularize to fixed size (under-suffering, fills the white side, or scals the whole）。"""
    tw, th = target_size
    img = mpimg.imread(out_path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] == 3:
        alpha = None
    else:
        alpha = img[..., 3:4]
        img = img[..., :3]

    h, w = img.shape[:2]
    if (w, h) == (tw, th):
        return

    if h == th and w < tw:
        pad = tw - w
        left = pad // 2
        right = pad - left
        img2 = np.pad(img, ((0, 0), (left, right), (0, 0)), mode="constant", constant_values=1.0)
        if alpha is not None:
            a2 = np.pad(alpha, ((0, 0), (left, right), (0, 0)), mode="constant", constant_values=1.0)
            out = np.concatenate([img2, a2], axis=-1)
        else:
            out = img2
        mpimg.imsave(out_path, out)
        return

    zoom_y = th / max(h, 1)
    zoom_x = tw / max(w, 1)
    img_r = ndimage.zoom(img, (zoom_y, zoom_x, 1), order=1)
    img_r = np.clip(img_r, 0.0, 1.0)
    if alpha is not None:
        a_r = ndimage.zoom(alpha, (zoom_y, zoom_x, 1), order=1)
        a_r = np.clip(a_r, 0.0, 1.0)
        out = np.concatenate([img_r, a_r], axis=-1)
    else:
        out = img_r
    mpimg.imsave(out_path, out)

# L3 Quadrant: The whole picture is broken down by the centre cross, top left=0, upper right=1, lower left=2, lower right=3
QUADRANT_NAMES = ["upper left", "upper right", "lower left", "lower right"]
QUADRANT_KEYS = "ABCD"

# L3-1 V-Specific Structures (with L3-1 Special structural rules.md Unanimously.）
L3_1_STRUCTURE_TYPES = [
    "largest_high_value_patch",        # 1. Maximum high value splines P90 + 8 Neighbourhood
    "largest_low_value_gap",           # 2. Maximum Low Space P10 + 8 Neighbourhood
    "dominant_peak_cluster",           # 3. Main Peaks 5x5 Local Peaks + Cluster
    "largest_high_variability_region", # 4. Maximum height and voltage connection 5x5 Local standard deviation P90
    "largest_flat_low_relief_region",  # 5. Max. flat low-conformed domain H<P10 and S<P10(S) + 8 Neighbourhood
]

# L3-3 V-Specific Structures (with L3-3 Special structural rules.md Unanimously.）
L3_3_STRUCTURE_TYPES = [
    "high_value_pixels",          # P90 High Value Pixels
    "low_value_pixels",           # P10 Low Pixels
    "peak_points",                # 5x5 Local Peaks
    "high_variability_pixels",    # Local standard deviation P90
    "flat_low_relief_pixels",    # H<P10 and S<P10(S)
]

# Minimum area of access (pixels)），Filter Noise
MIN_PATCH_PIXELS = 50
# Peaks of the group distance threshold (pixels)）
PEAK_CLUSTER_RADIUS = 12
# Minimum dots in the peak band
MIN_PEAK_CLUSTER_SIZE = 5
# L3-2 Slash threshold：|slope| >= This value is only up./decreasing
SLOPE_MARGIN = 1e-5
# L3-3 Lower limit of the difference between maximum quadrant and second-causal limit (absolute difference, e.g., 0.1 = 10%）
L3_3_QUAD_DIFF_MIN = 0.10


# ---------------------------------------------------------------------------
# Data loading and matching discovery (with L1 Same）
# ---------------------------------------------------------------------------

def discover_pairs(root: Path) -> List[Tuple[Path, Path]]:
    """We’ve got a deal with the name. CHM/NAIP Match。"""
    root = root.resolve()
    tif_files = sorted(root.rglob("*.tif"))
    # Use only data/chm/10-381/381 and data/naip/10-381/381 Data（10-381/382 and 10-381/383 For use only L5）
    filtered: List[Path] = []
    for p in tif_files:
        rel = str(p.relative_to(root)).replace("\\", "/")
        if rel.startswith("chm/10-381/381/") or rel.startswith("naip/10-381/381/"):
            filtered.append(p)
    tif_files = filtered

    def is_chm_name(stem: str) -> bool:
        parts = stem.split("_")
        return (
            len(parts) == 4
            and re.match(r"^\d{2}$", parts[0])
            and re.match(r"^\d{4}-\d{2}-\d{2}$", parts[3])
        )

    def is_naip_name(stem: str) -> bool:
        parts = stem.split("_")
        return (
            len(parts) == 5
            and re.match(r"^\d{2}$", parts[0])
            and re.match(r"^\d{4}-\d{2}-\d{2}$", parts[3])
            and re.match(r"^\d{4}-\d{2}-\d{2}$", parts[4])
        )

    chm_map: Dict[str, Path] = {}
    naip_map: Dict[str, Path] = {}

    for p in tif_files:
        stem = p.stem
        if is_chm_name(stem):
            chm_map[stem] = p
        elif is_naip_name(stem):
            prefix = "_".join(stem.split("_")[:4])
            naip_map.setdefault(prefix, p)

    pairs = []
    for key, chm_p in chm_map.items():
        naip_p = naip_map.get(key)
        if naip_p is not None:
            pairs.append((chm_p, naip_p))
    return pairs


def read_chm_meters(chm_path: Path) -> Tuple[np.ndarray, rasterio.DatasetReader]:
    """Read CHM，Returns the floating point array in the rice unit（NoData Yes. NaN）And already open dataset。"""
    ds = rasterio.open(chm_path)
    arr = ds.read(1).astype(np.float32)
    chm_m = np.where(arr == CHM_NODATA, np.nan, arr / 100.0)
    return chm_m, ds


def read_naip_warp_to_chm(naip_path: Path, chm_ds: rasterio.DatasetReader) -> Tuple[np.ndarray, np.ndarray]:
    """Will NAIP - Yes, sir. CHM Grid, back rgb [H,W,3]、valid [H,W]。"""
    with rasterio.open(naip_path) as nds:
        rgb = np.stack([nds.read(1), nds.read(2), nds.read(3)], axis=0).astype(np.float32)
        valid = nds.read(5).astype(np.uint8) if nds.count >= 5 else np.ones((nds.height, nds.width), dtype=np.uint8)
        H, W = chm_ds.height, chm_ds.width
        rgb_chm = np.zeros((3, H, W), dtype=np.float32)
        valid_chm = np.zeros((H, W), dtype=np.uint8)
        for c in range(3):
            reproject(
                source=rgb[c], destination=rgb_chm[c],
                src_transform=nds.transform, src_crs=nds.crs,
                dst_transform=chm_ds.transform, dst_crs=chm_ds.crs,
                resampling=Resampling.bilinear,
            )
        reproject(
            source=valid, destination=valid_chm,
            src_transform=nds.transform, src_crs=nds.crs,
            dst_transform=chm_ds.transform, dst_crs=chm_ds.crs,
            resampling=Resampling.nearest,
        )
    rgb_chm = np.clip(rgb_chm / 255.0, 0.0, 1.0).transpose(1, 2, 0)
    valid_chm = (valid_chm == 1).astype(np.uint8)
    return rgb_chm, valid_chm


def _chm_display_bounds(chm_m: np.ndarray) -> Tuple[float, float]:
    valid = np.isfinite(chm_m)
    if not np.any(valid):
        return 0.0, 1.0
    vals = chm_m[valid]
    vmin = float(np.nanpercentile(vals, 1))
    vmax = float(np.nanpercentile(vals, 99))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def _format_tick_label(v: float) -> str:
    """Format tic values into simple string (as much as possible to keep integer displays)）。"""
    if not np.isfinite(v):
        return ""
    vr = round(v)
    if abs(v - vr) < 1e-6:
        return str(int(vr))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _prepare_legend_dirs(out_dir: Path, enabled: bool = False) -> Optional[Dict[str, Path]]:
    """Create as required legend2/legend3_1/legend3_2/legend3_3 Contents。"""
    if not enabled:
        return None
    legend_dirs = {name: out_dir / name for name in LEGEND_DIR_NAMES}
    for p in legend_dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return legend_dirs


# ---------------------------------------------------------------------------
# The whole picture is four quadrants: line/Column Division (Line Small)=Up, down, down.=Left）
# ---------------------------------------------------------------------------

def quadrant_index(row: int, col: int, H: int, W: int) -> int:
    """pixel (row, col) Quadrant：0 upper left, 1 upper right, 2 lower left, 3 lower right。"""
    mid_r, mid_c = H // 2, W // 2
    top = row < mid_r
    left = col < mid_c
    if top and left:
        return 0
    if top and not left:
        return 1
    if not top and left:
        return 2
    return 3


def quadrants_mask(H: int, W: int) -> np.ndarray:
    """Back [H,W] _Other Organiser 0..3。"""
    mid_r, mid_c = H // 2, W // 2
    q = np.zeros((H, W), dtype=np.int32)
    q[:mid_r, :mid_c] = 0
    q[:mid_r, mid_c:] = 1
    q[mid_r:, :mid_c] = 2
    q[mid_r:, mid_c:] = 3
    return q


# ---------------------------------------------------------------------------
# L3-1 Special structural extraction (by L3-1 Special structural rules.md）
# ---------------------------------------------------------------------------

def _local_max_5x5(arr: np.ndarray) -> np.ndarray:
    """5x5 Window local maximum point (pixels equal to maximum values in windows as 1）。"""
    m = ndimage.maximum_filter(arr, size=5, mode="constant", cval=np.nan)
    valid = np.isfinite(arr)
    return (arr >= m) & valid & np.isfinite(m)


def _local_std_5x5(arr: np.ndarray) -> np.ndarray:
    """5x5 Window Local Standard Difference。"""
    mean = ndimage.uniform_filter(arr.astype(np.float64), size=5, mode="constant", cval=np.nan)
    sq = ndimage.uniform_filter(np.where(np.isfinite(arr), arr.astype(np.float64) ** 2, np.nan), size=5, mode="constant", cval=np.nan)
    var = sq - mean ** 2
    var = np.maximum(var, 0)
    return np.sqrt(var)


def _two_largest_components(
    binary: np.ndarray, qmask: np.ndarray
) -> Optional[Tuple[int, int, int, Tuple[float, float], Optional[Tuple[float, float]], np.ndarray, Optional[np.ndarray]]]:
    """
    2-value diagram 8 Area of perimeter connectivity, filter area < MIN_PATCH_PIXELS，Take the largest and second largest area of connectivity。
    Back (best_quad, best_size, runner_up_size, best_centroid, runner_up_centroid, best_mask, runner_up_mask)。
    runner_up Maybe. None/0。
    """
    structure = np.ones((3, 3), dtype=int)
    labeled, n = ndimage.label(binary.astype(np.uint8), structure=structure)
    if n == 0:
        return None
    comps: List[Tuple[int, int, np.ndarray, Tuple[float, float]]] = []  # (size, quad_dominant, mask, centroid)
    for i in range(1, n + 1):
        comp = (labeled == i)
        size = int(comp.sum())
        if size < MIN_PATCH_PIXELS:
            continue
        counts = [np.sum(comp & (qmask == q)) for q in range(4)]
        qidx = int(np.argmax(counts))
        ys, xs = np.where(comp)
        cy, cx = float(ys.mean()), float(xs.mean())
        comps.append((size, qidx, comp, (cy, cx)))
    if not comps:
        return None
    comps.sort(key=lambda x: -x[0])
    best_size, best_quad, best_mask, best_centroid = comps[0][0], comps[0][1], comps[0][2], comps[0][3]
    runner_up_size = comps[1][0] if len(comps) > 1 else 0
    runner_up_centroid = comps[1][3] if len(comps) > 1 else None
    runner_up_mask = comps[1][2].copy() if len(comps) > 1 else None
    return (best_quad, best_size, runner_up_size, best_centroid, runner_up_centroid, best_mask, runner_up_mask)


def _two_largest_peak_clusters(
    chm_m: np.ndarray, qmask: np.ndarray
) -> Optional[Tuple[int, int, int, Tuple[float, float], List[Tuple[int, int]], Optional[List[Tuple[int, int]]]]]:
    """
    5x5 Local peaks, fixed radius clusters, maximum and sub-sets。
    Back (best_quad, best_size, runner_up_size, best_centroid, best_points, runner_up_points)。
    """
    peak = _local_max_5x5(chm_m)
    ys, xs = np.where(peak)
    if len(ys) < MIN_PEAK_CLUSTER_SIZE:
        return None
    n = len(ys)
    parent = list(range(n))

    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]

    for i in range(n):
        for j in range(i + 1, n):
            if (ys[i] - ys[j]) ** 2 + (xs[i] - xs[j]) ** 2 <= PEAK_CLUSTER_RADIUS ** 2:
                pi, pj = find(i), find(j)
                if pi != pj:
                    parent[pi] = pj
    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)
    comps: List[Tuple[int, int, List[Tuple[int, int]], Tuple[float, float]]] = []
    for idx_list in clusters.values():
        if len(idx_list) < MIN_PEAK_CLUSTER_SIZE:
            continue
        rows = [ys[i] for i in idx_list]
        cols = [xs[i] for i in idx_list]
        counts = [0, 0, 0, 0]
        for r, c in zip(rows, cols):
            counts[qmask[r, c]] += 1
        qidx = int(np.argmax(counts))
        cy, cx = float(np.mean(rows)), float(np.mean(cols))
        pts = [(int(rows[k]), int(cols[k])) for k in range(len(rows))]
        comps.append((len(idx_list), qidx, pts, (cy, cx)))
    if not comps:
        return None
    comps.sort(key=lambda x: -x[0])
    best_size, best_quad, best_points, best_centroid = comps[0][0], comps[0][1], comps[0][2], comps[0][3]
    runner_up_size = comps[1][0] if len(comps) > 1 else 0
    runner_up_points = comps[1][2] if len(comps) > 1 else None
    return (best_quad, best_size, runner_up_size, best_centroid, best_points, runner_up_points)


def l3_1_structure_quadrant(
    chm_m: np.ndarray,
    structure_type: str,
    valid_mask: np.ndarray,
) -> Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]]:
    """
    Press L3-1 Rules calculate the dominant quadrant of the specified structure type, returns the resolution data with debug Use Information。
    Back (quadrant_index, solve_data, debug_info) or None。
    solve_data Match L3-1 List of data for special structure records：structure_type, definition_params, dominant_structure_size, runner_up_size, dominant_structure_location, dominant_quadrant。
    debug_info: dominant_mask/runner_up_mask（Plot class) or dominant_points/runner_up_points（Peak）。
    """
    H, W = chm_m.shape
    qmask = quadrants_mask(H, W)
    finite = np.isfinite(chm_m) & (valid_mask == 1)
    if not np.any(finite):
        return None

    if structure_type == "largest_high_value_patch":
        p90 = float(np.nanpercentile(chm_m[finite], 90))
        binary = (chm_m > p90) & finite
        res = _two_largest_components(binary, qmask)
        if res is None:
            return None
        best_quad, best_size, runner_up_size, best_centroid, _, best_mask, runner_up_mask = res
        solve_data = {
            "structure_type": structure_type,
            "definition_params": {"high_value_threshold_p90_m": round(p90, 4)},
            "dominant_structure_size": best_size,
            "runner_up_size": runner_up_size,
            # By [col, row] Order recording, harmonization with other levels
            "dominant_structure_location": [round(best_centroid[1], 2), round(best_centroid[0], 2)],
            "dominant_quadrant": QUADRANT_KEYS[best_quad],
        }
        debug_info = {"dominant_mask": best_mask, "runner_up_mask": runner_up_mask}
        return (best_quad, solve_data, debug_info)

    if structure_type == "largest_low_value_gap":
        p10 = float(np.nanpercentile(chm_m[finite], 10))
        binary = (chm_m < p10) & finite
        res = _two_largest_components(binary, qmask)
        if res is None:
            return None
        best_quad, best_size, runner_up_size, best_centroid, _, best_mask, runner_up_mask = res
        solve_data = {
            "structure_type": structure_type,
            "definition_params": {"low_value_threshold_p10_m": round(p10, 4)},
            "dominant_structure_size": best_size,
            "runner_up_size": runner_up_size,
            "dominant_structure_location": [round(best_centroid[1], 2), round(best_centroid[0], 2)],
            "dominant_quadrant": QUADRANT_KEYS[best_quad],
        }
        debug_info = {"dominant_mask": best_mask, "runner_up_mask": runner_up_mask}
        return (best_quad, solve_data, debug_info)

    if structure_type == "dominant_peak_cluster":
        res = _two_largest_peak_clusters(chm_m, qmask)
        if res is None:
            return None
        best_quad, best_size, runner_up_size, best_centroid, best_points, runner_up_points = res
        solve_data = {
            "structure_type": structure_type,
            "definition_params": {"local_window_size": 5, "cluster_radius_px": PEAK_CLUSTER_RADIUS},
            "dominant_structure_size": best_size,
            "runner_up_size": runner_up_size,
            "dominant_structure_location": [round(best_centroid[1], 2), round(best_centroid[0], 2)],
            "dominant_quadrant": QUADRANT_KEYS[best_quad],
        }
        debug_info = {"dominant_points": best_points, "runner_up_points": runner_up_points or []}
        return (best_quad, solve_data, debug_info)

    if structure_type == "largest_high_variability_region":
        local_std = _local_std_5x5(chm_m)
        s_finite = np.isfinite(local_std) & finite
        if not np.any(s_finite):
            return None
        p90_s = float(np.nanpercentile(local_std[s_finite], 90))
        binary = (local_std > p90_s) & finite
        res = _two_largest_components(binary, qmask)
        if res is None:
            return None
        best_quad, best_size, runner_up_size, best_centroid, _, best_mask, runner_up_mask = res
        solve_data = {
            "structure_type": structure_type,
            "definition_params": {"local_std_window": 5, "high_relief_threshold_p90": round(p90_s, 4)},
            "dominant_structure_size": best_size,
            "runner_up_size": runner_up_size,
            "dominant_structure_location": [round(best_centroid[1], 2), round(best_centroid[0], 2)],
            "dominant_quadrant": QUADRANT_KEYS[best_quad],
        }
        debug_info = {"dominant_mask": best_mask, "runner_up_mask": runner_up_mask}
        return (best_quad, solve_data, debug_info)

    if structure_type == "largest_flat_low_relief_region":
        p10_h = float(np.nanpercentile(chm_m[finite], 10))
        local_std = _local_std_5x5(chm_m)
        s_finite = np.isfinite(local_std) & finite
        if not np.any(s_finite):
            return None
        p10_s = float(np.nanpercentile(local_std[s_finite], 10))
        binary = (chm_m < p10_h) & (local_std < p10_s) & finite
        res = _two_largest_components(binary, qmask)
        if res is None:
            return None
        best_quad, best_size, runner_up_size, best_centroid, _, best_mask, runner_up_mask = res
        solve_data = {
            "structure_type": structure_type,
            "definition_params": {
                "low_value_threshold_p10_m": round(p10_h, 4),
                "low_relief_threshold_p10": round(p10_s, 4),
            },
            "dominant_structure_size": best_size,
            "runner_up_size": runner_up_size,
            "dominant_structure_location": [round(best_centroid[1], 2), round(best_centroid[0], 2)],
            "dominant_quadrant": QUADRANT_KEYS[best_quad],
        }
        debug_info = {"dominant_mask": best_mask, "runner_up_mask": runner_up_mask}
        return (best_quad, solve_data, debug_info)

    return None


# ---------------------------------------------------------------------------
# L3-3 Pixels for unicoded target structure/Point statistics
# ---------------------------------------------------------------------------

def _l3_3_solve_and_debug(
    structure_type: str,
    definition_params: Dict[str, Any],
    counts: List[int],
    total: int,
    structure_mask: np.ndarray,
    qmask: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """L3-3 Unique generation solve_data and debug_info。"""
    sorted_idx = np.argsort(counts)[::-1]
    max_q = int(sorted_idx[0])
    second_q = int(sorted_idx[1])
    max_ratio = counts[max_q] / total
    second_ratio = counts[second_q] / total
    quadrant_margin = round(max_ratio - second_ratio, 4)
    quadrant_distribution = {
        "A": {"count": counts[0], "ratio": round(counts[0] / total, 4)},
        "B": {"count": counts[1], "ratio": round(counts[1] / total, 4)},
        "C": {"count": counts[2], "ratio": round(counts[2] / total, 4)},
        "D": {"count": counts[3], "ratio": round(counts[3] / total, 4)},
    }
    solve_data = {
        "structure_type": structure_type,
        "definition_params": definition_params,
        "quadrant_distribution": quadrant_distribution,
        "dominant_quadrant": QUADRANT_KEYS[max_q],
        "quadrant_margin": quadrant_margin,
    }
    debug_info = {
        "structure_mask": structure_mask,
        "dominant_quadrant_idx": max_q,
        "second_quadrant_idx": second_q,
        "qmask": qmask,
    }
    return solve_data, debug_info


def l3_3_quadrant_counts(
    chm_m: np.ndarray,
    structure_type: str,
    valid_mask: np.ndarray,
) -> Optional[Tuple[List[int], Dict[str, Any], Dict[str, Any]]]:
    """
    Press L3-3 Rules count the number of target structures within the four quadrants, return (counts, solve_data, debug_info)。
    solve_data Match L3-3 List of data for special structure records：structure_type, definition_params, quadrant_distribution, dominant_quadrant, quadrant_margin。
    """
    H, W = chm_m.shape
    qmask = quadrants_mask(H, W)
    finite = np.isfinite(chm_m) & (valid_mask == 1)
    if not np.any(finite):
        return None

    if structure_type == "high_value_pixels":
        p90 = float(np.nanpercentile(chm_m[finite], 90))
        binary = (chm_m > p90) & finite
        counts = [int(np.sum(binary & (qmask == q))) for q in range(4)]
        total = sum(counts)
        if total == 0:
            return None
        def_params = {"high_value_threshold_p90_m": round(p90, 4)}
        solve_data, debug_info = _l3_3_solve_and_debug(structure_type, def_params, counts, total, binary, qmask)
        return (counts, solve_data, debug_info)

    if structure_type == "low_value_pixels":
        p10 = float(np.nanpercentile(chm_m[finite], 10))
        binary = (chm_m < p10) & finite
        counts = [int(np.sum(binary & (qmask == q))) for q in range(4)]
        total = sum(counts)
        if total == 0:
            return None
        def_params = {"low_value_threshold_p10_m": round(p10, 4)}
        solve_data, debug_info = _l3_3_solve_and_debug(structure_type, def_params, counts, total, binary, qmask)
        return (counts, solve_data, debug_info)

    if structure_type == "peak_points":
        peak = _local_max_5x5(chm_m)
        binary = (peak & finite).astype(np.uint8)
        counts = [int(np.sum(binary & (qmask == q))) for q in range(4)]
        total = sum(counts)
        if total == 0:
            return None
        def_params = {"local_window_size": 5}
        solve_data, debug_info = _l3_3_solve_and_debug(structure_type, def_params, counts, total, binary.astype(bool), qmask)
        return (counts, solve_data, debug_info)

    if structure_type == "high_variability_pixels":
        local_std = _local_std_5x5(chm_m)
        s_finite = np.isfinite(local_std) & finite
        if not np.any(s_finite):
            return None
        p90_s = float(np.nanpercentile(local_std[s_finite], 90))
        binary = (local_std > p90_s) & finite
        counts = [int(np.sum(binary & (qmask == q))) for q in range(4)]
        total = sum(counts)
        if total == 0:
            return None
        def_params = {"local_std_window": 5, "high_relief_threshold_p90": round(p90_s, 4)}
        solve_data, debug_info = _l3_3_solve_and_debug(structure_type, def_params, counts, total, binary, qmask)
        return (counts, solve_data, debug_info)

    if structure_type == "flat_low_relief_pixels":
        p10_h = float(np.nanpercentile(chm_m[finite], 10))
        local_std = _local_std_5x5(chm_m)
        s_finite = np.isfinite(local_std) & finite
        if not np.any(s_finite):
            return None
        p10_s = float(np.nanpercentile(local_std[s_finite], 10))
        binary = (chm_m < p10_h) & (local_std < p10_s) & finite
        counts = [int(np.sum(binary & (qmask == q))) for q in range(4)]
        total = sum(counts)
        if total == 0:
            return None
        def_params = {"low_value_threshold_p10_m": round(p10_h, 4), "low_relief_threshold_p10": round(p10_s, 4)}
        solve_data, debug_info = _l3_3_solve_and_debug(structure_type, def_params, counts, total, binary, qmask)
        return (counts, solve_data, debug_info)

    return None


# ---------------------------------------------------------------------------
# L3-2 Overall trends: by column/By average line, to slash
# ---------------------------------------------------------------------------

def global_trend_slope(
    chm_m: np.ndarray,
    trend_direction: str,
    valid_mask: np.ndarray,
) -> Tuple[float, Optional[str], Dict[str, Any]]:
    """
    trend_direction: "left_to_right" It’s worth it by column. 1D，Index with horizontal axis as column；
                     "top_to_bottom" It’s worth it. 1D，Index with a horizontal axis as row。
    Back (slope, answer, solve_data)。answer Yes. "increasing"/"decreasing"/"no clear change"。
    """
    H, W = chm_m.shape
    finite = np.isfinite(chm_m) & (valid_mask == 1)
    solve_data: Dict[str, Any] = {"trend_direction": trend_direction}

    if trend_direction == "left_to_right":
        # Average value per column -> Length W Curves
        curve = np.full(W, np.nan)
        for c in range(W):
            col = chm_m[:, c]
            v = col[finite[:, c]]
            if len(v) > 0:
                curve[c] = np.nanmean(v)
        valid_curve = np.isfinite(curve)
        if np.sum(valid_curve) < 10:
            return (0.0, None, solve_data)
        x = np.arange(W, dtype=float)[valid_curve]
        y = curve[valid_curve]
        solve_data["per_column_mean"] = [round(float(v), 4) for v in curve]
    else:
        # top_to_bottom: Average per row -> Length H
        curve = np.full(H, np.nan)
        for r in range(H):
            row = chm_m[r, :]
            v = row[finite[r, :]]
            if len(v) > 0:
                curve[r] = np.nanmean(v)
        valid_curve = np.isfinite(curve)
        if np.sum(valid_curve) < 10:
            return (0.0, None, solve_data)
        x = np.arange(H, dtype=float)[valid_curve]
        y = curve[valid_curve]
        solve_data["per_row_mean"] = [round(float(v), 4) for v in curve]

    # Linear Composing slope、intercept（For debug Draw Lines）
    n = len(x)
    xm, ym = x.mean(), y.mean()
    slope = np.sum((x - xm) * (y - ym)) / (np.sum((x - xm) ** 2) + 1e-12)
    intercept = ym - slope * xm
    solve_data["slope"] = round(float(slope), 6)
    solve_data["intercept"] = round(float(intercept), 4)

    if slope >= SLOPE_MARGIN:
        answer = "increasing"
    elif slope <= -SLOPE_MARGIN:
        answer = "decreasing"
    else:
        answer = "no clear change"
    return (float(slope), answer, solve_data)


# ---------------------------------------------------------------------------
# Preview：L3-1/L3-3 Just... RGB Draw the dotted four quall，CHM No quadrants；L3-2 None of the whole picture ROI
# ---------------------------------------------------------------------------

def _draw_full_image_quadrants(ax, H: int, W: int, color: str = "red"):
    """Yes. ax Draw the entire cross dash (four quares)）。"""
    mid_r, mid_c = H / 2.0, W / 2.0
    ax.axhline(y=mid_r, color=color, linewidth=1, alpha=0.8, linestyle="--")
    ax.axvline(x=mid_c, color=color, linewidth=1, alpha=0.8, linestyle="--")


def render_preview_l3_quadrant(
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """L3-1 / L3-3：left RGB、right CHM；Just... RGB Draw a four-quare dotted line，CHM No quadrants。chm_preview_roi Yeah. L3 No impact (retention of interface)）。"""
    _ = chm_preview_roi  # With other levels CLI Unanimously; no mandate ROI Overlay
    if colorbar_mode not in COLORBAR_MODE_CHOICES:
        raise ValueError(f"Unknown colorbar_mode: {colorbar_mode}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = chm_m.shape
    vmin, vmax = _chm_display_bounds(chm_m)

    fig, axs = plt.subplots(
        1, 3,
        figsize=(11, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm, ax_cbar = axs

    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")
    _draw_full_image_quadrants(ax_rgb, H, W)

    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")

    ticks_used: Optional[np.ndarray] = None
    if colorbar_mode == "blank":
        ax_cbar.axis("off")
    else:
        cb = fig.colorbar(im, cax=ax_cbar)
        cb.set_label("Height (m)")
        ax_cbar.yaxis.set_ticks_position("right")
        ax_cbar.yaxis.set_label_position("right")
        if fixed_ticks is not None:
            ticks = np.asarray(fixed_ticks, dtype=np.float64)
            cb.set_ticks(ticks)
        else:
            ticks = np.asarray(cb.get_ticks(), dtype=np.float64)
            if ticks.size == 0:
                ticks = np.linspace(vmin, vmax, num=5, dtype=np.float64)
        eps = 1e-9 * max(1.0, abs(vmax - vmin))
        ticks = ticks[(ticks >= vmin - eps) & (ticks <= vmax + eps)]
        if ticks.size == 0:
            ticks = np.linspace(vmin, vmax, num=5, dtype=np.float64)
        cb.set_ticks(ticks)
        ticks_used = np.asarray(ticks, dtype=np.float64)
        if colorbar_mode in {"tick_shift_plus2", "tick_scale_x1_5", "tick_scale_x2"}:
            if colorbar_mode == "tick_shift_plus2":
                mapped = ticks + 2.0
            elif colorbar_mode == "tick_scale_x1_5":
                mapped = ticks * 1.5
            else:
                mapped = ticks * 2.0
            cb.set_ticks(ticks)
            cb.set_ticklabels([_format_tick_label(float(v)) for v in mapped])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.05)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)

    if multi_rgb_path is not None and multi_chm_path is not None:
        def _q(ax: plt.Axes) -> None:
            _draw_full_image_quadrants(ax, H, W)

        save_multi_rgb_chm_3col(
            rgb_aligned,
            chm_m,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            title_fs=12,
            draw_rgb_extra=_q,
            draw_chm_extra=None,
        )
    return ticks_used


def render_preview_l3_no_roi(
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """L3-2：Whole RGB + CHM，No painting. ROI Do not draw quadrant lines。chm_preview_roi Yeah. L3 No impact。"""
    _ = chm_preview_roi
    if colorbar_mode not in COLORBAR_MODE_CHOICES:
        raise ValueError(f"Unknown colorbar_mode: {colorbar_mode}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vmin, vmax = _chm_display_bounds(chm_m)

    fig, axs = plt.subplots(
        1, 3,
        figsize=(11, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm, ax_cbar = axs

    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")

    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")

    ticks_used: Optional[np.ndarray] = None
    if colorbar_mode == "blank":
        ax_cbar.axis("off")
    else:
        cb = fig.colorbar(im, cax=ax_cbar)
        cb.set_label("Height (m)")
        ax_cbar.yaxis.set_ticks_position("right")
        ax_cbar.yaxis.set_label_position("right")
        if fixed_ticks is not None:
            ticks = np.asarray(fixed_ticks, dtype=np.float64)
            cb.set_ticks(ticks)
        else:
            ticks = np.asarray(cb.get_ticks(), dtype=np.float64)
            if ticks.size == 0:
                ticks = np.linspace(vmin, vmax, num=5, dtype=np.float64)
        eps = 1e-9 * max(1.0, abs(vmax - vmin))
        ticks = ticks[(ticks >= vmin - eps) & (ticks <= vmax + eps)]
        if ticks.size == 0:
            ticks = np.linspace(vmin, vmax, num=5, dtype=np.float64)
        cb.set_ticks(ticks)
        ticks_used = np.asarray(ticks, dtype=np.float64)
        if colorbar_mode in {"tick_shift_plus2", "tick_scale_x1_5", "tick_scale_x2"}:
            if colorbar_mode == "tick_shift_plus2":
                mapped = ticks + 2.0
            elif colorbar_mode == "tick_scale_x1_5":
                mapped = ticks * 1.5
            else:
                mapped = ticks * 2.0
            cb.set_ticks(ticks)
            cb.set_ticklabels([_format_tick_label(float(v)) for v in mapped])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.05)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)

    if multi_rgb_path is not None and multi_chm_path is not None:
        save_multi_rgb_chm_3col(
            rgb_aligned,
            chm_m,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            title_fs=12,
        )
    return ticks_used


def _save_legend_ablation_samples_l3_quadrant(
    legend_dirs: Optional[Dict[str, Path]],
    sample_png_name: str,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    no_title: bool,
    cmap: str,
    chm_preview_roi: bool,
    base_ticks: Optional[np.ndarray] = None,
) -> None:
    if legend_dirs is None:
        return
    render_preview_l3_quadrant(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="blank",
        fixed_ticks=base_ticks,
    )
    render_preview_l3_quadrant(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend3_1"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_shift_plus2",
        fixed_ticks=base_ticks,
    )
    render_preview_l3_quadrant(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend3_2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x1_5",
        fixed_ticks=base_ticks,
    )
    render_preview_l3_quadrant(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend3_3"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x2",
        fixed_ticks=base_ticks,
    )


def _save_legend_ablation_samples_l3_no_roi(
    legend_dirs: Optional[Dict[str, Path]],
    sample_png_name: str,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    no_title: bool,
    cmap: str,
    chm_preview_roi: bool,
    base_ticks: Optional[np.ndarray] = None,
) -> None:
    if legend_dirs is None:
        return
    render_preview_l3_no_roi(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="blank",
        fixed_ticks=base_ticks,
    )
    render_preview_l3_no_roi(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend3_1"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_shift_plus2",
        fixed_ticks=base_ticks,
    )
    render_preview_l3_no_roi(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend3_2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x1_5",
        fixed_ticks=base_ticks,
    )
    render_preview_l3_no_roi(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        legend_dirs["legend3_3"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x2",
        fixed_ticks=base_ticks,
    )


def _save_ablation_cmap_samples_l3_quadrant(
    out_dir: Path,
    sample_png_name: str,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    no_title: bool,
    chm_preview_roi: bool,
    enabled: bool = False,
) -> None:
    if not enabled:
        return
    for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
        dst_dir = out_dir / folder_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        render_preview_l3_quadrant(
            chm_path,
            naip_path,
            rgb_aligned,
            chm_m,
            dst_dir / sample_png_name,
            no_title=no_title,
            cmap=cmap_name,
            chm_preview_roi=chm_preview_roi,
        )


def _save_ablation_cmap_samples_l3_no_roi(
    out_dir: Path,
    sample_png_name: str,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    no_title: bool,
    chm_preview_roi: bool,
    enabled: bool = False,
) -> None:
    if not enabled:
        return
    for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
        dst_dir = out_dir / folder_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        render_preview_l3_no_roi(
            chm_path,
            naip_path,
            rgb_aligned,
            chm_m,
            dst_dir / sample_png_name,
            no_title=no_title,
            cmap=cmap_name,
            chm_preview_roi=chm_preview_roi,
        )


def render_debug_l3_2(
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    trend_direction: str,
    slope: float,
    intercept: float,
    vmin: float,
    vmax: float,
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
) -> None:
    """L3-2 debug：and preview Same layout, only CHM Up-draw regression line (global trend by column or row)）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = chm_m.shape

    fig, axs = plt.subplots(
        1, 3,
        figsize=(11, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm, ax_cbar = axs

    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")

    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")

    # Back to Line y = slope * x + intercept，of which x Index to columns or rows
    if trend_direction == "left_to_right":
        x = np.arange(W, dtype=float)
    else:
        # top_to_bottom：The regression is made of line indexes, which are still mapd to the cross-axis to make them visible.
        x = np.arange(H, dtype=float)
    y_val = slope * x + intercept
    # Map height to image line coordinates: high value up (close to top)）
    y_plot = (vmax - y_val) / (vmax - vmin + 1e-12) * (H - 1)
    ax_chm.plot(x, y_plot, color="red", linewidth=2, alpha=0.9)

    cb = fig.colorbar(im, cax=ax_cbar)
    cb.set_label("Height (m)")
    ax_cbar.yaxis.set_ticks_position("right")
    ax_cbar.yaxis.set_label_position("right")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.05)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)


def _mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """(r0, r1, c0, c1) External Rectangle。"""
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return 0, 0, 0, 0
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def render_debug_l3_1(
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    debug_info: Dict[str, Any],
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
) -> None:
    """L3-1 debug：and preview Same layout, superpositioned lead structure and sub-larger structure position (flank box, peak array point)）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = chm_m.shape
    vmin, vmax = _chm_display_bounds(chm_m)

    fig, axs = plt.subplots(
        1, 3,
        figsize=(11, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm, ax_cbar = axs

    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")
    _draw_full_image_quadrants(ax_rgb, H, W)

    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")

    # Lead / Minor: Spots in rectangle frame, peaks in scattering point
    if "dominant_mask" in debug_info:
        dm = debug_info["dominant_mask"]
        rm = debug_info.get("runner_up_mask")
        r0, r1, c0, c1 = _mask_to_bbox(dm)
        if r1 > r0 and c1 > c0:
            for ax in (ax_rgb, ax_chm):
                rect = mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="lime", linewidth=2)
                ax.add_patch(rect)
        if rm is not None:
            r0, r1, c0, c1 = _mask_to_bbox(rm)
            if r1 > r0 and c1 > c0:
                for ax in (ax_rgb, ax_chm):
                    rect = mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="yellow", linewidth=1.5)
                    ax.add_patch(rect)
    else:
        pts = debug_info.get("dominant_points", [])
        pts2 = debug_info.get("runner_up_points", [])
        if pts:
            cols = [p[1] for p in pts]
            rows = [p[0] for p in pts]
            for ax in (ax_rgb, ax_chm):
                ax.scatter(cols, rows, c="lime", s=8, alpha=0.9)
            if pts2:
                cols2 = [p[1] for p in pts2]
                rows2 = [p[0] for p in pts2]
                for ax in (ax_rgb, ax_chm):
                    ax.scatter(cols2, rows2, c="yellow", s=6, alpha=0.8)

    cb = fig.colorbar(im, cax=ax_cbar)
    cb.set_label("Height (m)")
    ax_cbar.yaxis.set_ticks_position("right")
    ax_cbar.yaxis.set_label_position("right")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.05)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)


def render_debug_l3_3(
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    debug_info: Dict[str, Any],
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
) -> None:
    """L3-3 debug：and preview Same layout, with red marking the correct answer quadrant area and pixels of the target structure in the second quadrant。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = chm_m.shape
    vmin, vmax = _chm_display_bounds(chm_m)
    qmask = debug_info["qmask"]
    dom_q = debug_info["dominant_quadrant_idx"]
    second_q = debug_info["second_quadrant_idx"]
    structure_mask = debug_info["structure_mask"].astype(bool)

    fig, axs = plt.subplots(
        1, 3,
        figsize=(11, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm, ax_cbar = axs

    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")
    _draw_full_image_quadrants(ax_rgb, H, W)

    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")

    mid_r, mid_c = H // 2, W // 2
    # Correct answer quadrant to rectangle
    if dom_q == 0:
        r0, r1, c0, c1 = 0, mid_r, 0, mid_c
    elif dom_q == 1:
        r0, r1, c0, c1 = 0, mid_r, mid_c, W
    elif dom_q == 2:
        r0, r1, c0, c1 = mid_r, H, 0, mid_c
    else:
        r0, r1, c0, c1 = mid_r, H, mid_c, W
    for ax in (ax_rgb, ax_chm):
        rect = mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=True, facecolor="red", alpha=0.2, edgecolor="red", linewidth=1.5)
        ax.add_patch(rect)
    # Target structure pixels within the correct answer quadrant (bright reder)）
    dom_mask = structure_mask & (qmask == dom_q)
    if np.any(dom_mask):
        overlay_dom = np.zeros((H, W, 4))
        overlay_dom[dom_mask, 0] = 1
        overlay_dom[dom_mask, 3] = 0.6
        for ax in (ax_rgb, ax_chm):
            ax.imshow(overlay_dom, extent=(0, W, H, 0), interpolation="nearest")
    # Target structure pixels within the second elephant limit (same brightness, easy to compare)）
    second_mask = structure_mask & (qmask == second_q)
    if np.any(second_mask):
        overlay = np.zeros((H, W, 4))
        overlay[second_mask, 0] = 1
        overlay[second_mask, 3] = 0.6
        for ax in (ax_rgb, ax_chm):
            ax.imshow(overlay, extent=(0, W, H, 0), interpolation="nearest")

    cb = fig.colorbar(im, cax=ax_cbar)
    cb.set_label("Height (m)")
    ax_cbar.yaxis.set_ticks_position("right")
    ax_cbar.yaxis.set_label_position("right")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.05)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)


# ---------------------------------------------------------------------------
# L3-1 Special Structural Location
# ---------------------------------------------------------------------------

def build_l3_1(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """L3-1：Five special types of structures, figure IV quadrant; by (structure_type, quadrant) Balance；jsonl generating by recording data lists; debug Figure。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    debug_dir = out_dir / "debug"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    preview_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l3_1.jsonl"

    rng = random.Random(seed)
    by_key: Dict[Tuple[str, int], List[Dict]] = {}
    for st in L3_1_STRUCTURE_TYPES:
        for q in range(4):
            by_key[(st, q)] = []

    total_pairs = len(pairs)
    print(f"[L3-1] Start Scanning {total_pairs} A pair.…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L3-1: Scanned {pair_idx + 1}/{total_pairs}", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        for st in L3_1_STRUCTURE_TYPES:
            res = l3_1_structure_quadrant(chm_m, st, valid_mask)
            if res is None:
                continue
            q, solve_data, debug_info = res
            options = [{"key": QUADRANT_KEYS[i], "text": QUADRANT_NAMES[i]} for i in range(4)]
            by_key[(st, q)].append({
                "solve_data": solve_data,
                "options": options,
                "gt": QUADRANT_KEYS[q],
                "chm_m": chm_m,
                "rgb_chm": rgb_chm,
                "chm_p": chm_p,
                "naip_p": naip_p,
                "debug_info": debug_info,
            })
        chm_ds.close()
        # If you specify n，& Each (structure_type, quadrant) All samples collected and finished scans early enough to be debuggered
        if n is not None and n > 0:
            target_per = max(1, n // (len(L3_1_STRUCTURE_TYPES) * 4))
            if all(len(by_key[k]) >= target_per for k in by_key):
                print(f"  L3-1: Each (structure_type, quadrant) At least. {target_per} Bar, finish the scan early.", flush=True)
                break

    min_per = max(1, (n or 999999) // (len(L3_1_STRUCTURE_TYPES) * 4))
    chosen = []
    for k in by_key:
        rng.shuffle(by_key[k])
        chosen.extend(by_key[k][:min_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num_chosen = len(chosen)
    print(f"[L3-1] Total {num_chosen} articles;writing GT、Preview and debug…", flush=True)
    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            # jsonl Order：id, chm_path, naip_path, Task Fields..., options, gt
            out_rec = {
                "id": f"l3_1_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(item["chm_m"].shape[0]), int(item["chm_m"].shape[1])],
            }
            sd = item["solve_data"]
            out_rec["structure_type"] = sd["structure_type"]
            out_rec["definition_params"] = sd["definition_params"]
            out_rec["dominant_structure_size"] = sd["dominant_structure_size"]
            out_rec["runner_up_size"] = sd["runner_up_size"]
            out_rec["dominant_structure_location"] = sd["dominant_structure_location"]
            out_rec["dominant_quadrant"] = sd["dominant_quadrant"]
            out_rec["options"] = item["options"]
            out_rec["gt"] = item["gt"]
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            sample_name = f"l3_1_{idx}.png"
            preview_ticks = render_preview_l3_quadrant(
                item["chm_p"], item["naip_p"],
                item["rgb_chm"], item["chm_m"],
                preview_dir / sample_name,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / sample_name,
                multi_chm_path=multi_chm_dir / sample_name,
            )
            _save_legend_ablation_samples_l3_quadrant(
                legend_dirs,
                sample_name,
                item["chm_p"],
                item["naip_p"],
                item["rgb_chm"],
                item["chm_m"],
                no_title,
                cmap,
                chm_preview_roi,
                base_ticks=preview_ticks,
            )
            _save_ablation_cmap_samples_l3_quadrant(
                out_dir,
                sample_name,
                item["chm_p"],
                item["naip_p"],
                item["rgb_chm"],
                item["chm_m"],
                no_title,
                chm_preview_roi,
                enabled=ablation,
            )
            render_debug_l3_1(
                item["rgb_chm"], item["chm_m"],
                item["debug_info"],
                debug_dir / f"l3_1_{idx}.png",
                no_title=no_title,
                cmap=cmap,
            )
    print(f"[L3-1] completed：{num_chosen} Article -> {gt_path}, debug -> {debug_dir}", flush=True)


# ---------------------------------------------------------------------------
# L3-2 Overall height trends
# ---------------------------------------------------------------------------

TREND_OPTIONS = [{"key": "A", "text": "increasing"}, {"key": "B", "text": "decreasing"}, {"key": "C", "text": "no clear change"}]
TREND_ANSWER_TO_KEY = {"increasing": "A", "decreasing": "B", "no clear change": "C"}


def build_l3_2(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """L3-2：Left to Right/Top to bottom two directions, three options balanced；jsonl Order id/chm_path/naip_path/.../options/gt；Generate debug Trends。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    debug_dir = out_dir / "debug"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    preview_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l3_2.jsonl"

    rng = random.Random(seed)
    by_key: Dict[Tuple[str, str], List[Dict]] = {}
    for direction in ("left_to_right", "top_to_bottom"):
        for ans in ("increasing", "decreasing", "no clear change"):
            by_key[(direction, ans)] = []

    total_pairs = len(pairs)
    print(f"[L3-2] Start Scanning {total_pairs} A pair.…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L3-2: Scanned {pair_idx + 1}/{total_pairs}", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        for direction in ("left_to_right", "top_to_bottom"):
            slope, answer, solve_data = global_trend_slope(chm_m, direction, valid_mask)
            if answer is None:
                continue
            by_key[(direction, answer)].append({
                "solve_data": solve_data,
                "options": TREND_OPTIONS,
                "gt": TREND_ANSWER_TO_KEY[answer],
                "answer_text": answer,
                "chm_m": chm_m,
                "rgb_chm": rgb_chm,
                "chm_p": chm_p,
                "naip_p": naip_p,
            })
        chm_ds.close()
        # If you specify n，& Each (direction, answer) We’ll finish the scan before we get enough samples.
        if n is not None and n > 0:
            target_per = max(1, n // 6)
            if all(len(by_key[k]) >= target_per for k in by_key):
                print(f"  L3-2: Each (direction, answer) At least. {target_per} Bar, finish the scan early.", flush=True)
                break

    min_per = max(1, (n or 999999) // 6)
    chosen = []
    for k in by_key:
        rng.shuffle(by_key[k])
        chosen.extend(by_key[k][:min_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num_chosen = len(chosen)
    print(f"[L3-2] Total {num_chosen} articles;writing GT、Preview and debug…", flush=True)
    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            sd = item["solve_data"]
            # jsonl Order：id, chm_path, naip_path, Task Fields..., options, gt
            out_rec = {
                "id": f"l3_2_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(item["chm_m"].shape[0]), int(item["chm_m"].shape[1])],
                "trend_direction": sd["trend_direction"],
                "slope": sd["slope"],
                "intercept": sd.get("intercept"),
                "answer_text": item["answer_text"],
            }
            if "per_column_mean" in sd:
                out_rec["per_column_mean"] = sd["per_column_mean"]
            if "per_row_mean" in sd:
                out_rec["per_row_mean"] = sd["per_row_mean"]
            out_rec["options"] = item["options"]
            out_rec["gt"] = item["gt"]
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            sample_name = f"l3_2_{idx}.png"
            preview_ticks = render_preview_l3_no_roi(
                item["chm_p"], item["naip_p"],
                item["rgb_chm"], item["chm_m"],
                preview_dir / sample_name,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / sample_name,
                multi_chm_path=multi_chm_dir / sample_name,
            )
            _save_legend_ablation_samples_l3_no_roi(
                legend_dirs,
                sample_name,
                item["chm_p"],
                item["naip_p"],
                item["rgb_chm"],
                item["chm_m"],
                no_title,
                cmap,
                chm_preview_roi,
                base_ticks=preview_ticks,
            )
            _save_ablation_cmap_samples_l3_no_roi(
                out_dir,
                sample_name,
                item["chm_p"],
                item["naip_p"],
                item["rgb_chm"],
                item["chm_m"],
                no_title,
                chm_preview_roi,
                enabled=ablation,
            )
            vmin, vmax = _chm_display_bounds(item["chm_m"])
            render_debug_l3_2(
                item["rgb_chm"], item["chm_m"],
                sd["trend_direction"], float(sd["slope"]), float(sd.get("intercept", 0.0)), vmin, vmax,
                debug_dir / f"l3_2_{idx}.png",
                no_title=no_title,
                cmap=cmap,
            )
    print(f"[L3-2] completed：{num_chosen} Article -> {gt_path}, debug -> {debug_dir}", flush=True)


# ---------------------------------------------------------------------------
# L3-3 Special structures with the highest distribution
# ---------------------------------------------------------------------------

def build_l3_3(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    quad_diff_min: float = L3_3_QUAD_DIFF_MIN,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """L3-3：Five special types of structure, schematic four quadrant；jsonl generating by recording data lists; debug Figure (right quadrant)+Second Elephant Target Pixels Red）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    debug_dir = out_dir / "debug"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    preview_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l3_3.jsonl"

    rng = random.Random(seed)
    by_key: Dict[Tuple[str, int], List[Dict]] = {}
    for st in L3_3_STRUCTURE_TYPES:
        for q in range(4):
            by_key[(st, q)] = []

    total_pairs = len(pairs)
    print(f"[L3-3] Start Scanning {total_pairs} A pair.…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L3-3: Scanned {pair_idx + 1}/{total_pairs}", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        for st in L3_3_STRUCTURE_TYPES:
            res = l3_3_quadrant_counts(chm_m, st, valid_mask)
            if res is None:
                continue
            counts, solve_data, debug_info = res
            total = sum(counts)
            if total == 0:
                continue
            if solve_data["quadrant_margin"] < quad_diff_min:
                continue
            max_q = np.argmax(counts)
            options = [{"key": QUADRANT_KEYS[i], "text": QUADRANT_NAMES[i]} for i in range(4)]
            by_key[(st, max_q)].append({
                "solve_data": solve_data,
                "options": options,
                "gt": solve_data["dominant_quadrant"],
                "chm_m": chm_m,
                "rgb_chm": rgb_chm,
                "chm_p": chm_p,
                "naip_p": naip_p,
                "debug_info": debug_info,
            })
        chm_ds.close()
        # If you specify n，& Each (structure_type, quadrant) We’ll finish the scan before we get enough samples.
        if n is not None and n > 0:
            target_per = max(1, n // (len(L3_3_STRUCTURE_TYPES) * 4))
            if all(len(by_key[k]) >= target_per for k in by_key):
                print(f"  L3-3: Each (structure_type, quadrant) At least. {target_per} Bar, finish the scan early.", flush=True)
                break

    min_per = max(1, (n or 999999) // (len(L3_3_STRUCTURE_TYPES) * 4))
    chosen = []
    for k in by_key:
        rng.shuffle(by_key[k])
        chosen.extend(by_key[k][:min_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num_chosen = len(chosen)
    print(f"[L3-3] Total {num_chosen} articles;writing GT、Preview and debug…", flush=True)
    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            sd = item["solve_data"]
            # jsonl Order：id, chm_path, naip_path, Task Fields..., options, gt
            out_rec = {
                "id": f"l3_3_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(item["chm_m"].shape[0]), int(item["chm_m"].shape[1])],
                "structure_type": sd["structure_type"],
                "definition_params": sd["definition_params"],
                "quadrant_distribution": sd["quadrant_distribution"],
                "dominant_quadrant": sd["dominant_quadrant"],
                "quadrant_margin": sd["quadrant_margin"],
                "options": item["options"],
                "gt": item["gt"],
            }
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            sample_name = f"l3_3_{idx}.png"
            preview_ticks = render_preview_l3_quadrant(
                item["chm_p"], item["naip_p"],
                item["rgb_chm"], item["chm_m"],
                preview_dir / sample_name,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / sample_name,
                multi_chm_path=multi_chm_dir / sample_name,
            )
            _save_legend_ablation_samples_l3_quadrant(
                legend_dirs,
                sample_name,
                item["chm_p"],
                item["naip_p"],
                item["rgb_chm"],
                item["chm_m"],
                no_title,
                cmap,
                chm_preview_roi,
                base_ticks=preview_ticks,
            )
            _save_ablation_cmap_samples_l3_quadrant(
                out_dir,
                sample_name,
                item["chm_p"],
                item["naip_p"],
                item["rgb_chm"],
                item["chm_m"],
                no_title,
                chm_preview_roi,
                enabled=ablation,
            )
            render_debug_l3_3(
                item["rgb_chm"], item["chm_m"],
                item["debug_info"],
                debug_dir / f"l3_3_{idx}.png",
                no_title=no_title,
                cmap=cmap,
            )
    print(f"[L3-3] completed：{num_chosen} Article -> {gt_path}, debug -> {debug_dir}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _abs_path(p: str) -> Path:
    return Path(p).resolve()


def main():
    parser = argparse.ArgumentParser(description="L3 Three missions. GT and preview generation (intellectual structure)）")
    parser.add_argument("--data", type=_abs_path, default=None, help="Data Directory")
    parser.add_argument("--out_root", type=_abs_path, default=None, help="Output Root Directory (Default) data/gt_l3_output）")
    parser.add_argument("--n", type=int, default=None, help="Maximum sample per mission")
    parser.add_argument("--no_title", action="store_true", help="Preview map does not show title")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cmap", type=str, default=DEFAULT_CMAP, choices=CMAP_CHOICES, help="CHM/Colour Scheme")
    parser.add_argument("--ablation", action="store_true", help="Enable Seduction Mode (with L1 Alignment）")
    parser.add_argument(
        "--chm_preview_roi",
        action="store_true",
        help="Consistency with other levels：L3 None ROI superposition, this parameter is not working",
    )

    sub = parser.add_subparsers(dest="task", required=True)
    for t in ["L3-1", "L3-2", "L3-3"]:
        sp = sub.add_parser(t.replace("-", "_").lower(), help=f"Generate Task {t}")
        sp.set_defaults(task=t)
    all_sp = sub.add_parser("all", help="One-time generation L3-1 to L3-3")
    all_sp.set_defaults(task="all")

    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    data_root = args.data or (script_dir.parent / "data")
    out_root = args.out_root or (script_dir.parent / "data" / "gt_l3_output")

    if not data_root.exists():
        raise SystemExit(f"Data Directory does not exist: {data_root}")

    print("I’m finding it. CHM/NAIP Match…", flush=True)
    pairs = discover_pairs(data_root)
    if not pairs:
        raise SystemExit("No one found CHM/NAIP Match")
    print(f"Loaded {len(pairs)} pairs;out: {out_root}", flush=True)

    n = getattr(args, "n", None) or args.n
    no_title = getattr(args, "no_title", False) or args.no_title
    seed = getattr(args, "seed", 42) or args.seed
    cmap = getattr(args, "cmap", DEFAULT_CMAP) or DEFAULT_CMAP
    ablation = bool(getattr(args, "ablation", False))
    chm_preview_roi = bool(getattr(args, "chm_preview_roi", False))

    if args.task == "L3-1":
        print("========== Task L3-1 Special Structural Location ==========", flush=True)
        build_l3_1(pairs, data_root, out_root / "L3-1", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L3-2":
        print("========== Task L3-2 Overall height trends ==========", flush=True)
        build_l3_2(pairs, data_root, out_root / "L3-2", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L3-3":
        print("========== Task L3-3 Special structures with the highest distribution ==========", flush=True)
        build_l3_3(pairs, data_root, out_root / "L3-3", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "all":
        print("========== L3-1 ==========", flush=True)
        build_l3_1(pairs, data_root, out_root / "L3-1", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        print("========== L3-2 ==========", flush=True)
        build_l3_2(pairs, data_root, out_root / "L3-2", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        print("========== L3-3 ==========", flush=True)
        build_l3_3(pairs, data_root, out_root / "L3-3", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    else:
        raise SystemExit(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()
