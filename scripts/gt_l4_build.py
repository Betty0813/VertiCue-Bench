#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gt_l4_build.py

According to tasks.md Medium L4 THREE MANDATE DEFINITIONS, FROM data/ Down CHM-NAIP Data generation GT And Preview。
- General segment (matching discovery)、CHM/NAIP Read and match) gt_l1_build.py；Data only from 10-381/381 Read。
- L4-1：RGB Rendering on whole picture 4 One. ROI Rectangle Box A/B/C/D，Here you go. 1 One. CHM Crop Blocks query，Ask which one? ROI It’s... CHM Mode and that query Best Match。
- L4-2：RGB Rendering on whole picture 1 One. ROI-A，Right side. 4 One. CHM Crop Blocks A/B/C/D，Ask which one? CHM Crop blocks with ROI-A It’s... CHM Mode best matches。
- L4-3：Counter-factal consistency（CHM swap）：Same RGB + Two. CHM（real/swapped），Ask which one is more consistent.（GT=real）；Parameters from configs/l5_config.jsonl It’s... L5_2 reading;out of only previews/（Do Not Output previews_1）。
- L4-1/L4-2 It’s... GT All through L4 Matching score S_total(q, c)（docs/L4 Match fraction calculation.md）OK.；L4-3 Through Multiscale align_score Allow error confirmation。
- _Other Organiser（L4-1/、L4-2/、L4-3/）、previews/、gt_l4_*.jsonl。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from scipy import ndimage

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg

from gt_multi_image import save_multi_l4_1_rgb_chm, save_multi_l4_2_rgb_chm, save_multi_l4_3_rgb_chm

CHM_NODATA = 65535

# Uniform previews Output Size (Wide), High），and L1-L3 Consistency
PREVIEW_TARGET_SIZE = (1755, 761)
# Sample filter: lower limit of the matching score between the correct and sub-optimal entries
SCORE_MARGIN_MIN = 0.08
# Tasks previews Subtitle（RGB/CHM）Uniform
TITLE_FONTSIZE = 12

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
    """
    Will preview PNG Normalize to fixed size：
    - If height equals target、Height is the same but narrower in width: right and left symmetry padding（- Yes, sir.；
    - Other cases (broader or higher)）：Scale Total target Dimensions。
    """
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

    # resize To target size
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

# Sample and Rendering-Related Constants (and L1/L2 Consistency margin constraints）
EDGE_MARGIN = 28  # Minimum pixels from the edge of the image, ensuring rectangle frames and letters labels do not exceed boundaries
ROI_SIZE = 64  # ROI / CHM Crop block edge length (pixels)），Promise. query Same size as the candidate block
NODATA_RATIO_MAX = 0.01  # ROI / Crop in Block NoData Upper limit of share
# L4-1 Specialized: multiple ROI Allow for a more compact layout, as long as there is no overlap.；cluster Four radius control. ROI Close to each other, make sure. RGB The texture is as close as possible.
MIN_GAP_L4_1 = ROI_SIZE // 2
CLUSTER_RADIUS_L4_1 = ROI_SIZE * 2

OPTION_KEYS = "ABCD"

# L4 Matching the categories in the score tau Hyperparameter (reciprocal as required)）
TAU_MEAN = 2.0
TAU_STD = 1.0
TAU_HIGH_FRAC = 0.2
TAU_QUAD = 2.0
TAU_HIGH_AREA = 0.15
TAU_HIGH_CTR = 0.35
TAU_LOW_AREA = 0.15
TAU_LOW_CTR = 0.35

# Sample filter: lower limit of the matching score between the correct and sub-optimal entries
SCORE_MARGIN_MIN = 0.08

# L4-3 and L5-2 Unanimously. CHM Dimensions (for) align_score And Preview）
CHM_SIZE_L4_3 = 256


# ---------------------------------------------------------------------------
# L4-3：align_score（gradient + spearman，Multiscale）
# ---------------------------------------------------------------------------


def _downsample_mean(x: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return x
    H, W = x.shape
    h2 = (H // factor) * factor
    w2 = (W // factor) * factor
    if h2 <= 0 or w2 <= 0:
        return x
    x2 = x[:h2, :w2]
    x2 = x2.reshape(h2 // factor, factor, w2 // factor, factor)
    finite = np.isfinite(x2)
    cnt = finite.sum(axis=(1, 3)).astype(np.float32)
    s = np.where(finite, x2, 0.0).sum(axis=(1, 3)).astype(np.float32)
    out = np.full((h2 // factor, w2 // factor), np.nan, dtype=np.float32)
    m = cnt > 0
    out[m] = s[m] / cnt[m]
    return out


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    va = a.reshape(-1)
    vb = b.reshape(-1)
    m = np.isfinite(va) & np.isfinite(vb)
    if int(m.sum()) < 16:
        return 0.0
    xa = va[m].astype(np.float64)
    xb = vb[m].astype(np.float64)
    ra = xa.argsort().argsort().astype(np.float64)
    rb = xb.argsort().argsort().astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb))) + 1e-12
    return float(np.sum(ra * rb) / den)


def align_score_gradient_spearman(
    rgb: np.ndarray,
    chm_m: np.ndarray,
    valid: np.ndarray,
    scales: List[int],
) -> Tuple[float, List[float]]:
    """Multiscale gradient–Spearman Aligning fractions (with L5-2 Normative consistency）。"""
    I = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    gx = ndimage.sobel(I, axis=1, mode="nearest")
    gy = ndimage.sobel(I, axis=0, mode="nearest")
    T = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    H = np.where(np.isfinite(chm_m) & (valid == 1), chm_m.astype(np.float32), np.nan)
    Tm = np.where(valid == 1, T, np.nan)
    corrs: List[float] = []
    for s in scales:
        Td = _downsample_mean(Tm, s)
        Hd = _downsample_mean(H, s)
        corrs.append(_spearman_corr(Td, Hd))
    A = float(np.mean(corrs)) if corrs else 0.0
    return A, corrs


# ---------------------------------------------------------------------------
# Data loading and matching discovery (with L1/L2/L3 Same）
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

    pairs: List[Tuple[Path, Path]] = []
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


def read_naip_warp_to_chm(
    naip_path: Path, chm_ds: rasterio.DatasetReader
) -> Tuple[np.ndarray, np.ndarray]:
    """Will NAIP - Yes, sir. CHM Grid, back rgb [H,W,3]、valid [H,W]。"""
    with rasterio.open(naip_path) as nds:
        rgb = np.stack(
            [nds.read(1), nds.read(2), nds.read(3)], axis=0
        ).astype(np.float32)
        valid = (
            nds.read(5).astype(np.uint8)
            if nds.count >= 5
            else np.ones((nds.height, nds.width), dtype=np.uint8)
        )
        H, W = chm_ds.height, chm_ds.width
        rgb_chm = np.zeros((3, H, W), dtype=np.float32)
        valid_chm = np.zeros((H, W), dtype=np.uint8)
        for c in range(3):
            reproject(
                source=rgb[c],
                destination=rgb_chm[c],
                src_transform=nds.transform,
                src_crs=nds.crs,
                dst_transform=chm_ds.transform,
                dst_crs=chm_ds.crs,
                resampling=Resampling.bilinear,
            )
        reproject(
            source=valid,
            destination=valid_chm,
            src_transform=nds.transform,
            src_crs=nds.crs,
            dst_transform=chm_ds.transform,
            dst_crs=chm_ds.crs,
            resampling=Resampling.nearest,
        )
    rgb_chm = np.clip(rgb_chm / 255.0, 0.0, 1.0).transpose(1, 2, 0)
    valid_chm = (valid_chm == 1).astype(np.uint8)
    return rgb_chm, valid_chm


def _chm_display_bounds(chm_m: np.ndarray) -> Tuple[float, float]:
    """According to CHM Display range for valid value calculations。"""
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
# ROI / Crop blocks sampling (Rectangle Box, with L2 Logically similar）
# ---------------------------------------------------------------------------


def sample_roi_box(
    chm_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: random.Random,
    size: int = ROI_SIZE,
    margin: int = EDGE_MARGIN,
    nodata_ratio_max: float = NODATA_RATIO_MAX,
) -> Optional[List[int]]:
    """Sample one entirely inside the image、NoData Percentage below threshold ROI Box [c0, r0, c1, r1]。"""
    H, W = chm_m.shape
    if H < size + 2 * margin or W < size + 2 * margin:
        return None
    c0 = rng.randint(margin, W - margin - size)
    r0 = rng.randint(margin, H - margin - size)
    c1, r1 = c0 + size, r0 + size
    patch = chm_m[r0:r1, c0:c1]
    valid_patch = np.isfinite(patch) & (valid_mask[r0:r1, c0:c1] == 1)
    if valid_patch.sum() < (1 - nodata_ratio_max) * patch.size:
        return None
    return [c0, r0, c1, r1]


def sample_roi_boxes(
    n: int,
    chm_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: random.Random,
    size: int = ROI_SIZE,
    margin: int = EDGE_MARGIN,
    min_gap_between: int = 0,
) -> Optional[List[List[int]]]:
    """
    Sample n One without the other. ROI box, returns [box1, box2, ...]。
    If min_gap_between > 0，Make at least the pixel spacing between two boxes to avoid rendering too close or overlapping。
    """
    H, W = chm_m.shape
    boxes: List[List[int]] = []
    for _ in range(400):
        if len(boxes) >= n:
            break
        box = sample_roi_box(chm_m, valid_mask, rng, size=size, margin=margin)
        if box is None:
            continue
        c0, r0, c1, r1 = box
        ok = True
        for b in boxes:
            bc0, br0, bc1, br1 = b
            # Allow boundaries to cut, but not overlap
            if not (c1 <= bc0 or c0 >= bc1 or r1 <= br0 or r0 >= br1):
                ok = False
                break
            if min_gap_between > 0:
                gap_x = max(0, bc0 - c1, c0 - bc1)
                gap_y = max(0, br0 - r1, r0 - br1)
                if gap_x < min_gap_between and gap_y < min_gap_between:
                    ok = False
                    break
        if ok:
            boxes.append(box)
    return boxes if len(boxes) == n else None


def crop_patch(chm_m: np.ndarray, box: List[int]) -> np.ndarray:
    """Press [c0, r0, c1, r1] From CHM Crop patch。"""
    c0, r0, c1, r1 = box
    return chm_m[r0:r1, c0:c1].astype(np.float32)


def sample_l4_1_clustered_boxes(
    chm_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: random.Random,
    n: int = 4,
) -> Optional[List[List[int]]]:
    """
    Yes. L4-1 Samples are concentrated in several areas. ROI Box：
    - Take a sample first. anchor ROI；
    - The rest ROI Yes. anchor There must be a dithered radius around it, which guarantees no overlap and spares the edges.；
    - That’s four. ROI It’s... RGB Textures are more likely to come from similar backgrounds, less. 2D Appearance differences。
    """
    H, W = chm_m.shape
    anchor = sample_roi_box(chm_m, valid_mask, rng, size=ROI_SIZE, margin=EDGE_MARGIN)
    if anchor is None:
        return None
    boxes: List[List[int]] = [anchor]

    def _is_valid_box(box: List[int], others: List[List[int]]) -> bool:
        c0, r0, c1, r1 = box
        if c0 < EDGE_MARGIN or r0 < EDGE_MARGIN or c1 > W - EDGE_MARGIN or r1 > H - EDGE_MARGIN:
            return False
        patch = chm_m[r0:r1, c0:c1]
        valid_patch = np.isfinite(patch) & (valid_mask[r0:r1, c0:c1] == 1)
        if valid_patch.sum() < (1 - NODATA_RATIO_MAX) * patch.size:
            return False
        for bc0, br0, bc1, br1 in others:
            # No overlaps, no moderate proximity
            if not (c1 <= bc0 or c0 >= bc1 or r1 <= br0 or r0 >= br1):
                return False
        return True

    ac0, ar0, ac1, ar1 = anchor
    for _ in range(n - 1):
        success = False
        for _ in range(200):
            # Yes. anchor Around CLUSTER_RADIUS_L4_1 Random shaking in range
            dx = rng.randint(-CLUSTER_RADIUS_L4_1, CLUSTER_RADIUS_L4_1)
            dy = rng.randint(-CLUSTER_RADIUS_L4_1, CLUSTER_RADIUS_L4_1)
            c0 = ac0 + dx
            r0 = ar0 + dy
            # Guaranteed to be in the map and reserved EDGE_MARGIN
            c0 = max(EDGE_MARGIN, min(c0, W - EDGE_MARGIN - ROI_SIZE))
            r0 = max(EDGE_MARGIN, min(r0, H - EDGE_MARGIN - ROI_SIZE))
            c1, r1 = c0 + ROI_SIZE, r0 + ROI_SIZE
            box = [c0, r0, c1, r1]
            if _is_valid_box(box, boxes):
                boxes.append(box)
                success = True
                break
        if not success:
            return None
    return boxes


# ---------------------------------------------------------------------------
# L4 Match fraction calculation（docs/L4 Match fraction calculation.md）
# ---------------------------------------------------------------------------


def _finite_values(x: np.ndarray) -> np.ndarray:
    v = x[np.isfinite(x)]
    if v.size == 0:
        return np.array([0.0], dtype=np.float32)
    return v.astype(np.float32)


def _sim_from_diff(diff: float, tau: float) -> float:
    if tau <= 0:
        return 0.0
    return float(math.exp(-diff / tau))


def _stats_features(x: np.ndarray) -> Tuple[float, float, float]:
    vals = _finite_values(x)
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    # High threshold：patch Internal P90
    Th = float(np.percentile(vals, 90))
    high_frac = float(np.mean(vals > Th))
    return mean, std, high_frac


def _stats_score(q: np.ndarray, c: np.ndarray) -> Tuple[float, Dict[str, float]]:
    mq, sq, fq = _stats_features(q)
    mc, sc, fc = _stats_features(c)
    d_mean = abs(mq - mc)
    d_std = abs(sq - sc)
    d_high = abs(fq - fc)
    s_mean = _sim_from_diff(d_mean, TAU_MEAN)
    s_std = _sim_from_diff(d_std, TAU_STD)
    s_high = _sim_from_diff(d_high, TAU_HIGH_FRAC)
    s_stats = 0.4 * s_mean + 0.3 * s_std + 0.3 * s_high
    detail = {
        "d_mean": round(d_mean, 4),
        "d_std": round(d_std, 4),
        "d_high_frac": round(d_high, 4),
        "s_mean": round(s_mean, 4),
        "s_std": round(s_std, 4),
        "s_high_frac": round(s_high, 4),
    }
    return float(s_stats), detail


def _resize_for_struct(x: np.ndarray, target: int = 16) -> np.ndarray:
    """Take down to target×target，For structure similarities。"""
    vals = np.where(np.isfinite(x), x, np.nan)
    H, W = vals.shape
    if H == target and W == target:
        return vals
    zoom_r = target / max(H, 1)
    zoom_c = target / max(W, 1)
    # Avoid introducing extra smoothing using nearest neighbour；NaN Yes. 0 Fill, then filter with mask
    z = ndimage.zoom(vals, (zoom_r, zoom_c), order=1)
    return z


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    va = a.reshape(-1)
    vb = b.reshape(-1)
    mask = np.isfinite(va) & np.isfinite(vb)
    if mask.sum() < 4:
        return 0.0
    va = va[mask].astype(np.float64)
    vb = vb[mask].astype(np.float64)
    if va.size < 2 or vb.size < 2:
        return 0.0
    va_mean = va.mean()
    vb_mean = vb.mean()
    num = np.sum((va - va_mean) * (vb - vb_mean))
    den = math.sqrt(np.sum((va - va_mean) ** 2) * np.sum((vb - vb_mean) ** 2)) + 1e-12
    return float(num / den)


def _quadrant_means(x: np.ndarray) -> np.ndarray:
    vals = np.where(np.isfinite(x), x, np.nan)
    H, W = vals.shape
    rmid, cmid = H // 2, W // 2
    quads = [
        vals[:rmid, :cmid],
        vals[:rmid, cmid:],
        vals[rmid:, :cmid],
        vals[rmid:, cmid:],
    ]
    out = []
    for q in quads:
        v = q[np.isfinite(q)]
        if v.size == 0:
            out.append(0.0)
        else:
            out.append(float(np.mean(v)))
    return np.array(out, dtype=np.float32)


def _struct_score(q: np.ndarray, c: np.ndarray) -> Tuple[float, Dict[str, float]]:
    q_small = _resize_for_struct(q)
    c_small = _resize_for_struct(c)
    corr = _pearson_corr(q_small, c_small)
    s_corr = (corr + 1.0) / 2.0
    qm = _quadrant_means(q)
    cm = _quadrant_means(c)
    d_quad = float(np.mean(np.abs(qm - cm)))
    s_quad = _sim_from_diff(d_quad, TAU_QUAD)
    s_struct = 0.6 * s_corr + 0.4 * s_quad
    detail = {
        "corr": round(corr, 4),
        "s_corr": round(s_corr, 4),
        "d_quad": round(d_quad, 4),
        "s_quad": round(s_quad, 4),
    }
    return float(s_struct), detail


def _largest_component_props(
    x: np.ndarray, high: bool
) -> Tuple[float, Tuple[float, float]]:
    """Size ratio and mass of maximum high-value splines or maximum low-value gaps (to be normalized) [0,1]×[0,1]）。"""
    vals = _finite_values(x)
    if vals.size == 0:
        return 0.0, (0.5, 0.5)
    if high:
        thr = float(np.percentile(vals, 90))
        mask = (x > thr) & np.isfinite(x)
    else:
        thr = float(np.percentile(vals, 10))
        mask = (x < thr) & np.isfinite(x)
    if not np.any(mask):
        return 0.0, (0.5, 0.5)
    structure = np.ones((3, 3), dtype=int)
    labeled, n = ndimage.label(mask.astype(np.uint8), structure=structure)
    best_size = 0
    best_centroid = (0.5, 0.5)
    H, W = x.shape
    for i in range(1, n + 1):
        comp = labeled == i
        size = int(comp.sum())
        if size > best_size:
            ys, xs = np.where(comp)
            cy = float(ys.mean()) / max(H - 1, 1)
            cx = float(xs.mean()) / max(W - 1, 1)
            best_size = size
            best_centroid = (cx, cy)
    total = int(np.isfinite(x).sum())
    if total == 0:
        return 0.0, (0.5, 0.5)
    area_ratio = best_size / total
    return float(area_ratio), best_centroid


def _saliency_score(q: np.ndarray, c: np.ndarray) -> Tuple[float, Dict[str, float]]:
    # High Value Deck
    ar_q_h, ctr_q_h = _largest_component_props(q, high=True)
    ar_c_h, ctr_c_h = _largest_component_props(c, high=True)
    d_high_area = abs(ar_q_h - ar_c_h)
    d_high_ctr = math.dist(ctr_q_h, ctr_c_h)
    s_high = 0.5 * _sim_from_diff(d_high_area, TAU_HIGH_AREA) + 0.5 * _sim_from_diff(
        d_high_ctr, TAU_HIGH_CTR
    )

    # Low-value gap
    ar_q_l, ctr_q_l = _largest_component_props(q, high=False)
    ar_c_l, ctr_c_l = _largest_component_props(c, high=False)
    d_low_area = abs(ar_q_l - ar_c_l)
    d_low_ctr = math.dist(ctr_q_l, ctr_c_l)
    s_low = 0.5 * _sim_from_diff(d_low_area, TAU_LOW_AREA) + 0.5 * _sim_from_diff(
        d_low_ctr, TAU_LOW_CTR
    )

    s_sal = 0.5 * s_high + 0.5 * s_low
    detail = {
        "high_area_diff": round(d_high_area, 4),
        "high_ctr_diff": round(d_high_ctr, 4),
        "s_high": round(s_high, 4),
        "low_area_diff": round(d_low_area, 4),
        "low_ctr_diff": round(d_low_ctr, 4),
        "s_low": round(s_low, 4),
    }
    return float(s_sal), detail


def matching_scores(q: np.ndarray, c: np.ndarray) -> Dict[str, float]:
    """
    Calculate L4 Matching score：
      S_total = 0.4 * S_stats + 0.4 * S_struct + 0.2 * S_sal
    Organisation total / stats / struct / sal Four points (all in) [0,1]）。
    """
    s_stats, _ = _stats_score(q, c)
    s_struct, _ = _struct_score(q, c)
    s_sal, _ = _saliency_score(q, c)
    s_total = 0.4 * s_stats + 0.4 * s_struct + 0.2 * s_sal
    return {
        "total": float(s_total),
        "stats": float(s_stats),
        "struct": float(s_struct),
        "sal": float(s_sal),
    }


# ---------------------------------------------------------------------------
# Preview Rendering：L4-1 / L4-2 Puzzle layout (shared whole picture) CHM Colour strips，CHM Crop blocks without separate remap bars）
# ---------------------------------------------------------------------------


def render_preview_l4_1(
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    roi_boxes: Dict[str, List[int]],
    query_box: List[int],
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    L4-1 Preview layout: with L1/L2 Unanimously.（figsize、Interval, subtitle location）。
    Left：RGB Whole + 4 One. ROI boxes; in: the original crop size CHM Crop blocks ( embedded in a sketch size canvas and shown in the centre)）；Right: whole picture CHM Colour strips。
    """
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
    ax_rgb, ax_patch, ax_cbar = axs
    roi_lw = 2.0

    # Left：RGB Whole + Four. ROI Box
    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=TITLE_FONTSIZE)
    ax_rgb.axis("off")
    for label, box in roi_boxes.items():
        c0, r0, c1, r1 = box
        rect = mpatches.Rectangle(
            (c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="red", linewidth=roi_lw
        )
        ax_rgb.add_patch(rect)
        ax_rgb.text(
            c0,
            r0 - 4,
            label,
            color="red",
            fontsize=12,
            weight="bold",
            ha="left",
            va="bottom",
        )

    # Medium：query CHM Crop blocks, keep the size of the crop, embed them with RGB A canvas center of the same size, avoid equal dilation
    q_patch = crop_patch(chm_m, query_box)
    rgb_h, rgb_w = rgb_aligned.shape[:2]
    canvas = np.full((rgb_h, rgb_w), np.nan, dtype=np.float32)
    ph, pw = q_patch.shape
    top = max(0, (rgb_h - ph) // 2)
    left = max(0, (rgb_w - pw) // 2)
    bottom = min(rgb_h, top + ph)
    right = min(rgb_w, left + pw)
    canvas[top:bottom, left:right] = q_patch[: bottom - top, : right - left]
    im = ax_patch.imshow(canvas, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_patch.set_title("CHM", fontsize=TITLE_FONTSIZE)
    ax_patch.axis("off")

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

    _ = chm_preview_roi  # L4-1 It’s... CHM Panel is query Blocks, none ROI boxes;with other scripts CLI Alignment
    if multi_rgb_path is not None and multi_chm_path is not None:
        save_multi_l4_1_rgb_chm(
            rgb_aligned,
            canvas,
            roi_boxes,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            title_fs=TITLE_FONTSIZE,
        )
    return ticks_used


def render_preview_l4_2(
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    roi_a_box: List[int],
    chm_boxes: Dict[str, List[int]],
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    L4-2 Preview layout: with L1/L2 Unanimously.（figsize、Interval, subtitle location）。
    Left：RGB Whole + ROI-A；Medium: four to keep original crop sizes CHM Crop block composition 2×2 mosaic，
    And then I’ll put it on. mosaic Embedded with RGB Displays the same size of canvass and in the centre, so that the visible size of the block and the left side ROI Same frame.，
    and mark below each crop block A/B/C/D；Right: whole picture CHM Colour strips。
    """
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
    ax_rgb, ax_mid, ax_cbar = axs

    # Left：RGB Whole + ROI-A（Total axis size and center CHM Axis.）
    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=TITLE_FONTSIZE)
    ax_rgb.axis("off")
    c0, r0, c1, r1 = roi_a_box
    rect = mpatches.Rectangle(
        (c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="red", linewidth=2.0
    )
    ax_rgb.add_patch(rect)

    # : Construct one 2×2 mosaic，Four. CHM Crop blocks in a grid and a big picture；
    # And then you put that on. mosaic Embedded with RGB A canvas center of the same size, avoid extra scaling, and ensure the size of the upper visual block and the left side ROI Unanimously.。
    if not no_title:
        ax_mid.set_title("CHM", fontsize=TITLE_FONTSIZE)
    ax_mid.axis("off")
    # The gap between the four blocks is magnified as the original. 5 Multiply, make the vertical distance bigger.
    gap = max(1, (ROI_SIZE // 16) * 5)
    mosaic_h = 2 * ROI_SIZE + gap
    mosaic_w = 2 * ROI_SIZE + gap
    mosaic = np.full((mosaic_h, mosaic_w), np.nan, dtype=np.float32)

    def _place(label: str, top: int, left: int) -> None:
        box = chm_boxes[label]
        patch = crop_patch(chm_m, box)
        h, w = patch.shape
        hh = min(ROI_SIZE, h)
        ww = min(ROI_SIZE, w)
        mosaic[top : top + hh, left : left + ww] = patch[:hh, :ww]

    _place("A", 0, 0)
    _place("B", 0, ROI_SIZE + gap)
    _place("C", ROI_SIZE + gap, 0)
    _place("D", ROI_SIZE + gap, ROI_SIZE + gap)

    # Will mosaic Embedded with RGB The same size of the canvas centre
    rgb_h, rgb_w = rgb_aligned.shape[:2]
    canvas = np.full((rgb_h, rgb_w), np.nan, dtype=np.float32)
    top = max(0, (rgb_h - mosaic_h) // 2)
    left = max(0, (rgb_w - mosaic_w) // 2)
    bottom = min(rgb_h, top + mosaic_h)
    right = min(rgb_w, left + mosaic_w)
    canvas[top:bottom, left:right] = mosaic[: bottom - top, : right - left]

    im = ax_mid.imshow(canvas, vmin=vmin, vmax=vmax, cmap=cmap)

    # Mark the option letters at the bottom of each crop (positioned by canvas coordinates)）
    # Font Styles with RGB/CHM Subheadings are identical (Black, by type) TITLE_FONTSIZE，General weight）
    text_kwargs = dict(color="black", fontsize=TITLE_FONTSIZE, ha="center", va="top")
    # A（upper left）
    ax_mid.text(left + ROI_SIZE * 0.5, top + ROI_SIZE + 2, "A", **text_kwargs)
    # B（upper right）
    ax_mid.text(left + ROI_SIZE + gap + ROI_SIZE * 0.5, top + ROI_SIZE + 2, "B", **text_kwargs)
    # C（lower left）
    ax_mid.text(left + ROI_SIZE * 0.5, top + ROI_SIZE + gap + ROI_SIZE + 2, "C", **text_kwargs)
    # D（lower right）
    ax_mid.text(
        left + ROI_SIZE + gap + ROI_SIZE * 0.5,
        top + ROI_SIZE + gap + ROI_SIZE + 2,
        "D",
        **text_kwargs,
    )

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

    _ = chm_preview_roi
    if multi_rgb_path is not None and multi_chm_path is not None:
        save_multi_l4_2_rgb_chm(
            rgb_aligned,
            canvas,
            roi_a_box,
            ROI_SIZE,
            gap,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            title_fs=TITLE_FONTSIZE,
        )
    return ticks_used


# ---------------------------------------------------------------------------
# L4-1 RGB More ROI Match（RGB→CHM）
# ---------------------------------------------------------------------------


def build_l4_1(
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
    """
    L4-1：RGB On the whole picture. 4 One. ROI-A/B/C/D + 1 One. CHM query Crop Blocks。
    - Four. ROI It’s... RGB Textures are drawn from within the same image as far as possible, with space between frames, avoiding overlap and sides；
    - query Crop blocks from whole CHM Crop on, with ROI Same size.（ROI_SIZE×ROI_SIZE）；
    - Four candidates. ROI It’s... CHM patch Calculate matching scores, determined by the highest score candidate GT；
    - Samples to the right option A/B/C/D balance; only retained best_score - second_best_score >= SCORE_MARGIN_MIN Samples of the。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    preview_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l4_1.jsonl"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    if ablation:
        for folder_name in ABLATION_CMAP_DIR_TO_NAME:
            (out_dir / folder_name).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    by_gt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in OPTION_KEYS}

    total_pairs = len(pairs)
    print(f"[L4-1] Start Scanning {total_pairs} One. CHM/NAIP Match…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 50 == 0 or pair_idx == 0:
            print(
                f"  L4-1: Scanned {pair_idx + 1}/{total_pairs} Match", flush=True
            )
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        # Try to sample the image several times
        for _ in range(40):
            # L4-1：Four. ROI Gathering in the same local area.，RGB The texture is closer.
            boxes = sample_l4_1_clustered_boxes(chm_m, valid_mask, rng, n=4)
            if boxes is None:
                continue

            roi_boxes = {label: box for label, box in zip(OPTION_KEYS, boxes)}

            # query_box：Same position for some samples ROI，Some samples used with four ROI It’s all in different places. query，
            # Meet docs/tasks.md Medium“Can include or not include the same position in the candidate ROI”Definitions。
            if rng.random() < 0.5:
                # Same position: from 4 ROI Select one randomly
                query_label = rng.choice(list(OPTION_KEYS))
                query_box = roi_boxes[query_label]
            else:
                # Different position: one extra sample on the whole map is not equal to any ROI Overlapping Boxes
                query_box = None
                for _ in range(80):
                    qb = sample_roi_box(chm_m, valid_mask, rng, size=ROI_SIZE, margin=EDGE_MARGIN)
                    if qb is None:
                        break
                    qc0, qr0, qc1, qr1 = qb
                    overlap = False
                    for c0, r0, c1, r1 in boxes:
                        if not (qc1 <= c0 or qc0 >= c1 or qr1 <= r0 or qr0 >= r1):
                            overlap = True
                            break
                    if not overlap:
                        query_box = qb
                        break
                # If not successfully sampled to the right query，And return to use some ROI As query
                if query_box is None:
                    query_label = rng.choice(list(OPTION_KEYS))
                    query_box = roi_boxes[query_label]
            q_patch = crop_patch(chm_m, query_box)

            # candidate ROI It’s... CHM patch
            scores_per_opt: Dict[str, Dict[str, float]] = {}
            best_key = None
            best_score = -1.0
            second_best = -1.0
            for label in OPTION_KEYS:
                c_patch = crop_patch(chm_m, roi_boxes[label])
                s = matching_scores(q_patch, c_patch)
                scores_per_opt[label] = s
                if s["total"] > best_score:
                    second_best = best_score
                    best_score = s["total"]
                    best_key = label
                elif s["total"] > second_best:
                    second_best = s["total"]

            if best_key is None:
                continue
            margin = best_score - second_best
            if margin < SCORE_MARGIN_MIN:
                continue

            rec: Dict[str, Any] = {
                "chm_path": "",
                "naip_path": "",
                "roi": roi_boxes,
                "query_box": query_box,
                "scores": {
                    label: {
                        "total": round(scores_per_opt[label]["total"], 6),
                        "stats": round(scores_per_opt[label]["stats"], 6),
                        "struct": round(scores_per_opt[label]["struct"], 6),
                        "sal": round(scores_per_opt[label]["sal"], 6),
                    }
                    for label in OPTION_KEYS
                },
                "best_score": round(float(best_score), 6),
                "second_best_score": round(float(second_best), 6),
                "score_margin": round(float(margin), 6),
                "options": [
                    {"key": "A", "text": "ROI-A"},
                    {"key": "B", "text": "ROI-B"},
                    {"key": "C", "text": "ROI-C"},
                    {"key": "D", "text": "ROI-D"},
                ],
                "gt": best_key,
            }
            by_gt[best_key].append(
                {
                    "rec": rec,
                    "chm_m": chm_m,
                    "rgb_chm": rgb_chm,
                    "chm_p": chm_p,
                    "naip_p": naip_p,
                }
            )

        chm_ds.close()
        # Pass it. --n Time: enough for each class target_per_key Stop scanning, so that you can debug
        if n is not None and n > 0:
            target_per_key = max(1, n // len(OPTION_KEYS))
            if min(len(by_gt[k]) for k in OPTION_KEYS) >= target_per_key:
                print(f"  L4-1: Sufficient samples were collected (each) ≥{target_per_key}），End scan early.", flush=True)
                break

    # Sampling with the right option
    keys = list(OPTION_KEYS)
    target_per_key = max(1, (n or 999999) // len(keys))
    chosen: List[Dict[str, Any]] = []
    for k in keys:
        rng.shuffle(by_gt[k])
        chosen.extend(by_gt[k][:target_per_key])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num = len(chosen)
    print(f"[L4-1] Total {num} Bar candidates; writing GT And Preview…", flush=True)
    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            base = item["rec"].copy()
            # naip_path After image_size；Re-record roi/query_box Crop block size (if consistent) roi_size）
            h_img, w_img = item["chm_m"].shape
            # ROI and query_box Both. [c0,r0,c1,r1]
            roi_any = next(iter(base["roi"].values()))
            roi_w = int(roi_any[2] - roi_any[0])
            roi_h = int(roi_any[3] - roi_any[1])
            q = base["query_box"]
            q_w = int(q[2] - q[0])
            q_h = int(q[3] - q[1])

            out_rec: Dict[str, Any] = {
                "id": f"l4_1_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
            }
            if (roi_w == q_w) and (roi_h == q_h):
                out_rec["roi_size"] = [roi_h, roi_w]
            else:
                out_rec["roi_size"] = [roi_h, roi_w]
                out_rec["query_box_size"] = [q_h, q_w]

            out_rec.update(
                {
                    "roi": base["roi"],
                    "query_box": base["query_box"],
                    # Will scores Scale As A/B/C/D Four Options total/stats/struct/sal，Enable downstream resolution
                    "score_total_A": base["scores"]["A"]["total"],
                    "score_stats_A": base["scores"]["A"]["stats"],
                    "score_struct_A": base["scores"]["A"]["struct"],
                    "score_sal_A": base["scores"]["A"]["sal"],
                    "score_total_B": base["scores"]["B"]["total"],
                    "score_stats_B": base["scores"]["B"]["stats"],
                    "score_struct_B": base["scores"]["B"]["struct"],
                    "score_sal_B": base["scores"]["B"]["sal"],
                    "score_total_C": base["scores"]["C"]["total"],
                    "score_stats_C": base["scores"]["C"]["stats"],
                    "score_struct_C": base["scores"]["C"]["struct"],
                    "score_sal_C": base["scores"]["C"]["sal"],
                    "score_total_D": base["scores"]["D"]["total"],
                    "score_stats_D": base["scores"]["D"]["stats"],
                    "score_struct_D": base["scores"]["D"]["struct"],
                    "score_sal_D": base["scores"]["D"]["sal"],
                    "best_score": base["best_score"],
                    "second_best_score": base["second_best_score"],
                    "score_margin": base["score_margin"],
                    "options": base["options"],
                    "gt": base["gt"],
                }
            )
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            sample_name = f"l4_1_{idx}.png"
            base_ticks = render_preview_l4_1(
                item["rgb_chm"],
                item["chm_m"],
                base["roi"],
                base["query_box"],
                preview_dir / sample_name,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / sample_name,
                multi_chm_path=multi_chm_dir / sample_name,
            )
            if legend_dirs is not None:
                render_preview_l4_1(
                    item["rgb_chm"], item["chm_m"], base["roi"], base["query_box"],
                    legend_dirs["legend2"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="blank", fixed_ticks=base_ticks,
                )
                render_preview_l4_1(
                    item["rgb_chm"], item["chm_m"], base["roi"], base["query_box"],
                    legend_dirs["legend3_1"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_shift_plus2", fixed_ticks=base_ticks,
                )
                render_preview_l4_1(
                    item["rgb_chm"], item["chm_m"], base["roi"], base["query_box"],
                    legend_dirs["legend3_2"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x1_5", fixed_ticks=base_ticks,
                )
                render_preview_l4_1(
                    item["rgb_chm"], item["chm_m"], base["roi"], base["query_box"],
                    legend_dirs["legend3_3"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x2", fixed_ticks=base_ticks,
                )
            if ablation:
                for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
                    render_preview_l4_1(
                        item["rgb_chm"], item["chm_m"], base["roi"], base["query_box"],
                        out_dir / folder_name / sample_name,
                        no_title=no_title, cmap=cmap_name, chm_preview_roi=chm_preview_roi,
                    )
    print(f"[L4-1] completed：{num} Article -> {gt_path}, previews -> {preview_dir}", flush=True)


# ---------------------------------------------------------------------------
# L4-2 CHM More ROI Match（CHM→RGB）
# ---------------------------------------------------------------------------


def build_l4_2(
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
    """
    L4-2：Done. RGB In the whole picture ROI-A And four. CHM Crop Blocks A/B/C/D。
    - ROI-A Yes. RGB A rectangle box on the whole picture (and also defined) query Regionally corresponding CHM patch）；
    - Four. CHM Crop blocks of equal size, both of which can be included ROI-A or the same position block, or all the same from different locations；
    - Yeah. query CHM patch With four. candidate CHM patch Calculates matching scores with highest score GT；
    - Samples to the right option A/B/C/D balance; only retained best_score - second_best_score >= SCORE_MARGIN_MIN Samples of the。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    preview_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l4_2.jsonl"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    if ablation:
        for folder_name in ABLATION_CMAP_DIR_TO_NAME:
            (out_dir / folder_name).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    by_gt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in OPTION_KEYS}

    total_pairs = len(pairs)
    print(f"[L4-2] Start Scanning {total_pairs} One. CHM/NAIP Match…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 50 == 0 or pair_idx == 0:
            print(
                f"  L4-2: Scanned {pair_idx + 1}/{total_pairs} Match", flush=True
            )
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        for _ in range(40):
            # Sample first. ROI-A（query region）
            roi_a = sample_roi_box(
                chm_m,
                valid_mask,
                rng,
                size=ROI_SIZE,
                margin=EDGE_MARGIN,
            )
            if roi_a is None:
                continue

            # Re-sampling 4 or 3 One. CHM Crop Blocks：
            #   - Selected sample: included in candidate ROI-A Same position block (strong match)）；
            #   - Another sample: all four candidates from different locations。
            boxes_all: Optional[List[List[int]]] = None
            if rng.random() < 0.5:
                # Mode I: Include the same position ROI-A
                extra_boxes = sample_roi_boxes(
                    3,
                    chm_m,
                    valid_mask,
                    rng,
                    size=ROI_SIZE,
                    margin=EDGE_MARGIN,
                    min_gap_between=ROI_SIZE // 2,
                )
                if extra_boxes is None:
                    continue
                boxes_all = [roi_a] + extra_boxes
            else:
                # Mode 2: All four candidates with ROI-A Different locations
                for _ in range(40):
                    cand_boxes = sample_roi_boxes(
                        4,
                        chm_m,
                        valid_mask,
                        rng,
                        size=ROI_SIZE,
                        margin=EDGE_MARGIN,
                        min_gap_between=ROI_SIZE // 2,
                    )
                    if cand_boxes is None:
                        continue
                    rc0, rr0, rc1, rr1 = roi_a
                    ok = True
                    for c0, r0, c1, r1 in cand_boxes:
                        if not (c1 <= rc0 or c0 >= rc1 or r1 <= rr0 or r0 >= rr1):
                            ok = False
                            break
                    if ok:
                        boxes_all = cand_boxes
                        break
                if boxes_all is None:
                    continue

            rng.shuffle(boxes_all)
            chm_boxes: Dict[str, List[int]] = {
                label: box for label, box in zip(OPTION_KEYS, boxes_all)
            }

            # query patch：ROI-A Corresponding CHM block
            q_patch = crop_patch(chm_m, roi_a)

            scores_per_opt: Dict[str, Dict[str, float]] = {}
            best_key = None
            best_score = -1.0
            second_best = -1.0
            for label in OPTION_KEYS:
                c_patch = crop_patch(chm_m, chm_boxes[label])
                s = matching_scores(q_patch, c_patch)
                scores_per_opt[label] = s
                if s["total"] > best_score:
                    second_best = best_score
                    best_score = s["total"]
                    best_key = label
                elif s["total"] > second_best:
                    second_best = s["total"]

            if best_key is None:
                continue
            margin = best_score - second_best
            if margin < SCORE_MARGIN_MIN:
                continue

            rec: Dict[str, Any] = {
                "chm_path": "",
                "naip_path": "",
                "roi": {"A": roi_a},
                "chm_boxes": chm_boxes,
                "scores": {
                    label: {
                        "total": round(scores_per_opt[label]["total"], 6),
                        "stats": round(scores_per_opt[label]["stats"], 6),
                        "struct": round(scores_per_opt[label]["struct"], 6),
                        "sal": round(scores_per_opt[label]["sal"], 6),
                    }
                    for label in OPTION_KEYS
                },
                "best_score": round(float(best_score), 6),
                "second_best_score": round(float(second_best), 6),
                "score_margin": round(float(margin), 6),
                # Option text by 2×2 Grid Aspect Description
                "options": [
                    {"key": "A", "text": "upper left"},
                    {"key": "B", "text": "upper right"},
                    {"key": "C", "text": "lower left"},
                    {"key": "D", "text": "lower right"},
                ],
                "gt": best_key,
            }
            by_gt[best_key].append(
                {
                    "rec": rec,
                    "chm_m": chm_m,
                    "rgb_chm": rgb_chm,
                    "chm_p": chm_p,
                    "naip_p": naip_p,
                }
            )

        chm_ds.close()
        # Pass it. --n Time: enough for each class target_per_key Stop scanning, so that you can debug
        if n is not None and n > 0:
            target_per_key = max(1, n // len(OPTION_KEYS))
            if min(len(by_gt[k]) for k in OPTION_KEYS) >= target_per_key:
                print(f"  L4-2: Sufficient samples were collected (each) ≥{target_per_key}），End scan early.", flush=True)
                break

    # Sampling with the right option
    keys = list(OPTION_KEYS)
    target_per_key = max(1, (n or 999999) // len(keys))
    chosen: List[Dict[str, Any]] = []
    for k in keys:
        rng.shuffle(by_gt[k])
        chosen.extend(by_gt[k][:target_per_key])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num = len(chosen)
    print(f"[L4-2] Total {num} Bar candidates; writing GT And Preview…", flush=True)
    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            base = item["rec"].copy()
            # naip_path After image_size；Re-record ROI-A and chm_boxes Crop block size (if consistent) roi_size）
            h_img, w_img = item["chm_m"].shape
            roi_a = base["roi"]["A"]
            roi_w = int(roi_a[2] - roi_a[0])
            roi_h = int(roi_a[3] - roi_a[1])
            chm_any = next(iter(base["chm_boxes"].values()))
            chm_w = int(chm_any[2] - chm_any[0])
            chm_h = int(chm_any[3] - chm_any[1])

            out_rec: Dict[str, Any] = {
                "id": f"l4_2_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
            }
            if (roi_w == chm_w) and (roi_h == chm_h):
                out_rec["roi_size"] = [roi_h, roi_w]
            else:
                out_rec["roi_size"] = [roi_h, roi_w]
                out_rec["chm_box_size"] = [chm_h, chm_w]

            out_rec.update(
                {
                    # jsonl Output roi No more extra layer {"A": ...}，Directly to Single Box [c0,r0,c1,r1]
                    "roi": base["roi"]["A"],
                    "chm_boxes": base["chm_boxes"],
                    "score_total_A": base["scores"]["A"]["total"],
                    "score_stats_A": base["scores"]["A"]["stats"],
                    "score_struct_A": base["scores"]["A"]["struct"],
                    "score_sal_A": base["scores"]["A"]["sal"],
                    "score_total_B": base["scores"]["B"]["total"],
                    "score_stats_B": base["scores"]["B"]["stats"],
                    "score_struct_B": base["scores"]["B"]["struct"],
                    "score_sal_B": base["scores"]["B"]["sal"],
                    "score_total_C": base["scores"]["C"]["total"],
                    "score_stats_C": base["scores"]["C"]["stats"],
                    "score_struct_C": base["scores"]["C"]["struct"],
                    "score_sal_C": base["scores"]["C"]["sal"],
                    "score_total_D": base["scores"]["D"]["total"],
                    "score_stats_D": base["scores"]["D"]["stats"],
                    "score_struct_D": base["scores"]["D"]["struct"],
                    "score_sal_D": base["scores"]["D"]["sal"],
                    "best_score": base["best_score"],
                    "second_best_score": base["second_best_score"],
                    "score_margin": base["score_margin"],
                    "options": base["options"],
                    "gt": base["gt"],
                }
            )
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            sample_name = f"l4_2_{idx}.png"
            base_ticks = render_preview_l4_2(
                item["rgb_chm"],
                item["chm_m"],
                base["roi"]["A"],
                base["chm_boxes"],
                preview_dir / sample_name,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / sample_name,
                multi_chm_path=multi_chm_dir / sample_name,
            )
            if legend_dirs is not None:
                render_preview_l4_2(
                    item["rgb_chm"], item["chm_m"], base["roi"]["A"], base["chm_boxes"],
                    legend_dirs["legend2"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="blank", fixed_ticks=base_ticks,
                )
                render_preview_l4_2(
                    item["rgb_chm"], item["chm_m"], base["roi"]["A"], base["chm_boxes"],
                    legend_dirs["legend3_1"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_shift_plus2", fixed_ticks=base_ticks,
                )
                render_preview_l4_2(
                    item["rgb_chm"], item["chm_m"], base["roi"]["A"], base["chm_boxes"],
                    legend_dirs["legend3_2"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x1_5", fixed_ticks=base_ticks,
                )
                render_preview_l4_2(
                    item["rgb_chm"], item["chm_m"], base["roi"]["A"], base["chm_boxes"],
                    legend_dirs["legend3_3"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x2", fixed_ticks=base_ticks,
                )
            if ablation:
                for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
                    render_preview_l4_2(
                        item["rgb_chm"], item["chm_m"], base["roi"]["A"], base["chm_boxes"],
                        out_dir / folder_name / sample_name,
                        no_title=no_title, cmap=cmap_name, chm_preview_roi=chm_preview_roi,
                    )
    print(f"[L4-2] completed：{num} Article -> {gt_path}, previews -> {preview_dir}", flush=True)


# ---------------------------------------------------------------------------
# L4-3 Counter-factal consistency（CHM swap）：Only previews/，Data Sources 381，Parameters from l5_config L5_2
# ---------------------------------------------------------------------------


def _center_crop_256(arr: np.ndarray) -> np.ndarray:
    """If H,W >= 256 & Crop Centre 256×256，Otherwise, return to empty array (caller should skip)）。"""
    h, w = arr.shape[:2]
    if h < CHM_SIZE_L4_3 or w < CHM_SIZE_L4_3:
        return np.array([])
    r0 = (h - CHM_SIZE_L4_3) // 2
    c0 = (w - CHM_SIZE_L4_3) // 2
    if arr.ndim == 3:
        return arr[r0 : r0 + CHM_SIZE_L4_3, c0 : c0 + CHM_SIZE_L4_3, :].copy()
    return arr[r0 : r0 + CHM_SIZE_L4_3, c0 : c0 + CHM_SIZE_L4_3].copy()


def render_preview_l4_3(
    rgb: np.ndarray,
    chm_left: np.ndarray,
    chm_right: np.ndarray,
    vmin: float,
    vmax: float,
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """L4-3 Preview：RGB | CHM_A | CHM_B | colour bars;with original L5-2 Unanimously.，RGB/CHM Keep the sizes after the match, and the puzzle is not down to the same level. L4-1/L4-2 %1 is fixed.。"""
    if colorbar_mode not in COLORBAR_MODE_CHOICES:
        raise ValueError(f"Unknown colorbar_mode: {colorbar_mode}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(
        1, 4,
        figsize=(13, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm_left, ax_chm_right, ax_cbar = axs
    ax_rgb.imshow(np.clip(rgb, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=TITLE_FONTSIZE)
    ax_rgb.axis("off")
    im_left = ax_chm_left.imshow(chm_left, vmin=vmin, vmax=vmax, cmap=cmap)
    ax_chm_left.axis("off")
    im_right = ax_chm_right.imshow(chm_right, vmin=vmin, vmax=vmax, cmap=cmap)
    ax_chm_right.axis("off")
    # In two. CHM Mark separately below the image left / right，bytes with RGB/CHM Subheadings are identical
    ax_chm_left.text(
        0.5,
        -0.03,
        "left",
        ha="center",
        va="top",
        fontsize=TITLE_FONTSIZE,
        transform=ax_chm_left.transAxes,
    )
    ax_chm_right.text(
        0.5,
        -0.03,
        "right",
        ha="center",
        va="top",
        fontsize=TITLE_FONTSIZE,
        transform=ax_chm_right.transAxes,
    )
    ticks_used: Optional[np.ndarray] = None
    if colorbar_mode == "blank":
        ax_cbar.axis("off")
    else:
        cb = fig.colorbar(im_right, cax=ax_cbar)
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
    if not no_title:
        fig.canvas.draw()
        # CHM Subheading: horizontal versus RGB Title Alignment (Same) y），Vertical in two. CHM Top of the panel
        bbox_rgb = ax_rgb.get_position()
        bbox_l = ax_chm_left.get_position()
        bbox_r = ax_chm_right.get_position()
        x = (bbox_l.x0 + bbox_r.x1) * 0.5
        title_bbox = ax_rgb.title.get_window_extent().transformed(fig.transFigure.inverted())
        y = title_bbox.ymin
        fig.text(x, y, "CHM", ha="center", va="bottom", fontsize=TITLE_FONTSIZE)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)

    _ = chm_preview_roi
    if multi_rgb_path is not None and multi_chm_path is not None:
        save_multi_l4_3_rgb_chm(
            rgb,
            chm_left,
            chm_right,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            title_fs=TITLE_FONTSIZE,
        )
    return ticks_used


def build_l4_3(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    l5_cfg_L5_2: Dict[str, Any],
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """
    L4-3：Same RGB + Two. CHM（real/swapped），Ask which one is more consistent.（GT=real）。
    Data source only 381（and L4-1/L4-2 Unanimously.）；Parameters from configs/l5_config.jsonl It’s... L5_2 Read。
    Save Only previews/，Do Not Save previews_1。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    preview_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l4_3.jsonl"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    if ablation:
        for folder_name in ABLATION_CMAP_DIR_TO_NAME:
            (out_dir / folder_name).mkdir(parents=True, exist_ok=True)

    params = l5_cfg_L5_2
    valid_frac_rgb = float(params["valid_frac_rgb"])
    valid_frac_chm = float(params["valid_frac_chm"])
    eps_mean = float(params["epsilon_mean"])
    eps_p95 = float(params["epsilon_p95"])
    scales = [int(x) for x in params["align_scales"]]
    P_win = float(params["P_win"])
    delta_align = float(params["delta_align"])
    A_min = float(params["A_min"])

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    by_gt: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": []}
    rng = random.Random(seed)
    max_trials = 80000 if n is None else max(2000, n * 250)
    print(
        f"[L4-3] pool={len(pairs)}, target_n={n or 'No limit.'}, max_trials={max_trials}, seed={seed}",
        flush=True,
    )
    print(
        f"[L4-3] valid_frac_rgb={valid_frac_rgb:.3f}, valid_frac_chm={valid_frac_chm:.3f}, "
        f"eps_mean={eps_mean:.2f}, eps_p95={eps_p95:.2f}, scales={scales}, "
        f"P_win={P_win:.2f}, delta_align={delta_align:.2f}, A_min={A_min:.2f}",
        flush=True,
    )

    for trial in range(max_trials):
        if trial == 0 or (trial + 1) % 200 == 0:
            print(
                f"[L4-3] tried={trial+1}/{max_trials}, collected(A/B)={len(by_gt['A'])}/{len(by_gt['B'])}",
                flush=True,
            )
        real_idx = rng.randint(0, len(pairs))
        chm_p, naip_p = pairs[real_idx]
        chm_real, chm_ds = read_chm_meters(chm_p)
        rgb, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        chm_ds.close()
        valid = (np.isfinite(chm_real) & (valid_chm == 1)).astype(np.uint8)
        if chm_real.shape[0] < CHM_SIZE_L4_3 or chm_real.shape[1] < CHM_SIZE_L4_3:
            continue
        chm_real = _center_crop_256(chm_real)
        rgb = _center_crop_256(rgb)
        valid = _center_crop_256(valid)
        if chm_real.size == 0 or rgb.size == 0:
            continue
        if rgb.shape[:2] != (CHM_SIZE_L4_3, CHM_SIZE_L4_3):
            continue
        v_rgb = float((valid == 1).mean())
        v_chm = float(np.isfinite(chm_real).mean())
        if v_rgb < valid_frac_rgb or v_chm < valid_frac_chm:
            continue
        vals_real = chm_real[np.isfinite(chm_real)]
        if vals_real.size < 64:
            continue
        mean_real = float(np.mean(vals_real))
        p95_real = float(np.percentile(vals_real, 95))

        best_pack = None
        best_margin = -1e9
        other_indices = [i for i in range(len(pairs)) if i != real_idx]
        rng.shuffle(other_indices)
        for idx in other_indices[:120]:
            chm_p2, naip_p2 = pairs[idx]
            if chm_p2 == chm_p:
                continue
            chm_swap, chm_ds2 = read_chm_meters(chm_p2)
            rgb2, valid_chm2 = read_naip_warp_to_chm(naip_p2, chm_ds2)
            chm_ds2.close()
            if chm_swap.shape[0] < CHM_SIZE_L4_3 or chm_swap.shape[1] < CHM_SIZE_L4_3:
                continue
            chm_swap = _center_crop_256(chm_swap)
            if chm_swap.size == 0:
                continue
            if float(np.isfinite(chm_swap).mean()) < valid_frac_chm:
                continue
            vals_swap = chm_swap[np.isfinite(chm_swap)]
            if vals_swap.size < 64:
                continue
            mean_swap = float(np.mean(vals_swap))
            p95_swap = float(np.percentile(vals_swap, 95))
            if abs(mean_real - mean_swap) > eps_mean or abs(p95_real - p95_swap) > eps_p95:
                continue
            A_real, corr_real = align_score_gradient_spearman(rgb, chm_real, valid, scales)
            A_swap, corr_swap = align_score_gradient_spearman(rgb, chm_swap, valid, scales)
            win_rate = float(np.mean([1.0 if (cr > cs) else 0.0 for cr, cs in zip(corr_real, corr_swap)]))
            margin = A_real - A_swap
            if A_real < A_min:
                continue
            if win_rate < P_win or margin < delta_align:
                continue
            if margin > best_margin:
                best_margin = margin
                best_pack = {
                    "chm_p": chm_p,
                    "naip_p": naip_p,
                    "chm_p2": chm_p2,
                    "naip_p2": naip_p2,
                    "rgb": rgb,
                    "chm_real": chm_real.copy(),
                    "chm_swap": chm_swap.copy(),
                    "valid": valid,
                    "mean_real": mean_real,
                    "p95_real": p95_real,
                    "mean_swap": mean_swap,
                    "p95_swap": p95_swap,
                    "align": {
                        "scales": scales,
                        "corr_real": [round(float(x), 6) for x in corr_real],
                        "corr_swapped": [round(float(x), 6) for x in corr_swap],
                        "win_rate": round(win_rate, 6),
                        "A_real": round(float(A_real), 6),
                        "A_swapped": round(float(A_swap), 6),
                        "margin": round(float(margin), 6),
                    },
                }
        if best_pack is None:
            continue

        if rng.random() < 0.5:
            order = {"A": "real", "B": "swapped"}
            gt = "A"
            chm_left = best_pack["chm_real"]
            chm_right = best_pack["chm_swap"]
            mean_left, p95_left = best_pack["mean_real"], best_pack["p95_real"]
            mean_right, p95_right = best_pack["mean_swap"], best_pack["p95_swap"]
        else:
            order = {"A": "swapped", "B": "real"}
            gt = "B"
            chm_left = best_pack["chm_swap"]
            chm_right = best_pack["chm_real"]
            mean_left, p95_left = best_pack["mean_swap"], best_pack["p95_swap"]
            mean_right, p95_right = best_pack["mean_real"], best_pack["p95_real"]

        vals = np.concatenate(
            [chm_left[np.isfinite(chm_left)].reshape(-1), chm_right[np.isfinite(chm_right)].reshape(-1)], axis=0
        )
        if vals.size == 0:
            continue
        vmin = float(np.percentile(vals, 1))
        vmax = float(np.percentile(vals, 99))
        if vmax <= vmin:
            vmax = vmin + 1.0

        evidence = {
            "order": order,
            "swap_source": {
                "real_chm_path": _rel(best_pack["chm_p"]),
                "swapped_chm_path": _rel(best_pack["chm_p2"]),
            },
            "align": best_pack["align"],
            "per_option": {
                "A": {"type": order["A"], "mean_h_m": round(float(mean_left), 6), "p95_h_m": round(float(p95_left), 6)},
                "B": {"type": order["B"], "mean_h_m": round(float(mean_right), 6), "p95_h_m": round(float(p95_right), 6)},
            },
            "gt": gt,
        }
        left_path = _rel(best_pack["chm_p"]) if order["A"] == "real" else _rel(best_pack["chm_p2"])
        right_path = _rel(best_pack["chm_p"]) if order["B"] == "real" else _rel(best_pack["chm_p2"])
        rec = {
            # Note: Here. chm_path is a contains left/right object (not a single path string)）
            "chm_path": {"left": left_path, "right": right_path},
            "naip_path": _rel(best_pack["naip_p"]),
            "evidence_gt": evidence,
            "options": [{"key": "A", "text": "left CHM"}, {"key": "B", "text": "right CHM"}],
            "gt": gt,
        }
        by_gt[gt].append({
            "rec": rec,
            "rgb": best_pack["rgb"],
            "chm_left": chm_left,
            "chm_right": chm_right,
            "vmin": vmin,
            "vmax": vmax,
        })

        if n is not None and n > 0:
            target_per = max(1, n // 2)
            if min(len(by_gt[k]) for k in ("A", "B")) >= target_per:
                print(f"[L4-3] Sufficient samples were collected (each) ≥{target_per}），End sampling early", flush=True)
                break

    target_per = max(1, (n or 999999) // 2)
    chosen: List[Dict[str, Any]] = []
    for k in ("A", "B"):
        rng.shuffle(by_gt[k])
        chosen.extend(by_gt[k][:target_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    with open(gt_path, "w", encoding="utf-8") as f:
        for idx, item in enumerate(chosen):
            if idx == 0 or (idx + 1) % 10 == 0 or idx == len(chosen) - 1:
                print(f"[L4-3] writing {idx+1}/{len(chosen)} -> {gt_path.name}", flush=True)
            base = dict(item["rec"])
            ev = dict(base["evidence_gt"])
            ev.pop("gt", None)
            h_img, w_img = item["chm_left"].shape
            rec = {
                "id": f"l4_3_{idx}",
                # chm_path As Object：{"left": ..., "right": ...}
                "chm_path": base["chm_path"],
                "naip_path": base["naip_path"],
                "image_size": [int(h_img), int(w_img)],
                "evidence_gt": ev,
                "options": base["options"],
                "gt": base["gt"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sample_name = f"{rec['id']}.png"
            base_ticks = render_preview_l4_3(
                item["rgb"],
                item["chm_left"],
                item["chm_right"],
                item["vmin"],
                item["vmax"],
                preview_dir / sample_name,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / sample_name,
                multi_chm_path=multi_chm_dir / sample_name,
            )
            if legend_dirs is not None:
                render_preview_l4_3(
                    item["rgb"], item["chm_left"], item["chm_right"], item["vmin"], item["vmax"],
                    legend_dirs["legend2"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="blank", fixed_ticks=base_ticks,
                )
                render_preview_l4_3(
                    item["rgb"], item["chm_left"], item["chm_right"], item["vmin"], item["vmax"],
                    legend_dirs["legend3_1"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_shift_plus2", fixed_ticks=base_ticks,
                )
                render_preview_l4_3(
                    item["rgb"], item["chm_left"], item["chm_right"], item["vmin"], item["vmax"],
                    legend_dirs["legend3_2"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x1_5", fixed_ticks=base_ticks,
                )
                render_preview_l4_3(
                    item["rgb"], item["chm_left"], item["chm_right"], item["vmin"], item["vmax"],
                    legend_dirs["legend3_3"] / sample_name,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x2", fixed_ticks=base_ticks,
                )
            if ablation:
                for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
                    render_preview_l4_3(
                        item["rgb"], item["chm_left"], item["chm_right"], item["vmin"], item["vmax"],
                        out_dir / folder_name / sample_name,
                        no_title=no_title, cmap=cmap_name, chm_preview_roi=chm_preview_roi,
                    )
    print(f"[L4-3] completed：{len(chosen)} Article -> {gt_path}, previews -> {preview_dir}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _abs_path(p: str) -> Path:
    return Path(p).resolve()


def main():
    parser = argparse.ArgumentParser(
        description="L4 Trans-modular Authentication Task GT and preview generation（RGB ↔ CHM）"
    )
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--data", type=_abs_path, default=None, help="Data Root Directory (of the directory where the default script is) ../data）"
    )
    parser.add_argument(
        "--out_root",
        type=_abs_path,
        default=None,
        help="Output Root Directory (Default) data/gt_l4_output）",
    )
    parser.add_argument(
        "--l5_config",
        type=_abs_path,
        default=script_dir.parent / "configs/l5_config.jsonl",
        help="L4-3 Parameters Source（configs/l5_config.jsonl，Read L5_2）；Default: configs/l5_config.jsonl",
    )
    parser.add_argument("--n", type=int, default=None, help="Maximum sample per mission")
    parser.add_argument("--no_title", action="store_true", help="Preview map does not show title")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cmap", type=str, default=DEFAULT_CMAP, choices=CMAP_CHOICES, help="CHM/Colour Scheme")
    parser.add_argument("--ablation", action="store_true", help="Enable Seduction Mode (with L1 Alignment）")
    parser.add_argument(
        "--chm_preview_roi",
        action="store_true",
        help="Consistency with other levels；L4 Previewing CHM Panel None ROI box, this parameter is not working",
    )

    sub = parser.add_subparsers(dest="task", required=True)
    for t in ["L4-1", "L4-2", "L4-3"]:
        sp = sub.add_parser(t.replace("-", "_").lower(), help=f"Generate Task {t}")
        sp.set_defaults(task=t)
    all_sp = sub.add_parser("all", help="One-time generation L4-1、L4-2 and L4-3")
    all_sp.set_defaults(task="all")

    args = parser.parse_args()
    data_root = args.data or (script_dir.parent / "data")
    out_root = args.out_root or (script_dir.parent / "data" / "gt_l4_output")

    if not data_root.exists():
        raise SystemExit(f"Data Directory does not exist: {data_root}")

    print("I’m finding it. CHM/NAIP Match…", flush=True)
    pairs = discover_pairs(data_root)
    if not pairs:
        raise SystemExit("No one found CHM/NAIP Match, please check. data Directory and File Naming")
    print(f"Loaded {len(pairs)} pairs;out root directory: {out_root}", flush=True)

    n = getattr(args, "n", None) or args.n
    no_title = getattr(args, "no_title", False) or args.no_title
    seed = getattr(args, "seed", 42) or args.seed
    cmap = getattr(args, "cmap", DEFAULT_CMAP) or DEFAULT_CMAP
    ablation = bool(getattr(args, "ablation", False))
    chm_preview_roi = bool(getattr(args, "chm_preview_roi", False))

    l5_cfg_L5_2: Optional[Dict[str, Any]] = None
    if args.task in ("L4-3", "all"):
        cfg_path = getattr(args, "l5_config", None) or (script_dir.parent / "configs/l5_config.jsonl")
        if not Path(cfg_path).exists():
            raise SystemExit(f"L4-3 Yes. l5_config（L5_2），File does not exist: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            l5_cfg = json.load(f)
        l5_cfg_L5_2 = l5_cfg.get("L5_2")
        if not l5_cfg_L5_2:
            raise SystemExit("l5_config Missing L5_2 Configure")

    if args.task == "L4-1":
        print("========== Task L4-1 RGB More ROI Match ==========", flush=True)
        build_l4_1(pairs, data_root, out_root / "L4-1", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L4-2":
        print("========== Task L4-2 CHM More ROI Match ==========", flush=True)
        build_l4_2(pairs, data_root, out_root / "L4-2", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L4-3":
        print("========== Task L4-3 Counter-factal consistency（CHM swap）==========", flush=True)
        build_l4_3(pairs, data_root, out_root / "L4-3", l5_cfg_L5_2, n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "all":
        print("========== L4-1 ==========", flush=True)
        build_l4_1(pairs, data_root, out_root / "L4-1", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        print("========== L4-2 ==========", flush=True)
        build_l4_2(pairs, data_root, out_root / "L4-2", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        print("========== L4-3 ==========", flush=True)
        build_l4_3(pairs, data_root, out_root / "L4-3", l5_cfg_L5_2, n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    else:
        raise SystemExit(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()

