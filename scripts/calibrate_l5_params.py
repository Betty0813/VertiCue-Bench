#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Estimate height and spectral parameters from paired source imagery.

This utility retains legacy configuration keys. Consult docs/construction.md
for the task mapping and the frozen parameter values used for evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import random

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


CHM_NODATA = 65535


@dataclass
class ChipStats:


    mean_h: float
    p95_h: float
    std_h: float
    valid_frac: float


def read_chm_meters(chm_path: Path) -> np.ndarray:
    """Load CHM heights in meters using the raster validity information."""
    with rasterio.open(chm_path) as ds:
        arr = ds.read(1).astype(np.float32)
    chm_m = np.where(arr == CHM_NODATA, np.nan, arr / 100.0)
    return chm_m


def compute_chip_stats(chm_path: Path) -> Optional[ChipStats]:

    chm_m = read_chm_meters(chm_path)
    valid = np.isfinite(chm_m)
    n_total = chm_m.size
    n_valid = int(valid.sum())
    if n_valid == 0 or n_total == 0:
        return None
    vals = chm_m[valid]
    mean_h = float(np.nanmean(vals))
    p95_h = float(np.nanpercentile(vals, 95))
    std_h = float(np.nanstd(vals))
    valid_frac = n_valid / float(n_total)
    return ChipStats(mean_h=mean_h, p95_h=p95_h, std_h=std_h, valid_frac=valid_frac)


def land_cover_code_to_name(code: int) -> Optional[str]:

    mapping = {
        11: "water",
        21: "developed",
        31: "barren",
        41: "forest",
        52: "shrubland",
        71: "grassland",
        81: "pasture",
        82: "cultivated_crop",
        90: "wetland",
    }
    return mapping.get(code)


def resolve_chm_path(data_root: Path, chm_rel: str) -> Optional[Path]:

    path = data_root / chm_rel
    if path.exists():
        return path
    parts = chm_rel.replace("\\", "/").split("/")
    if len(parts) < 4 or parts[0] != "chm":
        return None
    try:
        zone, y3 = parts[1], parts[2]
        if not (zone.isdigit() and y3.isdigit()):
            return None
        rest = "/".join(parts[3:])
        # Try the extracted archive layout when the catalogue uses separate zone and group directories.
        alt_rel = f"chm/{zone}-{y3}/{y3}/{rest}"
        alt_path = data_root / alt_rel
        if alt_path.exists():
            return alt_path

        chm_base = data_root / "chm"
        if chm_base.is_dir():
            prefix = f"{zone}-"
            for d in chm_base.iterdir():
                if d.is_dir() and d.name.startswith(prefix) and len(d.name) > len(prefix):
                    candidate = d / y3 / rest
                    if candidate.exists():
                        return candidate
    except (IndexError, ValueError):
        pass
    return None


def resolve_naip_path(data_root: Path, naip_rel: str) -> Optional[Path]:

    path = data_root / naip_rel
    if path.exists():
        return path
    parts = naip_rel.replace("\\", "/").split("/")
    if len(parts) < 4 or parts[0] != "naip":
        return None
    try:
        zone, y3 = parts[1], parts[2]
        if not (zone.isdigit() and y3.isdigit()):
            return None
        rest = "/".join(parts[3:])
        alt_rel = f"naip/{zone}-{y3}/{y3}/{rest}"
        alt_path = data_root / alt_rel
        if alt_path.exists():
            return alt_path
        naip_base = data_root / "naip"
        if naip_base.is_dir():
            prefix = f"{zone}-"
            for d in naip_base.iterdir():
                if d.is_dir() and d.name.startswith(prefix) and len(d.name) > len(prefix):
                    candidate = d / y3 / rest
                    if candidate.exists():
                        return candidate
    except (IndexError, ValueError):
        pass
    return None


def compute_veg_mean_height(
    chm_path: Path,
    chm_m: np.ndarray,
    naip_path: Path,
    ndvi_thresh: float,
    min_veg_frac: float = 0.05,
    N_min: int = 100,
    eps: float = 1e-6,
) -> Optional[float]:

    H, W = chm_m.shape

    base_valid = np.isfinite(chm_m)

    with rasterio.open(chm_path) as chm_ds, rasterio.open(naip_path) as nds:

        red = nds.read(1).astype(np.float32)
        nir = nds.read(4).astype(np.float32) if nds.count >= 4 else None
        mask = (
            nds.read(5).astype(np.uint8)
            if nds.count >= 5
            else np.ones((nds.height, nds.width), dtype=np.uint8)
        )

        red_chm = np.zeros((H, W), dtype=np.float32)
        mask_chm = np.zeros((H, W), dtype=np.uint8)

        reproject(
            source=red,
            destination=red_chm,
            src_transform=nds.transform,
            src_crs=nds.crs,
            dst_transform=chm_ds.transform,
            dst_crs=chm_ds.crs,
            resampling=Resampling.bilinear,
        )
        reproject(
            source=mask,
            destination=mask_chm,
            src_transform=nds.transform,
            src_crs=nds.crs,
            dst_transform=chm_ds.transform,
            dst_crs=chm_ds.crs,
            resampling=Resampling.nearest,
        )

        nir_chm: Optional[np.ndarray] = None
        if nir is not None:
            nir_chm = np.zeros((H, W), dtype=np.float32)
            reproject(
                source=nir,
                destination=nir_chm,
                src_transform=nds.transform,
                src_crs=nds.crs,
                dst_transform=chm_ds.transform,
                dst_crs=chm_ds.crs,
                resampling=Resampling.bilinear,
            )

    if nir_chm is None:
        return None

    valid = base_valid & (mask_chm == 1)
    if not np.any(valid):
        return None

    red_chm = red_chm.astype(np.float32)
    nir_chm = nir_chm.astype(np.float32)
    denom = nir_chm + red_chm
    ndvi = (nir_chm - red_chm) / (denom + eps)

    veg_mask = valid & np.isfinite(ndvi) & (ndvi > ndvi_thresh)
    n_veg = int(veg_mask.sum())
    n_valid = int(valid.sum())
    if n_veg == 0 or n_valid == 0:
        return None
    veg_frac = n_veg / float(n_valid)
    if veg_frac < min_veg_frac or n_veg < N_min:
        return None

    veg_vals = chm_m[veg_mask]
    if veg_vals.size == 0:
        return None
    return float(np.nanmean(veg_vals))


def _local_std_5x5(gray: np.ndarray) -> np.ndarray:
    """Compute local height variability in a 5 by 5 neighborhood."""
    from numpy.lib.stride_tricks import sliding_window_view
    H, W = gray.shape
    padded = np.pad(gray.astype(np.float32), 2, mode="constant", constant_values=np.nan)
    view = sliding_window_view(padded, (5, 5))
    # view shape (H, W, 5, 5)
    with np.errstate(invalid="ignore"):
        out = np.nanstd(view, axis=(-2, -1))
    return out.astype(np.float32)


def compute_water_mean_height(
    chm_path: Path,
    chm_m: np.ndarray,
    naip_path: Path,
    t_ndwi: float = 0.2,
    t_ndvi_water: float = 0.0,
    t_nir_water: float = 0.25,
    t_tex: Optional[float] = None,
    N_min: int = 100,
    p_min_water: float = 0.05,
    eps: float = 1e-6,
) -> Optional[float]:

    H, W = chm_m.shape
    base_valid = np.isfinite(chm_m)

    with rasterio.open(chm_path) as chm_ds, rasterio.open(naip_path) as nds:
        if nds.count < 4:
            return None
        r = nds.read(1).astype(np.float32)
        g = nds.read(2).astype(np.float32)
        b = nds.read(3).astype(np.float32) if nds.count >= 3 else r
        nir = nds.read(4).astype(np.float32)
        mask = nds.read(5).astype(np.uint8) if nds.count >= 5 else np.ones(g.shape, dtype=np.uint8)
        g_chm = np.zeros((H, W), dtype=np.float32)
        nir_chm = np.zeros((H, W), dtype=np.float32)
        r_chm = np.zeros((H, W), dtype=np.float32)
        b_chm = np.zeros((H, W), dtype=np.float32)
        mask_chm = np.zeros((H, W), dtype=np.uint8)
        for src, dst in [(g, g_chm), (nir, nir_chm), (r, r_chm), (b, b_chm), (mask, mask_chm)]:
            resampling = Resampling.nearest if dst.dtype == np.uint8 else Resampling.bilinear
            reproject(
                source=src,
                destination=dst,
                src_transform=nds.transform,
                src_crs=nds.crs,
                dst_transform=chm_ds.transform,
                dst_crs=chm_ds.crs,
                resampling=resampling,
            )
    M_valid = base_valid & (mask_chm == 1)
    n_valid = int(M_valid.sum())
    if n_valid == 0:
        return None

    g_chm = g_chm / 255.0
    nir_chm = nir_chm / 255.0
    r_chm = r_chm / 255.0
    ndwi = (g_chm - nir_chm) / (g_chm + nir_chm + eps)
    ndvi = (nir_chm - r_chm) / (nir_chm + r_chm + eps)

    M_w0 = M_valid & (ndwi > t_ndwi) & (ndvi < t_ndvi_water) & (nir_chm < t_nir_water)
    if t_tex is not None:
        b_chm_n = b_chm / 255.0
        gray = 0.299 * r_chm + 0.587 * g_chm + 0.114 * b_chm_n
        try:
            local_std = _local_std_5x5(gray)
            M_tex = np.isfinite(local_std) & (local_std < t_tex)
            M_w0 = M_w0 & M_tex
        except Exception:
            pass
    M = M_w0
    n_m = int(M.sum())
    if n_m < N_min:
        return None
    if n_m / float(n_valid) < p_min_water:
        return None
    vals = chm_m[M]
    return float(np.nanmean(vals))


def collect_stats_by_land_cover(
    files_csv: Path,
    data_root: Path,
    max_rows: Optional[int],
    ndvi_thresh_veg: float,
    min_veg_frac: float,
    N_min: int,
    p_min_water: float,
    t_ndwi_water: float,
    t_ndvi_water: float,
    t_nir_water: float,
    t_tex_water: Optional[float],
) -> Tuple[
    Dict[str, List[ChipStats]],
    List[ChipStats],
    Dict[str, List[float]],
    List[Dict[str, Any]],
]:

    per_lc_stats: Dict[str, List[ChipStats]] = defaultdict(list)
    all_stats: List[ChipStats] = []
    veg_means_by_lc: Dict[str, List[float]] = defaultdict(list)
    chip_rows: List[Dict[str, Any]] = []

    with files_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if max_rows is not None and idx >= max_rows:
                break
            chm_rel = row.get("chm")
            lc_str = row.get("land_cover")
            if not chm_rel or lc_str is None:
                continue
            try:
                lc_code = int(lc_str)
            except ValueError:
                continue
            lc_name = land_cover_code_to_name(lc_code)
            if lc_name is None:
                continue
            chm_path = resolve_chm_path(data_root, chm_rel)
            if chm_path is None:
                continue
            stats = compute_chip_stats(chm_path)
            if stats is None:
                continue
            naip_rel = row.get("naip")
            if not naip_rel:
                continue
            naip_path = resolve_naip_path(data_root, naip_rel)
            if naip_path is None:
                continue

            per_lc_stats[lc_name].append(stats)
            all_stats.append(stats)
            chip_rows.append({
                "chm_path": chm_path,
                "naip_path": naip_path,
                "lc_name": lc_name,
                "lc_code": lc_code,
            })

            chm_m = read_chm_meters(chm_path)
            if lc_name == "water":
                water_mean = compute_water_mean_height(
                    chm_path=chm_path,
                    chm_m=chm_m,
                    naip_path=naip_path,
                    t_ndwi=t_ndwi_water,
                    t_ndvi_water=t_ndvi_water,
                    t_nir_water=t_nir_water,
                    t_tex=t_tex_water,
                    N_min=N_min,
                    p_min_water=p_min_water,
                )
                if water_mean is not None:
                    veg_means_by_lc["water"].append(water_mean)
            elif lc_name in ("forest", "shrubland"):
                veg_mean = compute_veg_mean_height(
                    chm_path=chm_path,
                    chm_m=chm_m,
                    naip_path=naip_path,
                    ndvi_thresh=ndvi_thresh_veg,
                    min_veg_frac=min_veg_frac,
                    N_min=N_min,
                )
                if veg_mean is not None:
                    veg_means_by_lc[lc_name].append(veg_mean)

    return per_lc_stats, all_stats, veg_means_by_lc, chip_rows


def _mean_h_variant_full(chm_m: np.ndarray) -> Optional[float]:

    valid = np.isfinite(chm_m)
    if not np.any(valid):
        return None
    return float(np.nanmean(chm_m[valid]))


def _mean_h_variant_no_border(chm_m: np.ndarray, border: int = 1) -> Optional[float]:

    valid = np.isfinite(chm_m)
    if border > 0 and chm_m.ndim == 2:
        H, W = chm_m.shape
        valid = valid.copy()
        valid[:border, :] = False
        valid[-border:, :] = False
        valid[:, :border] = False
        valid[:, -border:] = False
    if not np.any(valid):
        return None
    return float(np.nanmean(chm_m[valid]))


def compute_delta_recommendation(
    chip_rows: List[Dict[str, Any]],
    max_samples: int = 200,
    seed: int = 42,
) -> Tuple[float, List[float], Dict[str, Any]]:
    """Estimate inner and outer margins from variation in masked mean heights."""
    rng = random.Random(seed)
    indices = list(range(len(chip_rows)))
    if len(indices) > max_samples:
        indices = rng.sample(indices, max_samples)
    deltas: List[float] = []
    for i in indices:
        row = chip_rows[i]
        chm_m = read_chm_meters(row["chm_path"])
        m1 = _mean_h_variant_full(chm_m)
        m2 = _mean_h_variant_no_border(chm_m)
        if m1 is not None and m2 is not None:
            deltas.append(abs(m1 - m2))
    if not deltas:
        return 0.5, [], {"note": "No valid margin sample, use default 0.5"}
    recommended = float(np.nanpercentile(deltas, 95))
    return recommended, deltas, {
        "n_samples": len(deltas),
        "delta_p50": float(np.nanpercentile(deltas, 50)),
        "delta_p95": recommended,
        "delta_p99": float(np.nanpercentile(deltas, 99)),
    }


RGB_HIST_BINS = (8, 8, 8)


def _rgb_histogram_normalized(rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:

    if mask is None:
        mask = np.ones((rgb.shape[0], rgb.shape[1]), dtype=bool)
    valid = mask & np.all(np.isfinite(rgb), axis=-1)
    if not np.any(valid):
        return np.zeros(np.prod(RGB_HIST_BINS), dtype=np.float32)
    pixels = rgb[valid]
    hist, _ = np.histogramdd(
        pixels,
        bins=RGB_HIST_BINS,
        range=[[0, 1], [0, 1], [0, 1]],
    )
    hist = hist.astype(np.float32).ravel()
    s = hist.sum()
    if s <= 0:
        return hist
    return (hist / s).astype(np.float32)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:

    adotb = float(np.dot(a, b))
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na <= 0 or nb <= 0:
        return 0.0
    return float(np.clip(adotb / (na * nb), 0.0, 1.0))


def _load_rgb_patch(naip_path: Path, chm_path: Path, patch_size: int = 64) -> Optional[np.ndarray]:

    chm_m = read_chm_meters(chm_path)
    H, W = chm_m.shape
    with rasterio.open(chm_path) as chm_ds, rasterio.open(naip_path) as nds:
        r = nds.read(1).astype(np.float32)
        g = nds.read(2).astype(np.float32) if nds.count >= 2 else r
        b = nds.read(3).astype(np.float32) if nds.count >= 3 else r
        r_chm = np.zeros((H, W), dtype=np.float32)
        g_chm = np.zeros((H, W), dtype=np.float32)
        b_chm = np.zeros((H, W), dtype=np.float32)
        for src, dst in [(r, r_chm), (g, g_chm), (b, b_chm)]:
            reproject(
                source=src,
                destination=dst,
                src_transform=nds.transform,
                src_crs=nds.crs,
                dst_transform=chm_ds.transform,
                dst_crs=chm_ds.crs,
                resampling=Resampling.bilinear,
            )
    rgb = np.stack([r_chm, g_chm, b_chm], axis=-1) / 255.0
    valid = np.isfinite(chm_m) & np.all(np.isfinite(rgb), axis=-1)
    if valid.sum() < patch_size * patch_size:
        return None
    cy, cx = H // 2, W // 2
    half = patch_size // 2
    y0, y1 = max(0, cy - half), min(H, cy + half)
    x0, x1 = max(0, cx - half), min(W, cx + half)
    patch = rgb[y0:y1, x0:x1]
    return patch


def compute_s_rgb_from_histograms(
    chip_rows: List[Dict[str, Any]],
    max_random_pairs: int = 500,
    max_same_class_pairs: int = 500,
    q_same_high: float = 0.90,
    q_random_tail: float = 0.99,
    seed: int = 42,
) -> Tuple[float, float, Dict[str, Any]]:
    """Estimate RGB similarity cutoffs using cosine similarity of color histograms."""
    rng = random.Random(seed)
    hist_cache: List[Optional[np.ndarray]] = []
    lc_per_idx: List[str] = []
    for row in chip_rows:
        h = _load_rgb_patch(row["naip_path"], row["chm_path"])
        if h is not None:
            hist = _rgb_histogram_normalized(h)
            hist_cache.append(hist)
            lc_per_idx.append(row["lc_name"])
        else:
            hist_cache.append(None)
            lc_per_idx.append("")
    valid_idx = [i for i in range(len(hist_cache)) if hist_cache[i] is not None]
    if len(valid_idx) < 2:
        return 0.90, 0.92, {"note": "Validity patch Not enough, use default S_rgb=0.90, S_rgb_pair=0.92"}

    sim_random: List[float] = []
    for _ in range(max_random_pairs):
        i, j = rng.sample(valid_idx, 2)
        sim_random.append(_cosine_sim(hist_cache[i], hist_cache[j]))
    per_lc_indices: Dict[str, List[int]] = defaultdict(list)
    for i in valid_idx:
        per_lc_indices[lc_per_idx[i]].append(i)
    sim_same: List[float] = []
    for lc, idxs in per_lc_indices.items():
        if len(idxs) < 2:
            continue
        for _ in range(min(max_same_class_pairs // max(1, len(per_lc_indices)), len(idxs) * (len(idxs) - 1) // 2)):
            i, j = rng.sample(idxs, 2)
            if i != j:
                sim_same.append(_cosine_sim(hist_cache[i], hist_cache[j]))
    if not sim_same:
        return 0.90, 0.92, {"note": "Same pair is deficient, use default", "sim_random_p99": np.percentile(sim_random, 99) if sim_random else None}

    p_random_tail = float(np.percentile(sim_random, q_random_tail * 100))
    p_same_high = float(np.percentile(sim_same, q_same_high * 100))
    S_rgb = max(p_same_high, p_random_tail + 0.01)
    S_rgb_pair = min(1.0, float(np.percentile(sim_same, 95)) + 0.01)
    if S_rgb_pair <= S_rgb:
        S_rgb_pair = min(1.0, S_rgb + 0.02)
    return S_rgb, S_rgb_pair, {
        "histogram_impl": {"bins": RGB_HIST_BINS, "normalize": "L1", "similarity": "cosine"},
        "n_random_pairs": len(sim_random),
        "n_same_class_pairs": len(sim_same),
        "sim_random_p99": p_random_tail,
        "sim_same_p90": p_same_high,
        "sim_same_p95": float(np.percentile(sim_same, 95)),
        "S_rgb": S_rgb,
        "S_rgb_pair": S_rgb_pair,
    }


def _chip_water_frac(naip_path: Path, t_ndwi: float, t_nir: float, eps: float = 1e-6) -> Optional[float]:

    with rasterio.open(naip_path) as ds:
        g = ds.read(2).astype(np.float32) / 255.0
        nir = ds.read(4).astype(np.float32) / 255.0 if ds.count >= 4 else None
        mask = ds.read(5).astype(np.uint8) if ds.count >= 5 else np.ones(g.shape, dtype=np.uint8)
    if nir is None:
        return None
    valid = (mask == 1) & np.isfinite(g) & np.isfinite(nir)
    if not np.any(valid):
        return None
    ndwi = (g - nir) / (g + nir + eps)
    water = valid & (ndwi > t_ndwi) & (nir < t_nir)
    return float(water.sum()) / float(valid.sum())


def _roi_water_frac_in(
    naip_path: Path,
    chm_path: Path,
    cy: int,
    cx: int,
    r_in: int,
    T_ndwi: List[float],
    t_nir: float,
    eps: float = 1e-6,
) -> Optional[float]:

    chm_m = read_chm_meters(chm_path)
    H, W = chm_m.shape
    y, x = np.ogrid[:H, :W]
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    roi = dist <= r_in
    with rasterio.open(chm_path) as chm_ds, rasterio.open(naip_path) as nds:
        if nds.count < 4:
            return None
        g = nds.read(2).astype(np.float32) / 255.0
        nir = nds.read(4).astype(np.float32) / 255.0
        mask = nds.read(5).astype(np.uint8) if nds.count >= 5 else np.ones(g.shape, dtype=np.uint8)
        g_chm = np.zeros((H, W), dtype=np.float32)
        nir_chm = np.zeros((H, W), dtype=np.float32)
        mask_chm = np.zeros((H, W), dtype=np.uint8)
        for src, dst in [(g, g_chm), (nir, nir_chm), (mask, mask_chm)]:
            resampling = Resampling.nearest if dst.dtype == np.uint8 else Resampling.bilinear
            reproject(source=src, destination=dst, src_transform=nds.transform, src_crs=nds.crs,
                     dst_transform=chm_ds.transform, dst_crs=chm_ds.crs, resampling=resampling)
    if not np.any(mask_chm == 1):
        return None
    valid_roi = roi & (mask_chm == 1) & np.isfinite(g_chm) & np.isfinite(nir_chm)
    n_valid = int(valid_roi.sum())
    if n_valid == 0:
        return None
    ndwi = (g_chm - nir_chm) / (g_chm + nir_chm + eps)
    fracs = []
    for t in T_ndwi:
        water_roi = valid_roi & (ndwi > t) & (nir_chm < t_nir)
        fracs.append(water_roi.sum() / n_valid)
    return float(np.mean(fracs))


def compute_water_thresholds_from_grid(
    chip_rows: List[Dict[str, Any]],
    r_in: int = 45,
    t_ndwi_grid: Optional[List[float]] = None,
    t_nir_grid: Optional[List[float]] = None,
    ndwi_delta: float = 0.05,
    max_water_chips: int = 100,
    max_nonwater_chips: int = 300,
    max_rois_per_chip: int = 15,
    seed: int = 42,
) -> Tuple[float, float, List[float], float, Dict[str, Any], Dict[str, Any]]:
    """Search NDWI and NIR thresholds using water and non-water chips."""
    if t_ndwi_grid is None:
        t_ndwi_grid = [round(0.10 + i * 0.03, 2) for i in range(11)]
    if t_nir_grid is None:
        t_nir_grid = [round(0.08 + i * 0.03, 2) for i in range(8)]
    rng = random.Random(seed)
    water_rows = [r for r in chip_rows if r["lc_code"] == 11]
    nonwater_rows = [r for r in chip_rows if r["lc_code"] != 11]
    if len(water_rows) > max_water_chips:
        water_rows = rng.sample(water_rows, max_water_chips)
    if len(nonwater_rows) > max_nonwater_chips:
        nonwater_rows = rng.sample(nonwater_rows, max_nonwater_chips)
    if not water_rows or not nonwater_rows:
        default_cfg = {"P_water_hard": 0.45, "P_water_trap": 0.55, "P_water_ok": 0.15, "T_ndwi": [0.20, 0.25, 0.30], "t_nir": 0.15}
        return 0.25, 0.15, [0.20, 0.25, 0.30], 0.15, default_cfg, {"note": "Missing water or non-water Sample, use default thresholds"}

    best_score = -1.0
    best_t_ndwi, best_t_nir = 0.25, 0.15
    grid_scores: List[Dict[str, Any]] = []
    for t_ndwi in t_ndwi_grid:
        for t_nir in t_nir_grid:
            w_fracs = [_chip_water_frac(r["naip_path"], t_ndwi, t_nir) for r in water_rows]
            nw_fracs = [_chip_water_frac(r["naip_path"], t_ndwi, t_nir) for r in nonwater_rows]
            w_fracs = [x for x in w_fracs if x is not None]
            nw_fracs = [x for x in nw_fracs if x is not None]
            if not w_fracs:
                continue
            mean_water = float(np.mean(w_fracs))
            mean_nonwater = float(np.mean(nw_fracs)) if nw_fracs else 0.0
            precision = mean_water / (mean_water + mean_nonwater + 1e-9)
            score = precision + 0.2 * mean_water
            grid_scores.append({"t_ndwi": t_ndwi, "t_nir": t_nir, "precision": precision, "score": score})
            if score > best_score:
                best_score = score
                best_t_ndwi, best_t_nir = t_ndwi, t_nir

    T_ndwi = [
        max(0.0, best_t_ndwi - ndwi_delta),
        best_t_ndwi,
        min(1.0, best_t_ndwi + ndwi_delta),
    ]
    T_ndwi = list(sorted(set(round(t, 2) for t in T_ndwi)))

    all_water_roi_fracs: List[float] = []
    all_nonwater_roi_fracs: List[float] = []
    for rows, out_list in [(water_rows, all_water_roi_fracs), (nonwater_rows, all_nonwater_roi_fracs)]:
        for row in rows:
            chm_m = read_chm_meters(row["chm_path"])
            H, W = chm_m.shape
            if H <= 2 * r_in or W <= 2 * r_in:
                continue
            for _ in range(max_rois_per_chip):
                cy = rng.randint(r_in, H - r_in - 1)
                cx = rng.randint(r_in, W - r_in - 1)
                wf = _roi_water_frac_in(
                    row["naip_path"], row["chm_path"], cy, cx, r_in, T_ndwi, best_t_nir
                )
                if wf is not None:
                    out_list.append(wf)
    if not all_nonwater_roi_fracs:
        P_water_ok = 0.15
        P_water_hard = 0.45
        P_water_trap = 0.55
    else:
        P_water_ok = float(np.percentile(all_nonwater_roi_fracs, 80))
        P_water_hard = float(np.percentile(all_nonwater_roi_fracs, 99)) + 0.05
        P_water_trap = float(np.percentile(all_water_roi_fracs, 70)) if all_water_roi_fracs else 0.55
        if P_water_ok >= P_water_hard:
            P_water_ok = P_water_hard - 0.05
        if P_water_hard > P_water_trap:
            P_water_trap = P_water_hard + 0.05
    water_cfg = {
        "P_water_hard": round(P_water_hard, 3),
        "P_water_trap": round(P_water_trap, 3),
        "P_water_ok": round(P_water_ok, 3),
        "T_ndwi": T_ndwi,
        "t_nir": best_t_nir,
    }
    diag = {
        "grid_best_t_ndwi": best_t_ndwi,
        "grid_best_t_nir": best_t_nir,
        "n_water_chips": len(water_rows),
        "n_nonwater_chips": len(nonwater_rows),
        "n_water_rois": len(all_water_roi_fracs),
        "n_nonwater_rois": len(all_nonwater_roi_fracs),
        "nonwater_roi_p80": P_water_ok,
        "nonwater_roi_p99": float(np.percentile(all_nonwater_roi_fracs, 99)) if all_nonwater_roi_fracs else None,
        "water_roi_p70": P_water_trap if all_water_roi_fracs else None,
        "grid_scores_sample": grid_scores[:5],
    }
    return best_t_ndwi, best_t_nir, T_ndwi, best_t_nir, water_cfg, diag


def quantile_range(
    values: List[float],
    q_low: float = 0.60,
    q_high: float = 0.80,
) -> Tuple[float, float]:

    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    low = float(np.nanpercentile(arr, q_low * 100.0))
    high = float(np.nanpercentile(arr, q_high * 100.0))
    return low, high


def _diagnostics_step4(
    delta_in: float,
    delta_out: float,
    delta_result: Optional[Tuple[float, List[float], Dict[str, Any]]],
) -> Dict[str, Any]:
    out = {"delta_in": delta_in, "delta_out": delta_out}
    if delta_result is not None:
        _, _, d = delta_result
        out["data_driven"] = d
        out["note"] = "Margins estimated from differences in masked mean height."
    else:
        out["note"] = "Using configured values."
    return out


def _diagnostics_step5(
    S_rgb: float,
    S_rgb_pair: float,
    s_rgb_result: Optional[Tuple[float, float, Dict[str, Any]]],
) -> Dict[str, Any]:
    out = {"S_rgb": S_rgb, "S_rgb_pair": S_rgb_pair}
    if s_rgb_result is not None:
        _, _, d = s_rgb_result
        out["data_driven"] = d
        out["note"] = "Cosine similarity of RGB histograms from random and same-class pairs."
    else:
        out["note"] = "Using configured values."
    return out


def _diagnostics_step7(
    water_cfg: Dict[str, Any],
    water_result: Optional[Tuple[float, float, List[float], float, Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    out = dict(water_cfg)
    if water_result is not None:
        _, _, _, _, _, diag = water_result
        out["data_driven"] = diag
        out["note"] = "Water and non-water chip comparison using NDWI, NIR and sampled interior fractions."
    else:
        out["note"] = "Using configured values."
    return out


def build_T_range_from_stats(
    veg_means_by_lc: Dict[str, List[float]],
    q_low: float = 0.60,
    q_high: float = 0.80,
    q_low_water: float = 0.50,
    q_high_water: float = 0.95,
    w_min_water: float = 0.2,
    T_high_water_cap: float = 1.0,
    margin_separation: float = 0.2,
) -> Dict[str, Dict[str, Any]]:
    """Estimate class-dependent height intervals from valid masked measurements."""
    out: Dict[str, Dict[str, Any]] = {}
    for lc, means in veg_means_by_lc.items():
        if not means:
            continue
        if lc == "water":
            T_low, T_high = quantile_range(means, q_low=q_low_water, q_high=q_high_water)
            if np.isfinite(T_high - T_low) and (T_high - T_low) < w_min_water:
                T_high = T_low + w_min_water
            if np.isfinite(T_high) and T_high > T_high_water_cap:
                T_high = T_high_water_cap
            out[lc] = {
                "T_low": round(float(T_low), 3),
                "T_high": round(float(T_high), 3),
                "q_low": q_low_water,
                "q_high": q_high_water,
                "w_min_water": w_min_water,
                "T_high_cap": T_high_water_cap,
                "n_samples": len(means),
            }
        else:
            T_low, T_high = quantile_range(means, q_low=q_low, q_high=q_high)
            out[lc] = {
                "T_low": round(float(T_low), 3),
                "T_high": round(float(T_high), 3),
                "q_low": q_low,
                "q_high": q_high,
                "n_samples": len(means),
            }


    if "water" in out and "shrubland" in out:
        T_high_w = out["water"]["T_high"]
        T_low_s = out["shrubland"]["T_low"]
        if np.isfinite(T_high_w) and np.isfinite(T_low_s) and (T_high_w + margin_separation) >= T_low_s:
            # Tighten the upper bound for water.
            new_high_w = T_low_s - margin_separation
            if new_high_w > out["water"]["T_low"]:
                out["water"]["T_high"] = round(new_high_w, 3)
                out["water"]["separation_adjusted"] = True
            else:
                # Alternatively raise the lower bound for shrubland.
                out["shrubland"]["T_low"] = round(T_high_w + margin_separation, 3)
                out["shrubland"]["separation_adjusted"] = True
    return out


def build_T_open_T_shelter(
    all_stats: List[ChipStats],
    q_open: float = 0.20,
    q_shelter: float = 0.80,
) -> Dict[str, float]:
    """Estimate open and shelter height thresholds from the selected quantiles."""
    if not all_stats:
        return {
            "T_open": float("nan"),
            "T_shelter": float("nan"),
            "q_open": q_open,
            "q_shelter": q_shelter,
            "n_samples": 0,
        }
    means = np.array([s.mean_h for s in all_stats], dtype=np.float32)
    means = means[np.isfinite(means)]
    if means.size == 0:
        return {
            "T_open": float("nan"),
            "T_shelter": float("nan"),
            "q_open": q_open,
            "q_shelter": q_shelter,
            "n_samples": 0,
        }
    T_open = float(np.nanpercentile(means, q_open * 100.0))
    T_shelter = float(np.nanpercentile(means, q_shelter * 100.0))
    return {
        "T_open": round(T_open, 3),
        "T_shelter": round(T_shelter, 3),
        "q_open": q_open,
        "q_shelter": q_shelter,
        "n_samples": int(means.size),
    }


def build_l5_config(
    per_lc_stats: Dict[str, List[ChipStats]],
    all_stats: List[ChipStats],
    veg_means_by_lc: Dict[str, List[float]],
    args: argparse.Namespace,
    delta_result: Optional[Tuple[float, List[float], Dict[str, Any]]] = None,
    s_rgb_result: Optional[Tuple[float, float, Dict[str, Any]]] = None,
    water_result: Optional[Tuple[float, float, List[float], float, Dict[str, Any], Dict[str, Any]]] = None,
) -> Dict:
    """Assemble calibration estimates, sampling parameters and diagnostics."""

    delta_in = args.delta_in
    delta_out = args.delta_out
    if delta_result is not None:
        recommended_delta, _, _ = delta_result
        delta_in = delta_out = recommended_delta


    S_rgb = args.S_rgb
    S_rgb_pair = args.S_rgb_pair
    if s_rgb_result is not None:
        s_r, s_rp, _ = s_rgb_result
        S_rgb = s_r
        S_rgb_pair = s_rp


    T_range_by_lc = build_T_range_from_stats(
        veg_means_by_lc,
        q_low=args.T_range_q_low,
        q_high=args.T_range_q_high,
        q_low_water=getattr(args, "T_range_q_low_water", 0.50),
        q_high_water=getattr(args, "T_range_q_high_water", 0.95),
        w_min_water=getattr(args, "w_min_water", 0.2),
        T_high_water_cap=getattr(args, "T_high_water_cap", 1.0),
        margin_separation=getattr(args, "margin_separation", 0.2),
    )

    # Estimate the OSP openness and shelter thresholds from chip mean heights.
    open_shelter_cfg = build_T_open_T_shelter(
        all_stats,
        q_open=args.T_open_q,
        q_shelter=args.T_shelter_q,
    )


    water_cfg = {
        "P_water_hard": args.P_water_hard,
        "P_water_trap": args.P_water_trap,
        "P_water_ok": args.P_water_ok,
        "T_ndwi": args.T_ndwi,
        "t_nir": args.t_nir,
    }
    if water_result is not None:
        _, _, _, _, w_cfg, _ = water_result
        water_cfg = dict(w_cfg)


    config = {
        "meta": {
            "source_files_csv": str(args.files_csv.resolve()),
            "data_root": str(args.data_root.resolve()),
            "description": "Calibrated L5 parameters based on CHM-NAIP dataset statistics.",
        },
        "global": {
            "T_range_by_land_cover": T_range_by_lc,
            "K_T": args.K_T,
            "P_HIGH": args.P_HIGH,
            "P_LOW": args.P_LOW,
            "comparison_operator": ">",
            "linspace_includes_end": True,
        },
        "L5_1": {
            "T_range": {
                lc: T_range_by_lc.get(lc)
                for lc in ("forest", "shrubland", "water")
                if lc in T_range_by_lc
            },
            "delta_in": delta_in,
            "delta_out": delta_out,
            "S_rgb": S_rgb,
        },
        "L5_2": {
            # Valid pixel fractions.
            "valid_frac_rgb": args.valid_frac_rgb,
            "valid_frac_chm": args.valid_frac_chm,
            # Global height tolerances for swapped CHM candidates.
            "epsilon_mean": args.epsilon_mean,
            "epsilon_p95": args.epsilon_p95,
            # Multiscale alignment parameters.
            "align_scales": args.align_scales,
            "P_win": args.l5_2_P_win,
            "delta_align": args.delta_align,
            "A_min": args.A_min,

            "align_score_impl": {
                "structure_extractor": args.align_structure_extractor,
                "correlation_type": args.align_corr_type,
            },
        },
        "L5_3": {
            "T_range": {
                lc: T_range_by_lc.get(lc)
                for lc in ("forest", "shrubland")
                if lc in T_range_by_lc
            },
            "K_T": args.K_T,
            "P_HIGH": args.P_HIGH,
            "P_LOW": args.P_LOW,
            "S_rgb_pair": S_rgb_pair,
        },
        "L5_4": {
            "r_in": args.r_in,
            "R_out_min": args.R_out_min,
            "R_out_max": args.R_out_max,
            "K_R": args.K_R,
            "M_sep": args.M_sep,
            "T_open": open_shelter_cfg["T_open"],
            "T_shelter": open_shelter_cfg["T_shelter"],
            "open_shelter_estimation": {
                "q_open": open_shelter_cfg["q_open"],
                "q_shelter": open_shelter_cfg["q_shelter"],
                "n_samples": open_shelter_cfg["n_samples"],
            },
            "water": water_cfg,

            "score_weights": {
                "a": args.weight_a,
                "b": args.weight_b,
                "c": args.weight_c,
                "d": args.weight_d,
                "e": args.weight_e,
            },
            "stability": {
                "P_win": args.l5_4_P_win,
                "delta_score": args.delta_score,
            },
        },
        "diagnostics": {
            "step1_basic_stats": {
                "n_total_chips": len(all_stats),
                "global_mean_h_min": float(min(s.mean_h for s in all_stats)),
                "global_mean_h_max": float(max(s.mean_h for s in all_stats)),
                "global_p95_h_min": float(min(s.p95_h for s in all_stats)),
                "global_p95_h_max": float(max(s.p95_h for s in all_stats)),
            },
            "step2_T_range_per_land_cover": {
                "T_range_by_lc": T_range_by_lc,
                "implementation_fixed": {
                    "M_valid": "(naip_mask==1) AND (chm valid)",
                    "veg": "M_veg=(NDVI>t_veg), M=M_valid AND M_veg, quality |M|>=N_min and |M|/|M_valid|>=p_min",
                    "water": "M_w0=(NDWI>t_ndwi) AND (NDVI<t_ndvi_water) AND (NIR<t_nir_water), optional M_tex, quality N_min/p_min_water",
                    "water_quantiles": "Q50–Q95, w_min_water, T_high_cap; separation T_high(water)+margin < T_low(shrubland)",
                    "comparison_operator": ">",
                    "linspace_includes_end": True,
                },
                "note": "Height ranges use vegetation or water masks with minimum support checks.",
            },
            "step3_K_T_P_HIGH_P_LOW": {
                "K_T": args.K_T,
                "P_HIGH": args.P_HIGH,
                "P_LOW": args.P_LOW,
                "note": "These CMD settings use the legacy L5_3 key. See the frozen parameters for the released task.",
            },
            "step4_delta_in_out": _diagnostics_step4(delta_in, delta_out, delta_result),
            "step5_S_rgb_S_rgb_pair": _diagnostics_step5(S_rgb, S_rgb_pair, s_rgb_result),
            "step6_L5_2_thresholds": {
                "valid_frac_rgb": args.valid_frac_rgb,
                "valid_frac_chm": args.valid_frac_chm,
                "epsilon_mean": args.epsilon_mean,
                "epsilon_p95": args.epsilon_p95,
                "P_win": args.l5_2_P_win,
                "delta_align": args.delta_align,
                "A_min": args.A_min,
                "align_scales": args.align_scales,
                "align_score_impl": {
                    "structure_extractor": args.align_structure_extractor,
                    "correlation_type": args.align_corr_type,
                },
                "note": "Cross-modal alignment settings for the L4 builder.",
            },
            "step7_water_thresholds": _diagnostics_step7(water_cfg, water_result),
            "step8_L5_4_geometry_and_scores": {
                "r_in": args.r_in,
                "R_out_min": args.R_out_min,
                "R_out_max": args.R_out_max,
                "K_R": args.K_R,
                "M_sep": args.M_sep,
                "T_open_T_shelter": open_shelter_cfg,
                "score_weights": {"a": args.weight_a, "b": args.weight_b, "c": args.weight_c, "d": args.weight_d, "e": args.weight_e},
                "stability": {"P_win": args.l5_4_P_win, "delta_score": args.delta_score},
                "note": "Site selection uses an interior disk and a surrounding ring.",
            },
        },
    }

    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            __doc__
        )
    )
    script_dir = Path(__file__).resolve().parent
    default_data_root = script_dir.parent / "data"
    default_files_csv = script_dir.parent / "docs/metadata/files.csv"

    parser.add_argument(
        "--data_root",
        type=Path,
        default=default_data_root,
        help="Base directory for source imagery and annotations.",
    )
    parser.add_argument(
        "--files_csv",
        type=Path,
        default=default_files_csv,
        help="CSV catalogue of source pairs.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Limit the number of catalogue entries used for calibration.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir.parent / "configs/l5_config.jsonl",
        help="Output path.",
    )


    parser.add_argument(
        "--ndvi_thresh_veg",
        type=float,
        default=0.2,
        help="Minimum NDVI for the vegetation mask.",
    )
    parser.add_argument(
        "--min_veg_frac",
        type=float,
        default=0.05,
        help="Minimum vegetation fraction.",
    )
    parser.add_argument(
        "--N_min",
        type=int,
        default=100,
        help="Minimum mask support in pixels.",
    )
    parser.add_argument(
        "--p_min_water",
        type=float,
        default=0.05,
        help="Minimum support fraction for water pixels.",
    )
    parser.add_argument(
        "--t_ndwi_water",
        type=float,
        default=0.2,
        help="NDWI threshold for the water mask.",
    )
    parser.add_argument(
        "--t_ndvi_water",
        type=float,
        default=0.0,
        help="NDVI threshold for the water mask.",
    )
    parser.add_argument(
        "--t_nir_water",
        type=float,
        default=0.25,
        help="NIR threshold for the water mask.",
    )
    parser.add_argument(
        "--t_tex_water",
        type=float,
        default=None,
        help="Texture cutoff for water detection.",
    )

    # Class-specific quantiles for interval calibration.
    parser.add_argument(
        "--T_range_q_low",
        type=float,
        default=0.60,
        help="Lower quantile for the vegetation height interval.",
    )
    parser.add_argument(
        "--T_range_q_high",
        type=float,
        default=0.80,
        help="Upper quantile for the vegetation height interval.",
    )
    parser.add_argument(
        "--T_range_q_low_water",
        type=float,
        default=0.50,
        help="Lower quantile for the water height interval.",
    )
    parser.add_argument(
        "--T_range_q_high_water",
        type=float,
        default=0.95,
        help="Upper quantile for the water height interval.",
    )
    parser.add_argument(
        "--w_min_water",
        type=float,
        default=0.2,
        help="Minimum interval width for water.",
    )
    parser.add_argument(
        "--T_high_water_cap",
        type=float,
        default=1.0,
        help="Upper limit on the water interval.",
    )
    parser.add_argument(
        "--margin_separation",
        type=float,
        default=0.2,
        help="Separation margin for height intervals.",
    )

    # Height margins for candidate selection.
    parser.add_argument(
        "--K_T",
        type=int,
        default=11,
        help="Number of thresholds in the height grid.",
    )
    parser.add_argument(
        "--P_HIGH",
        type=float,
        default=0.8,
        help="Lower score limit for the high-canopy group.",
    )
    parser.add_argument(
        "--P_LOW",
        type=float,
        default=0.2,
        help="Upper score limit for the low-canopy group.",
    )
    parser.add_argument(
        "--delta_in",
        type=float,
        default=0.5,
        help="Inner height margin in meters.",
    )
    parser.add_argument(
        "--delta_out",
        type=float,
        default=0.5,
        help="Outer height margin in meters.",
    )
    parser.add_argument(
        "--S_rgb",
        type=float,
        default=0.90,
        help="Minimum visual similarity for SGF.",
    )
    parser.add_argument(
        "--S_rgb_pair",
        type=float,
        default=0.92,
        help="Similarity threshold for paired candidates.",
    )


    parser.add_argument(
        "--valid_frac_rgb",
        type=float,
        default=0.98,
        help="Minimum valid RGB fraction.",
    )
    parser.add_argument(
        "--valid_frac_chm",
        type=float,
        default=0.98,
        help="Minimum valid CHM fraction.",
    )
    parser.add_argument(
        "--epsilon_mean",
        type=float,
        default=2.0,
        help="Mean height tolerance.",
    )
    parser.add_argument(
        "--epsilon_p95",
        type=float,
        default=5.0,
        help="Height tolerance at the 95th percentile.",
    )
    parser.add_argument(
        "--align_scales",
        type=lambda s: [int(x) for x in s.split(",")],
        default="4,8,16",
        help="Scales used to compare spatial structure.",
    )
    parser.add_argument(
        "--l5_2_P_win",
        type=float,
        default=0.8,
        help="Win-rate parameter for cross-modal alignment.",
    )
    parser.add_argument(
        "--delta_align",
        type=float,
        default=0.12,
        help="Minimum alignment score separation.",
    )
    parser.add_argument(
        "--A_min",
        type=float,
        default=0.10,
        help="Minimum alignment score.",
    )
    parser.add_argument(
        "--align_structure_extractor",
        type=str,
        default="gradient",
        choices=["gradient", "local_std"],
        help="Structure extraction method.",
    )
    parser.add_argument(
        "--align_corr_type",
        type=str,
        default="spearman",
        choices=["spearman", "pearson"],
        help="Correlation metric for alignment.",
    )

    # OSP geometry and thresholds use the legacy L5_4 key.
    parser.add_argument(
        "--T_open_q",
        type=float,
        default=0.20,
        help="Quantile for the open-area threshold.",
    )
    parser.add_argument(
        "--T_shelter_q",
        type=float,
        default=0.80,
        help="Quantile for the shelter threshold.",
    )
    parser.add_argument(
        "--r_in",
        type=int,
        default=45,
        help="Interior radius in pixels.",
    )
    parser.add_argument(
        "--R_out_min",
        type=int,
        default=70,
        help="Smallest outer radius in pixels.",
    )
    parser.add_argument(
        "--R_out_max",
        type=int,
        default=95,
        help="Largest outer radius in pixels.",
    )
    parser.add_argument(
        "--K_R",
        type=int,
        default=7,
        help="Number of sampled radii.",
    )
    parser.add_argument(
        "--M_sep",
        type=int,
        default=10,
        help="Spatial separation parameter.",
    )
    parser.add_argument(
        "--P_water_hard",
        type=float,
        default=0.9,
        help="Water fraction at which a candidate becomes ineligible.",
    )
    parser.add_argument(
        "--P_water_trap",
        type=float,
        default=0.3,
        help="Water trap threshold.",
    )
    parser.add_argument(
        "--P_water_ok",
        type=float,
        default=0.6,
        help="Maximum water fraction in the selected candidate.",
    )
    parser.add_argument(
        "--T_ndwi",
        type=lambda s: [float(x) for x in s.split(",")],
        default="0.2,0.25,0.3",
        help="NDWI threshold for OSP.",
    )
    parser.add_argument(
        "--t_nir",
        type=float,
        default=0.1,
        help="NIR threshold for OSP.",
    )
    parser.add_argument(
        "--weight_a",
        type=float,
        default=1.0,
        help="Weight for OSP score term a.",
    )
    parser.add_argument(
        "--weight_b",
        type=float,
        default=1.0,
        help="Weight for OSP score term b.",
    )
    parser.add_argument(
        "--weight_c",
        type=float,
        default=1.0,
        help="Weight for OSP score term c.",
    )
    parser.add_argument(
        "--weight_d",
        type=float,
        default=1.0,
        help="Weight for OSP score term d.",
    )
    parser.add_argument(
        "--weight_e",
        type=float,
        default=1.0,
        help="Weight for OSP score term e.",
    )
    parser.add_argument(
        "--l5_4_P_win",
        type=float,
        default=0.8,
        help="Stored OSP win-rate parameter.",
    )
    parser.add_argument(
        "--delta_score",
        type=float,
        default=0.5,
        help="Required structural score margin.",
    )

    # Controlled sampling parameters for data-driven steps
    parser.add_argument(
        "--max_delta_samples",
        type=int,
        default=200,
        help="Maximum number of delta samples.",
    )
    parser.add_argument(
        "--max_rgb_random_pairs",
        type=int,
        default=500,
        help="Maximum number of rgb random pairs.",
    )
    parser.add_argument(
        "--max_rgb_same_class_pairs",
        type=int,
        default=500,
        help="Maximum number of rgb same class pairs.",
    )
    parser.add_argument(
        "--max_water_chips",
        type=int,
        default=100,
        help="Maximum number of water chips.",
    )
    parser.add_argument(
        "--max_nonwater_chips",
        type=int,
        default=300,
        help="Maximum number of nonwater chips.",
    )
    parser.add_argument(
        "--max_rois_per_chip",
        type=int,
        default=15,
        help="Maximum number of rois per chip.",
    )
    parser.add_argument(
        "--skip_step4",
        action="store_true",
        help="Skip margin estimation.",
    )
    parser.add_argument(
        "--skip_step5",
        action="store_true",
        help="Skip RGB threshold estimation.",
    )
    parser.add_argument(
        "--skip_step7",
        action="store_true",
        help="Skip water mask calibration.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data_root.exists():
        raise SystemExit(f"Data Root Directory does not exist: {args.data_root}")
    if not args.files_csv.exists():
        raise SystemExit(f"files.csv Cannot initialise Evolution’s mail component.: {args.files_csv}")

    print(f"[calibrate_l5_params] data_root = {args.data_root}", flush=True)
    print(f"[calibrate_l5_params] files_csv = {args.files_csv}", flush=True)
    if args.max_rows is not None:
        print(f"[calibrate_l5_params] Only before use {args.max_rows} And the sample is counting.", flush=True)

    # Summarize source measurements by dominant land-cover class.
    per_lc_stats, all_stats, veg_means_by_lc, chip_rows = collect_stats_by_land_cover(
        files_csv=args.files_csv,
        data_root=args.data_root,
        max_rows=args.max_rows,
        ndvi_thresh_veg=args.ndvi_thresh_veg,
        min_veg_frac=args.min_veg_frac,
        N_min=args.N_min,
        p_min_water=args.p_min_water,
        t_ndwi_water=args.t_ndwi_water,
        t_ndvi_water=args.t_ndvi_water,
        t_nir_water=args.t_nir_water,
        t_tex_water=args.t_tex_water,
    )
    if not all_stats:
        raise SystemExit("No usable CHM measurements. Check source paths and catalogue entries.")


    mean_h_min = min(s.mean_h for s in all_stats)
    mean_h_max = max(s.mean_h for s in all_stats)
    p95_min = min(s.p95_h for s in all_stats)
    p95_max = max(s.p95_h for s in all_stats)
    print("[Step 1] Estimate chip statistics", flush=True)
    print(
        f"  Number of valid samples={len(all_stats)}, chip_rows={len(chip_rows)}, land_cover Category={len(per_lc_stats)}",
        flush=True,
    )
    print(
        f"  global mean_h=[{mean_h_min:.3f}, {mean_h_max:.3f}] m, p95_h=[{p95_min:.3f}, {p95_max:.3f}] m",
        flush=True,
    )
    for lc, stats_list in sorted(per_lc_stats.items()):
        n_veg = len(veg_means_by_lc.get(lc, []))
        print(f"  {lc}: n_chips={len(stats_list)}, n_veg_mean={n_veg}", flush=True)


    delta_result = None
    if chip_rows and not getattr(args, "skip_step4", False):
        print("[Step 4] Estimate height margins", flush=True)
        recommended, deltas, diag = compute_delta_recommendation(
            chip_rows, max_samples=args.max_delta_samples
        )
        delta_result = (recommended, deltas, diag)
        print(f"  Recommendations δ (P95)={recommended:.4f} m, n_deltas={len(deltas)}", flush=True)
    else:
        print("[Step 4] Estimate height margins", flush=True)
        print(f"  delta_in={args.delta_in}, delta_out={args.delta_out}", flush=True)


    s_rgb_result = None
    if chip_rows and not getattr(args, "skip_step5", False):
        print("[Step 5] Compute visual similarity thresholds", flush=True)
        s_r, s_rp, diag = compute_s_rgb_from_histograms(
            chip_rows,
            max_random_pairs=args.max_rgb_random_pairs,
            max_same_class_pairs=args.max_rgb_same_class_pairs,
        )
        s_rgb_result = (s_r, s_rp, diag)
        print(f"  S_rgb={s_r:.3f}, S_rgb_pair={s_rp:.3f}", flush=True)
    else:
        print("[Step 5] Compute visual similarity thresholds", flush=True)
        print(f"  S_rgb={args.S_rgb}, S_rgb_pair={args.S_rgb_pair}", flush=True)


    water_result = None
    if chip_rows and not getattr(args, "skip_step7", False):
        print("[Step 7] Calibrate the water mask", flush=True)
        water_result = compute_water_thresholds_from_grid(
            chip_rows,
            r_in=args.r_in,
            max_water_chips=args.max_water_chips,
            max_nonwater_chips=args.max_nonwater_chips,
            max_rois_per_chip=args.max_rois_per_chip,
        )
        w = water_result[4]
        print(
            f"  t_ndwi*={water_result[0]:.2f}, t_nir*={water_result[1]:.2f}, "
            f"P_water_ok={w['P_water_ok']:.3f}, P_water_hard={w['P_water_hard']:.3f}, P_water_trap={w['P_water_trap']:.3f}",
            flush=True,
        )
    else:
        print("[Step 7] Calibrate the water mask", flush=True)
        print(
            f"  T_ndwi={args.T_ndwi}, t_nir={args.t_nir}, "
            f"P_water_ok={args.P_water_ok}, P_water_hard={args.P_water_hard}, P_water_trap={args.P_water_trap}",
            flush=True,
        )


    config = build_l5_config(
        per_lc_stats,
        all_stats,
        veg_means_by_lc,
        args,
        delta_result=delta_result,
        s_rgb_result=s_rgb_result,
        water_result=water_result,
    )


    tr = config["L5_1"].get("T_range") or {}
    print("[Step 2] Estimate class height intervals", flush=True)
    for lc, v in sorted(tr.items()):
        if isinstance(v, dict) and "T_low" in v:
            print(f"  {lc}: T_low={v['T_low']}, T_high={v['T_high']}, n={v.get('n_samples', '')}", flush=True)
        else:
            print(f"  {lc}: {v}", flush=True)

    print("[Step 4] Final adoption: delta_in={}, delta_out={}".format(config["L5_1"]["delta_in"], config["L5_1"]["delta_out"]), flush=True)
    print("[Step 5] Final adoption: S_rgb={}, S_rgb_pair={}".format(config["L5_1"]["S_rgb"], config["L5_3"]["S_rgb_pair"]), flush=True)
    w = config["L5_4"]["water"]
    print(
        "[Step 7] Final adoption: T_ndwi={}, t_nir={}, P_water_ok={}, P_water_hard={}, P_water_trap={}".format(
            w["T_ndwi"], w["t_nir"], w["P_water_ok"], w["P_water_hard"], w["P_water_trap"]
        ),
        flush=True,
    )

    g = config["global"]
    print("[Step 3] Set canopy thresholds", flush=True)
    print(f"  K_T={g['K_T']}, P_HIGH={g['P_HIGH']}, P_LOW={g['P_LOW']}", flush=True)

    print("[Step 6] Set cross-modal matching parameters", flush=True)
    l52 = config["L5_2"]
    print(
        f"  valid_frac_rgb={l52['valid_frac_rgb']}, valid_frac_chm={l52['valid_frac_chm']}, "
        f"epsilon_mean={l52['epsilon_mean']}, epsilon_p95={l52['epsilon_p95']}",
        flush=True,
    )
    print(
        f"  P_win={l52['P_win']}, delta_align={l52['delta_align']}, A_min={l52['A_min']}",
        flush=True,
    )

    l54 = config["L5_4"]
    print("[Step 8] Configure OSP radii, thresholds and weights", flush=True)
    print(
        f"  r_in={l54['r_in']}, R_out=[{l54['R_out_min']},{l54['R_out_max']}], K_R={l54['K_R']}, M_sep={l54['M_sep']}",
        flush=True,
    )
    print(f"  T_open={l54['T_open']}, T_shelter={l54['T_shelter']}", flush=True)
    print(f"  score_weights a–e={list(l54['score_weights'].values())}", flush=True)
    print(f"  stability: P_win={l54['stability']['P_win']}, delta_score={l54['stability']['delta_score']}", flush=True)


    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"[calibrate_l5_params] Written Configuration -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
