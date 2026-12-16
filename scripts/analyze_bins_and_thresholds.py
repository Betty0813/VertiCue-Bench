#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize source measurements for bin and threshold analysis.

Consult the task builders for the bins used in the release.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import rasterio

CHM_NODATA = 65535
# Use the L1 sampling margins when checking candidate thresholds.
EDGE_MARGIN = 28
MIN_POINT_DIST_PX = 30
M_MARGIN_DEFAULT = 0.5


ROI_SIZE_L2_1 = 64


CANDIDATE_ABS_BOUNDS = [0, 2, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60]
CANDIDATE_DIFF_BOUNDS = [0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 30]


def read_chm_meters(path: Path) -> np.ndarray:
    """Load CHM heights in meters using the raster validity information."""
    with rasterio.open(path) as ds:
        arr = ds.read(1).astype(np.float32)
    return np.where(arr == CHM_NODATA, np.nan, arr / 100.0)


def collect_point_heights(chm_dir: Path, max_pixels_per_file: int = 50000, seed: int = 42) -> np.ndarray:

    rng = random.Random(seed)
    tifs = sorted(Path(chm_dir).rglob("*.tif"))
    if not tifs:
        raise FileNotFoundError(f"No one found .tif: {chm_dir}")
    all_heights = []
    for p in tifs:
        chm = read_chm_meters(p)
        valid = np.isfinite(chm)
        if not np.any(valid):
            continue
        flat = chm[valid].ravel()
        if len(flat) > max_pixels_per_file:
            rng.shuffle(flat)
            flat = flat[:max_pixels_per_file]
        all_heights.append(flat)
    if not all_heights:
        raise ValueError("No valid mimetogram")
    return np.concatenate(all_heights)


def collect_roi_means(chm_dir: Path, roi_size: int = 64, max_rois_per_file: int = 200, seed: int = 42) -> np.ndarray:

    rng = random.Random(seed)
    tifs = sorted(Path(chm_dir).rglob("*.tif"))
    all_means = []
    for p in tifs:
        chm = read_chm_meters(p)
        H, W = chm.shape
        valid = np.isfinite(chm)
        means = []
        step = roi_size
        for y0 in range(0, H - roi_size + 1, step):
            for x0 in range(0, W - roi_size + 1, step):
                patch = chm[y0 : y0 + roi_size, x0 : x0 + roi_size]
                v = np.isfinite(patch)
                if v.sum() / patch.size < 0.95:
                    continue
                means.append(np.nanmean(patch))
        if len(means) > max_rois_per_file:
            rng.shuffle(means)
            means = means[:max_rois_per_file]
        all_means.extend(means)
    if not all_means:
        return np.array([])
    return np.array(all_means)


def collect_roi_medians(
    chm_dir: Path,
    roi_size: int = ROI_SIZE_L2_1,
    max_rois_per_file: int = 200,
    valid_ratio_min: float = 0.95,
    seed: int = 42,
) -> np.ndarray:

    rng = random.Random(seed)
    tifs = sorted(Path(chm_dir).rglob("*.tif"))
    all_medians = []
    for p in tifs:
        chm = read_chm_meters(p)
        H, W = chm.shape
        medians = []
        step = roi_size
        for y0 in range(0, H - roi_size + 1, step):
            for x0 in range(0, W - roi_size + 1, step):
                patch = chm[y0 : y0 + roi_size, x0 : x0 + roi_size]
                v = np.isfinite(patch)
                if v.sum() / patch.size < valid_ratio_min:
                    continue
                medians.append(float(np.nanmedian(patch)))
        if len(medians) > max_rois_per_file:
            rng.shuffle(medians)
            medians = medians[:max_rois_per_file]
        all_medians.extend(medians)
    if not all_medians:
        return np.array([])
    return np.array(all_medians)


def collect_height_differences(
    chm_dir: Path,
    n_pairs_per_file: int = 3000,
    min_dist_px: int = MIN_POINT_DIST_PX,
    margin: int = EDGE_MARGIN,
    seed: int = 42,
) -> np.ndarray:

    rng = random.Random(seed)
    tifs = sorted(Path(chm_dir).rglob("*.tif"))
    all_diffs = []
    for p in tifs:
        chm = read_chm_meters(p)
        H, W = chm.shape
        valid = np.isfinite(chm)
        valid[:margin, :] = False
        valid[-margin:, :] = False
        valid[:, :margin] = False
        valid[:, -margin:] = False
        ys, xs = np.where(valid)
        if len(ys) < 2:
            continue
        idx = np.arange(len(ys))
        rng.shuffle(idx)
        n = 0
        for i in range(len(idx)):
            if n >= n_pairs_per_file:
                break
            for j in range(i + 1, min(i + 50, len(idx))):
                if n >= n_pairs_per_file:
                    break
                i1, i2 = idx[i], idx[j]
                x1, y1 = xs[i1], ys[i1]
                x2, y2 = xs[i2], ys[i2]
                if (x1 - x2) ** 2 + (y1 - y2) ** 2 < min_dist_px ** 2:
                    continue
                h1, h2 = chm[y1, x1], chm[y2, x2]
                if np.isfinite(h1) and np.isfinite(h2):
                    all_diffs.append(abs(h1 - h2))
                    n += 1
    return np.array(all_diffs) if all_diffs else np.array([])


def round_to_candidates(percentiles: List[float], candidates: List[float]) -> List[float]:

    out = []
    for q in percentiles:
        best = min(candidates, key=lambda c: abs(c - q))
        out.append(best)
    out = sorted(set(out))
    return out


def bounds_to_bins(bounds: List[float], max_open: float = 999.0) -> List[Tuple[float, float]]:

    if len(bounds) < 2:
        return []
    bins = []
    for i in range(len(bounds) - 1):
        bins.append((bounds[i], bounds[i + 1]))
    if bounds[-1] < max_open:
        bins.append((bounds[-1], max_open))
    return bins


def count_per_bin(values: np.ndarray, bins: List[Tuple[float, float]]) -> List[int]:

    counts = []
    for lo, hi in bins:
        if hi > 900:
            c = np.sum((values >= lo) & np.isfinite(values))
        else:
            c = np.sum((values >= lo) & (values < hi) & np.isfinite(values))
        counts.append(int(c))
    return counts


def analyze_absolute_bins(
    point_heights: np.ndarray,
    roi_means: np.ndarray,
    quantiles: List[float] = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9],
) -> dict:

    result = {"point": None, "roi_mean": None}
    for name, arr in [("point", point_heights), ("roi_mean", roi_means)]:
        if arr is None or len(arr) == 0:
            continue
        pvals = np.percentile(arr, [q * 100 for q in quantiles])
        rounded = round_to_candidates(pvals.tolist(), CANDIDATE_ABS_BOUNDS)
        rounded = [0] + [x for x in rounded if 0 < x]
        rounded = sorted(set(rounded))
        if len(rounded) < 2:
            rounded = [0, 2, 5, 10, 20, 30, 60]
        bins = bounds_to_bins(rounded, max_open=1000.0)
        counts = count_per_bin(arr, bins)
        n_total = np.sum(np.isfinite(arr))
        # Count observations close to a bin boundary.
        near_bound = 0.0
        for lo, hi in bins:
            if hi < 900:
                near_bound += np.sum((arr >= lo) & (arr < hi) & (np.minimum(arr - lo, hi - arr) < 0.5))
            else:
                near_bound += np.sum((arr >= lo) & (arr - lo < 0.5))
        near_ratio = float(near_bound) / max(1, n_total)
        result[name] = {
            "n": int(n_total),
            "percentiles_raw": {q: float(p) for q, p in zip(quantiles, pvals)},
            "rounded_bounds": rounded,
            "bins": bins,
            "counts_per_bin": counts,
            "frac_near_boundary": round(near_ratio, 4),
        }
    return result


def analyze_diff_bins(
    diffs: np.ndarray,
    quantiles: List[float] = [0.25, 0.5, 0.75, 0.9],
    min_upper_first: float = 0.5,
) -> dict:

    if diffs is None or len(diffs) == 0:
        return {}
    pvals = np.percentile(diffs, [q * 100 for q in quantiles])
    rounded = round_to_candidates(pvals.tolist(), CANDIDATE_DIFF_BOUNDS)
    rounded = [0] + [x for x in rounded if 0 < x]
    rounded = sorted(set(rounded))

    if len(rounded) >= 2 and rounded[1] < min_upper_first:
        rest = [x for x in rounded if x >= min_upper_first]
        rounded = [0] + rest if rest else [0, 2, 5, 10, 20]
    rounded = sorted(set(rounded))
    if len(rounded) < 2:
        rounded = [0, 2, 5, 10, 20, 30]
    bins = bounds_to_bins(rounded, max_open=1000.0)
    counts = count_per_bin(diffs, bins)
    n_total = len(diffs)
    near_bound = 0.0
    for lo, hi in bins:
        if hi < 900:
            near_bound += np.sum((diffs >= lo) & (diffs < hi) & (np.minimum(diffs - lo, hi - diffs) < 0.5))
        else:
            near_bound += np.sum((diffs >= lo) & (diffs - lo < 0.5))
    near_ratio = float(near_bound) / max(1, n_total)
    return {
        "n": int(n_total),
        "percentiles_raw": {q: float(p) for q, p in zip(quantiles, pvals)},
        "rounded_bounds": rounded,
        "bins": bins,
        "counts_per_bin": counts,
        "frac_near_boundary": round(near_ratio, 4),
    }


def analyze_l2_1_median_bins(
    roi_medians: np.ndarray,
    roi_size: int = ROI_SIZE_L2_1,
    quantiles: List[float] = [0.25, 0.5, 0.75, 0.9],
    step_1m: float = 1.0,
    step_0_5m: float = 0.5,
) -> dict:

    arr = roi_medians[np.isfinite(roi_medians)]
    if len(arr) < 2:
        return {"error": "ROI Insufficient median sample", "roi_size_pixels": roi_size}

    overall_min = float(np.min(arr))
    overall_max = float(np.max(arr))
    pvals = np.percentile(arr, [q * 100 for q in quantiles])
    percentiles_raw = {q: float(pvals[i]) for i, q in enumerate(quantiles)}


    h_max_1 = int(np.ceil(overall_max))
    freq_1m = []
    for lo in range(0, h_max_1):
        hi = lo + 1
        count = int(np.sum((arr > lo) & (arr <= hi)))
        freq_1m.append({"interval": f"({lo},{hi}]", "lo": lo, "hi": hi, "count": count})


    n_steps_05 = max(1, int(np.ceil((overall_max - 0) / step_0_5m)))
    freq_0_5m = []
    for i in range(n_steps_05):
        lo = i * step_0_5m
        hi = lo + step_0_5m
        count = int(np.sum((arr > lo) & (arr <= hi)))
        freq_0_5m.append({"interval": f"({lo},{hi}]", "lo": lo, "hi": hi, "count": count})

    # Round candidate boundaries within the central range.
    rounded = round_to_candidates(pvals.tolist(), CANDIDATE_ABS_BOUNDS)
    rounded = [0] + [x for x in rounded if 0 < x]
    rounded = sorted(set(rounded))
    if len(rounded) < 2:
        rounded = [0, 2, 5, 10, 20, 30]

    bins = bounds_to_bins(rounded, max_open=1000.0)
    counts_per_bin = count_per_bin(arr, bins)

    return {
        "roi_size_pixels": roi_size,
        "n_roi_medians": int(len(arr)),
        "overall_range": [round(overall_min, 4), round(overall_max, 4)],
        "percentiles": percentiles_raw,
        "percentile_25_50_75_90": {
            "p25": round(float(pvals[0]), 4),
            "p50": round(float(pvals[1]), 4),
            "p75": round(float(pvals[2]), 4),
            "p90": round(float(pvals[3]), 4),
        },
        "frequency_step_1m": freq_1m,
        "frequency_step_0_5m": freq_0_5m,
        "rounded_bounds": rounded,
        "bins": bins,
        "counts_per_bin": counts_per_bin,
    }


def analyze_l1_2_thresholds(
    point_heights: np.ndarray,
    m_margin: float = M_MARGIN_DEFAULT,
    main_distribution_quantiles: Tuple[float, float] = (0.25, 0.9),
    min_count_each_side: int = 100,
    max_imbalance_ratio: float = 3.0,
) -> dict:

    arr = point_heights[np.isfinite(point_heights)]
    if len(arr) < 2 * min_count_each_side:
        return {"error": "Insufficient number of points"}
    overall_min = float(np.min(arr))
    overall_max = float(np.max(arr))
    lo_q, hi_q = main_distribution_quantiles
    t_lo = float(np.percentile(arr, lo_q * 100))
    t_hi = float(np.percentile(arr, hi_q * 100))

    t_min = max(0, int(np.floor(t_lo)))
    t_max = int(np.ceil(t_hi))

    frac_in_range = float(np.sum((arr >= t_lo) & (arr <= t_hi))) / len(arr)
    valid_T = []
    for T in range(t_min, t_max + 1):
        above = (arr > T) & (np.abs(arr - T) >= m_margin)
        below = (arr <= T) & (np.abs(arr - T) >= m_margin)
        n_yes = int(np.sum(above))
        n_no = int(np.sum(below))
        if n_yes < min_count_each_side or n_no < min_count_each_side:
            continue
        r = max(n_yes, n_no) / max(1, min(n_yes, n_no))
        if r <= max_imbalance_ratio:
            valid_T.append({
                "T": T,
                "n_yes": n_yes,
                "n_no": n_no,
                "ratio": round(r, 2),
            })
    # Count samples in one-meter intervals.
    h_max = int(np.ceil(overall_max))
    step1_bins = []
    count_0 = int(np.sum(arr == 0))
    step1_bins.append({"interval": "0", "lo": 0, "hi": 0, "count": count_0})
    for lo in range(0, h_max):
        hi = lo + 1
        # (lo, hi] i.e., lo < h <= hi
        count = int(np.sum((arr > lo) & (arr <= hi)))
        step1_bins.append({"interval": f"({lo},{hi}]", "lo": lo, "hi": hi, "count": count})

    return {
        "n_points": int(len(arr)),
        "overall_height_range": [overall_min, overall_max],
        "step1_interval_counts": step1_bins,
        "main_distribution_quantiles": main_distribution_quantiles,
        "main_distribution_percentiles_values": {str(lo_q): t_lo, str(hi_q): t_hi},
        "main_distribution_candidate_range": [t_min, t_max],
        "frac_samples_in_main_range": round(frac_in_range, 4),
        "m_margin": m_margin,
        "min_count_each_side": min_count_each_side,
        "max_imbalance_ratio": max_imbalance_ratio,
        "valid_thresholds": valid_T,
        "valid_T_list": [x["T"] for x in valid_T],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_chm = (__import__("pathlib").Path(__file__).resolve().parents[1] / 'data/chm/10-381/381')
    parser.add_argument("--chm_dir", type=Path, default=default_chm, help="Source directory for canopy height rasters.")
    parser.add_argument("--max_pixels_per_file", type=int, default=50000, help="Maximum number of pixel values sampled per raster.")
    parser.add_argument("--max_rois_per_file", type=int, default=200, help="Maximum number of regions sampled per raster.")
    parser.add_argument("--n_diff_pairs_per_file", type=int, default=3000, help="Number of point pairs sampled per raster.")
    parser.add_argument("--m_margin", type=float, default=M_MARGIN_DEFAULT, help="Exclusion margin around a threshold, in meters.")
    parser.add_argument("--main_quantiles", type=float, nargs=2, default=[0.25, 0.99], metavar=("LO", "HI"),
                        help="Quantiles for candidate height boundaries.")
    parser.add_argument("--min_count_each_side", type=int, default=100, help="Minimum support on each side of a split.")
    parser.add_argument("--out", type=Path, default=None, help="Output file or directory.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    chm_dir = args.chm_dir.resolve()
    if not chm_dir.is_dir():
        raise SystemExit(f"Directory does not exist: {chm_dir}")

    # Keep a copy of the terminal output for --out.
    output_lines: List[str] = []

    def log(msg: str = "", end: str = "\n"):
        line = msg + end
        print(msg, end=end, flush=True)
        output_lines.append(line)

    log("Loading CHM Datasets…")
    point_heights = collect_point_heights(chm_dir, max_pixels_per_file=args.max_pixels_per_file, seed=args.seed)
    log(f"  Point height: {len(point_heights)} pixels")

    roi_means = collect_roi_means(chm_dir, max_rois_per_file=args.max_rois_per_file, seed=args.seed)
    log(f"  ROI Mean: {len(roi_means)} samples")

    roi_medians = collect_roi_medians(
        chm_dir,
        roi_size=ROI_SIZE_L2_1,
        max_rois_per_file=args.max_rois_per_file,
        seed=args.seed,
    )
    log(f"  ROI median (L2-1 Window {ROI_SIZE_L2_1}×{ROI_SIZE_L2_1}): {len(roi_medians)} samples")

    diffs = collect_height_differences(
        chm_dir,
        n_pairs_per_file=args.n_diff_pairs_per_file,
        min_dist_px=MIN_POINT_DIST_PX,
        margin=EDGE_MARGIN,
        seed=args.seed,
    )
    log(f"  Height differences: {len(diffs)} pairs")

    log("\n========== Absolute height bins (L1-1 / L2-1)==========")
    abs_result = analyze_absolute_bins(point_heights, roi_means)
    for name, data in [("Point height (L1-1)", abs_result["point"]), ("ROI Mean (L2-1)", abs_result["roi_mean"])]:
        if data is None:
            continue
        log(f"\n--- {name} ---")
        log(f"  Samples: {data['n']}")
        log(f"  Raw percentiles: {data['percentiles_raw']}")
        log(f"  Rounded boundary: {data['rounded_bounds']}")
        log(f"  Bins and counts: {list(zip(data['bins'], data['counts_per_bin']))}")
        log(f"  Fraction within 0.5 m of a boundary: {data['frac_near_boundary']}")

    log("\n========== L2-1 regional medians==========")
    l2_1_median_result = analyze_l2_1_median_bins(
        roi_medians,
        roi_size=ROI_SIZE_L2_1,
        quantiles=[0.25, 0.5, 0.75, 0.9],
        step_1m=1.0,
        step_0_5m=0.5,
    )
    if "error" in l2_1_median_result:
        log(f"  {l2_1_median_result['error']}")
    else:
        log(f"  Region dimensions in pixels: {l2_1_median_result['roi_size_pixels']}×{l2_1_median_result['roi_size_pixels']} pixel")
        log(f"  ROI Number of median samples: {l2_1_median_result['n_roi_medians']}")
        log(f"  Median distribution range [min, max]: {l2_1_median_result['overall_range']}")
        log(f"  Bitwise (25%/50%/75%/90%): {l2_1_median_result['percentile_25_50_75_90']}")
        log("  1 m bins (low, high]")
        for item in l2_1_median_result["frequency_step_1m"]:
            log(f"    {item['interval']}: {item['count']} samples ROI")
        log("  0.5 m bins (low, high]")
        for item in l2_1_median_result["frequency_step_0_5m"][: min(30, len(l2_1_median_result["frequency_step_0_5m"]))]:
            log(f"    {item['interval']}: {item['count']} samples ROI")
        if len(l2_1_median_result["frequency_step_0_5m"]) > 30:
            log(f"    ... Total {len(l2_1_median_result['frequency_step_0_5m'])} Blocks")
        log(f"  Rounded box boundary: {l2_1_median_result['rounded_bounds']}")
        log(f"  Bins and counts: {list(zip(l2_1_median_result['bins'], l2_1_median_result['counts_per_bin']))}")

    log("\n========== Absolute height differences (L1-4)==========")
    diff_result = analyze_diff_bins(diffs, min_upper_first=0.5)
    if diff_result:
        log(f"  Point logarithm: {diff_result['n']}")
        log(f"  Raw percentiles: {diff_result['percentiles_raw']}")
        log(f"  Rounded boundary: {diff_result['rounded_bounds']}")
        log(f"  Bins and counts: {list(zip(diff_result['bins'], diff_result['counts_per_bin']))}")
        log(f"  Percent of the border: {diff_result['frac_near_boundary']}")
    else:
        log("  No valid point to data")

    log("\n========== L1-2 Range of effective thresholds ==========")
    lo_q, hi_q = args.main_quantiles
    if not (0 < lo_q < hi_q < 1):
        raise SystemExit("--main_quantiles To be satisfied 0 < LO < HI < 1")
    l1_2_result = analyze_l1_2_thresholds(
        point_heights,
        m_margin=args.m_margin,
        main_distribution_quantiles=(lo_q, hi_q),
        min_count_each_side=args.min_count_each_side,
        max_imbalance_ratio=3.0,
    )
    if "error" in l1_2_result:
        log(f"  {l1_2_result['error']}")
    else:
        log(f"  Number of points: {l1_2_result['n_points']}")
        log(f"  Overall height range [min, max]: {l1_2_result['overall_height_range']}")
        log("  1 m bins (0, 1], (1, 2], ...")
        for item in l1_2_result["step1_interval_counts"]:
            log(f"    {item['interval']}: {item['count']} Points")
        log(f"  Central quantiles: {l1_2_result['main_distribution_quantiles']}")
        log(f"  Quantile heights: {l1_2_result['main_distribution_percentiles_values']}")
        log(f"  Candidate range [T_min, T_max]: {l1_2_result['main_distribution_candidate_range']}")
        log(f"  Samples falling in that range: {l1_2_result['frac_samples_in_main_range']}")
        log(f"  m_margin: {l1_2_result['m_margin']}")
        log(f"  List of valid integer thresholds: {l1_2_result['valid_T_list']}")
        log(f"  Details of the threshold (Front 10 samples): {l1_2_result['valid_thresholds'][:10]}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.writelines(output_lines)
        log(f"\n Report saved: {args.out}")
    else:
        log("\nUse --out to save the report.")


if __name__ == "__main__":
    main()
