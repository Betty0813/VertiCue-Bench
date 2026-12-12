#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gt_l1_build.py

According to tasks.md Medium L1 4 tasks defined from data/ Down CHM-NAIP Data generation GT And Preview。
- We’ve got a pair of two by a name.（NAIP Prefix = CHM Remove the filename .tif And then you’re just gonna have to underline it. NAIP Date）；NAIP - Yes, sir. CHM Grid (same resolution, same size)）。
- _Other Organiser L1-1/）、previews/、gt_l1_*.jsonl。
- Support --no_title（No, no. RGB/CHM Title）、--n（Limit number of samples）、And one key from each task to generate the command。
"""

from __future__ import annotations

import argparse
import json
import random
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg

from scipy import ndimage

from gt_multi_image import save_multi_rgb_chm_3col

# Uniform previews Output Size (Wide), High），For elimination bbox_inches="tight" The resulting width difference
PREVIEW_TARGET_SIZE = (1755, 761)


def normalize_preview_png(out_path: Path, target_size: Tuple[int, int] = PREVIEW_TARGET_SIZE) -> None:
    """
    Saved preview PNG Normalize to fixed size。
    - If height is consistent but the width is narrower: right and left symmetry padding（- Yes, sir. target Kuan；
    - Other (broader)/Height is different.）：Overall resize Present. target Dimensions。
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

    if h <= th and w <= tw:
        pad_w = tw - w
        pad_h = th - h
        # Shorter width only right white; height not enough symmetrical white
        top = pad_h // 2
        bottom = pad_h - top
        left = 0
        right = pad_w
        img2 = np.pad(img, ((top, bottom), (left, right), (0, 0)), mode="constant", constant_values=1.0)
        if alpha is not None:
            a2 = np.pad(alpha, ((top, bottom), (left, right), (0, 0)), mode="constant", constant_values=1.0)
            out = np.concatenate([img2, a2], axis=-1)
        else:
            out = img2
        mpimg.imsave(out_path, out)
        return

    # resize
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

CHM_NODATA = 65535
# Sample screening: avoid ROI/Labels exceed images or overlaps with each other
EDGE_MARGIN = 28   # Minimum pixels at the edge of the image, ensuring that red circles and letters labels do not exceed the boundary
MIN_POINT_DIST_PX = 30   # Two minimums of the multi-point task, avoid rendering overlaps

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


def _read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} Rule {line_no} It’s not legal. JSON: {e}") from e
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _load_ablation_final_samples(
    script_dir: Path,
    task_name: str,
    gt_filename: str,
    out_gt_path: Path,
    n: Optional[int],
) -> Tuple[List[Dict[str, Any]], Set[int], Set[int]]:
    final_gt_path = script_dir.parent / "data" / "VertiCueBench" / "gt_l1" / task_name / gt_filename
    report_path = script_dir.parent / "data" / "variant_final_match_report.json"
    if not final_gt_path.exists():
        raise FileNotFoundError(f"[ablation] Not found final Task File: {final_gt_path}")
    if not report_path.exists():
        raise FileNotFoundError(f"[ablation] No matching report found: {report_path}")

    final_rows = _read_jsonl_rows(final_gt_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    task_info = (report.get("tasks") or {}).get(task_name)
    if not isinstance(task_info, dict):
        raise KeyError(f"[ablation] Missing tasks in matching reports: {task_name}")
    mappings = task_info.get("mapping_variant_to_final", [])
    matched_final_indices: Set[int] = set()
    matched_variant_indices: Set[int] = set()
    for m in mappings:
        if not isinstance(m, dict):
            continue
        fi = m.get("final_index")
        vi = m.get("variant_index")
        if isinstance(fi, int):
            matched_final_indices.add(fi)
        if isinstance(vi, int):
            matched_variant_indices.add(vi)

    existing_rows = _read_jsonl_rows(out_gt_path)
    existing_ids: Set[str] = set()
    for row in existing_rows:
        sid = row.get("id")
        if sid is not None:
            existing_ids.add(str(sid))

    # You avoid the sample in the same way. mapping All serial numbers that have been found in the（variant_index ∪ final_index）
    # User request: even if final jsonl , and skip all serial numbers in both fields to avoid rename overlaying the risk。
    blocked_indices: Set[int] = set(matched_final_indices) | set(matched_variant_indices)

    selected: List[Dict[str, Any]] = []
    for idx, row in enumerate(final_rows):
        if idx in blocked_indices:
            continue
        sid = str(row.get("id", ""))
        if not sid:
            continue
        if sid in existing_ids:
            continue
        selected.append(row)
        if n is not None and n > 0 and len(selected) >= n:
            break
    return selected, matched_final_indices, matched_variant_indices

# ---------------------------------------------------------------------------
# Data loading and matching discovery (no reading required by filename) files.csv）
# ---------------------------------------------------------------------------

def discover_pairs(root: Path) -> List[Tuple[Path, Path]]:
    """
    We’ve got a deal with the name. CHM/NAIP Match：
      CHM:  zz_xxxxxx_yyyyyyy_YYYY-MM-DD.tif
      NAIP: zz_xxxxxx_yyyyyyy_YYYY-MM-DD_YYYY-MM-DD.tif
    Matching：NAIP Filename Prefix (former) 4 Paragraph) equals CHM Remove the filename .tif Behind stem。
    """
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


# ---------------------------------------------------------------------------
# CHM / NAIP Read and Match（NAIP Resamp to CHM Grid）
# ---------------------------------------------------------------------------

def read_chm_meters(chm_path: Path) -> Tuple[np.ndarray, rasterio.DatasetReader]:
    """Read CHM，Returns the floating point array in the rice unit（NoData Yes. NaN）And already open dataset（Caller Close）。"""
    ds = rasterio.open(chm_path)
    arr = ds.read(1).astype(np.float32)
    chm_m = np.where(arr == CHM_NODATA, np.nan, arr / 100.0)
    return chm_m, ds


def read_naip_warp_to_chm(naip_path: Path, chm_ds: rasterio.DatasetReader) -> Tuple[np.ndarray, np.ndarray]:
    """Will NAIP It’s... RGB and mask - Yes, sir. CHM . The grid and range return. rgb [H,W,3] [0,1]，valid [H,W] 0/1。"""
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


def chm_point_to_naip_pixel(
    col: int, row: int,
    chm_ds: rasterio.DatasetReader,
    naip_ds: rasterio.DatasetReader,
) -> Tuple[int, int]:
    """CHM pixel (col, row) Match to NAIP pixel (nx, ny)。"""
    Tchm = chm_ds.transform
    wx, wy = Tchm * (col + 0.5, row + 0.5)
    Tnaip_inv = ~naip_ds.transform
    nx, ny = Tnaip_inv * (wx, wy)
    nx_i = int(round(nx))
    ny_i = int(round(ny))
    nx_i = max(0, min(nx_i, naip_ds.width - 1))
    ny_i = max(0, min(ny_i, naip_ds.height - 1))
    return (nx_i, ny_i)


# ---------------------------------------------------------------------------
# Preview: After the alignment RGB + CHM + Colour strips，RGB and CHM Same size, no stripes. CHM
# ---------------------------------------------------------------------------

def _chm_display_bounds(chm_m: np.ndarray) -> Tuple[float, float]:
    """Based on Current CHM Display range for valid value calculations vmin, vmax。"""
    valid = np.isfinite(chm_m)
    if not np.any(valid):
        return 0.0, 1.0
    vals = chm_m[valid]
    vmin = float(np.nanpercentile(vals, 1))
    vmax = float(np.nanpercentile(vals, 99))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def _draw_l1_roi_points(
    ax,
    points: Dict[str, Tuple[int, int]],
    roi_radius: float = 8,
    roi_lw: float = 2.5,
) -> None:
    for label, (c, r) in points.items():
        circle = mpatches.Circle((c, r), radius=roi_radius, fill=False, edgecolor="red", linewidth=roi_lw)
        ax.add_patch(circle)
        ax.plot(c, r, "+", color="red", markersize=6, markeredgewidth=1.5)
        ax.text(c, r - roi_radius - 4, label, color="red", fontsize=12, weight="bold", ha="center")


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


def render_preview(
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    points: Dict[str, Tuple[int, int]],
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
    normalize_to_preview_size: bool = True,
) -> Optional[np.ndarray]:
    """
    Draw puzzles: left-hand matching RGB，right CHM + Colour strips；RGB and CHM Pixels are identical in size.。
    points: Label -> (col, row) Yes. CHM Coordinates under the grid。
    chm_preview_roi: Yes. True ♪ Time is on ♪ CHM Draws up ROI；default False（Only RGB Up draw）。
    colorbar_mode:
      - normal: Normal colorbar；
      - blank: colorbar Row White；
      - tick_shift_plus2: Just one. colorbar Number scale total +2m；
      - tick_scale_x1_5: Just one. colorbar Number scale stretches to 1.5 Multiply（*1.5）；
      - tick_scale_x2: Just one. colorbar Number scale stretches to 2 Multiply（*2）。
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
    ax_rgb, ax_chm, ax_cbar = axs

    # Red ROI Circle radius (likes)），Width
    roi_radius = 8
    roi_lw = 2.5

    # RGB（Matching and CHM With grid, direct. (col, row)）
    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")
    _draw_l1_roi_points(ax_rgb, points, roi_radius, roi_lw)

    # CHM
    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")
    if chm_preview_roi:
        _draw_l1_roi_points(ax_chm, points, roi_radius, roi_lw)

    # Colour bar (separate, unchanged) RGB/CHM Display sizes）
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
        # Filter beyond the scope of the display ticks，Promise. previews and legend* Visible tics are identical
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
    if normalize_to_preview_size:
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
            draw_rgb_extra=lambda ax: _draw_l1_roi_points(ax, points, roi_radius, roi_lw),
            draw_chm_extra=(
                (lambda ax: _draw_l1_roi_points(ax, points, roi_radius, roi_lw))
                if chm_preview_roi
                else None
            ),
        )
    return ticks_used


def _save_legend_ablation_samples(
    legend_dirs: Optional[Dict[str, Path]],
    sample_png_name: str,
    preview_path: Path,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    points: Dict[str, Tuple[int, int]],
    no_title: bool,
    cmap: str,
    chm_preview_roi: bool,
    base_ticks: Optional[np.ndarray] = None,
) -> None:
    """
    Write legend Melting samples：
    - legend2: Colour strips white；
    - legend3_1: Temperature Total +2m；
    - legend3_2: Temperature Total *1.5；
    - legend3_3: Temperature Total *2。
    """
    if legend_dirs is None:
        return

    render_preview(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        points,
        legend_dirs["legend2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="blank",
        fixed_ticks=base_ticks,
    )
    render_preview(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        points,
        legend_dirs["legend3_1"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_shift_plus2",
        fixed_ticks=base_ticks,
    )
    render_preview(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        points,
        legend_dirs["legend3_2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x1_5",
        fixed_ticks=base_ticks,
    )
    render_preview(
        chm_path,
        naip_path,
        rgb_aligned,
        chm_m,
        points,
        legend_dirs["legend3_3"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x2",
        fixed_ticks=base_ticks,
    )


def _save_ablation_cmap_samples(
    out_dir: Path,
    sample_png_name: str,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    points: Dict[str, Tuple[int, int]],
    no_title: bool,
    chm_preview_roi: bool,
    enabled: bool = False,
) -> None:
    """Output in Melting mode gray/viridis/turbo Three. cmap Preview puzzles for。"""
    if not enabled:
        return
    for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
        dst_dir = out_dir / folder_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        render_preview(
            chm_path,
            naip_path,
            rgb_aligned,
            chm_m,
            points,
            dst_dir / sample_png_name,
            no_title=no_title,
            cmap=cmap_name,
            chm_preview_roi=chm_preview_roi,
        )


# ---------------------------------------------------------------------------
# Tools: Random sampling points, boundaries in active images/Balanced constraints
# ---------------------------------------------------------------------------

def sample_valid_point(
    chm_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: random.Random,
    margin: int = EDGE_MARGIN,
) -> Optional[Tuple[int, int]]:
    """Random one of the effective and sufficiently remote images (col, row)，Avoid labels beyond images。"""
    H, W = chm_m.shape
    ok = np.isfinite(chm_m) & (valid_mask == 1)
    ok[:margin, :] = False
    ok[-margin:, :] = False
    ok[:, :margin] = False
    ok[:, -margin:] = False
    ys, xs = np.where(ok)
    if len(ys) == 0:
        return None
    i = rng.randint(0, len(ys) - 1)
    return (int(xs[i]), int(ys[i]))


def sample_point_set(
    n: int,
    chm_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: random.Random,
    min_dist_px: int = MIN_POINT_DIST_PX,
    margin: int = EDGE_MARGIN,
) -> Optional[List[Tuple[int, int]]]:
    """Sample n A non-repeating, sufficiently far from the edge and far from each other. >= min_dist_px Point, back [(col,row), ...]。"""
    H, W = chm_m.shape
    ok = np.isfinite(chm_m) & (valid_mask == 1)
    ok[:margin, :] = False
    ok[-margin:, :] = False
    ok[:, :margin] = False
    ok[:, -margin:] = False
    ys, xs = np.where(ok)
    if len(ys) < n:
        return None
    idx = list(range(len(ys)))
    rng.shuffle(idx)
    out = []
    for i in idx:
        if len(out) >= n:
            break
        x, y = int(xs[i]), int(ys[i])
        too_close = False
        for (x0, y0) in out:
            if (x - x0) ** 2 + (y - y0) ** 2 < min_dist_px ** 2:
                too_close = True
                break
        if not too_close:
            out.append((x, y))
    return out if len(out) == n else None


# ---------------------------------------------------------------------------
# L1-1 Single box: a little bit A，High down a zone, balanced options
# ---------------------------------------------------------------------------

# Optional box boundary (m)），To generate options and determinations：0–2m / 2–5m / 5–10m / >10m
BINS_L1_1 = [(0, 2), (2, 5), (5, 10), (10, 999)]
BIN_LABELS = "ABCD"


def _stratified_quotas(n: int, k: int) -> List[int]:
    """Will n Open k Integer quota (former) rem Grandpa. 1），Total and Strict n。For the box/Layer Balance。"""
    if k <= 0:
        return []
    base = n // k
    rem = n % k
    return [base + (1 if i < rem else 0) for i in range(k)]


def _round_robin_by_bin_l1_1(chosen: List[Dict], rng: random.Random) -> List[Dict]:
    """Press GT Boxing, compartments, trunking back-to-back questioning merged to allow counterfactual Check order more evenly across boxes。"""
    queues: List[List[Dict]] = [[] for _ in range(len(BINS_L1_1))]
    gt_to_i = {k: i for i, k in enumerate(BIN_LABELS)}
    stray: List[Dict] = []
    for item in chosen:
        gk = item["rec"].get("gt")
        if gk not in gt_to_i:
            stray.append(item)
            continue
        queues[gt_to_i[gk]].append(item)
    for q in queues:
        rng.shuffle(q)
    out: List[Dict] = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    rng.shuffle(stray)
    out.extend(stray)
    return out


def _round_robin_yes_no_l1_2(chosen: List[Dict], rng: random.Random) -> List[Dict]:
    """Press Yes/No Group back turn queries merged to make counterfactual Try to balance the two categories。"""
    yes_q: List[Dict] = []
    no_q: List[Dict] = []
    other: List[Dict] = []
    for item in chosen:
        g = item["rec"].get("gt") or item["rec"].get("answer_yes_no")
        if g == "Yes":
            yes_q.append(item)
        elif g == "No":
            no_q.append(item)
        else:
            other.append(item)
    rng.shuffle(yes_q)
    rng.shuffle(no_q)
    out: List[Dict] = []
    while yes_q or no_q:
        if yes_q:
            out.append(yes_q.pop(0))
        if no_q:
            out.append(no_q.pop(0))
    rng.shuffle(other)
    out.extend(other)
    return out


def _patch_median_3x3(chm_m: np.ndarray, c: int, r: int) -> float:
    """3×3 patch median（Ignore NaN），Cross-border auto-mute。"""
    H, W = chm_m.shape
    r0, r1 = max(0, r - 1), min(H, r + 2)
    c0, c1 = max(0, c - 1), min(W, c + 2)
    patch = chm_m[r0:r1, c0:c1]
    if patch.size == 0:
        return float("nan")
    return float(np.nanmedian(patch))


def _circle_mask(H: int, W: int, c: int, r: int, radius_px: int) -> np.ndarray:
    yy, xx = np.ogrid[:H, :W]
    return ((xx - c) ** 2 + (yy - r) ** 2) <= float(radius_px ** 2)


def _feather_weight(mask: np.ndarray, feather_radius_px: int) -> np.ndarray:
    """
    ROI feather：The border is 0，Slides inward to 1（cosine Slow）。
    """
    if feather_radius_px <= 0:
        return mask.astype(np.float32)
    m = mask.astype(bool)
    if not np.any(m):
        return np.zeros_like(mask, dtype=np.float32)
    dist_in = ndimage.distance_transform_edt(m).astype(np.float32)
    x = np.clip(dist_in / float(feather_radius_px), 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * x)
    w[~m] = 0.0
    return w.astype(np.float32)


def _bin_range_for_h_l1_1(h: float) -> Tuple[float, float]:
    bidx = _bin_index(h)
    lo, hi = BINS_L1_1[bidx]
    return float(lo), float(hi)


def _patch_median_3x3_fixed_valid(
    chm_m: np.ndarray, baseline_valid: np.ndarray, c: int, r: int
) -> float:
    """
    3×3 patch median（Ignore NaN），And force only statistics baseline_valid==True The portrait.，
    Make sure. baseline / flip / placebo Statistics of the same calibre (without editing) NaN/Boundary changes drifting）。
    """
    H, W = chm_m.shape
    r0, r1 = max(0, r - 1), min(H, r + 2)
    c0, c1 = max(0, c - 1), min(W, c + 2)
    patch = chm_m[r0:r1, c0:c1].astype(np.float32, copy=False)
    v = baseline_valid[r0:r1, c0:c1]
    if patch.size == 0:
        return float("nan")
    masked = np.where(v, patch, np.nan)
    return float(np.nanmedian(masked))


def _candidate_bins_for_range(lo_v: float, hi_v: float, bins: List[Tuple[float, float]]) -> List[int]:
    """
    Give a height range [lo_v, hi_v] Returns the box index pool of possible cells containing certain values in this range with a group of compartments。
    For inter-segmental confluence only.“Anti-Treatment”Medium Cand_global / Cand_roi Calculate。
    """
    if not np.isfinite(lo_v) or not np.isfinite(hi_v):
        return []
    if hi_v < lo_v:
        lo_v, hi_v = hi_v, lo_v
    cands: List[int] = []
    for i, (lo, hi) in enumerate(bins):
        # hi Yes. 999 Organisation +∞，This is the upper limit of the opening area.
        if hi_v <= lo or lo_v >= hi:
            continue
        cands.append(i)
    return cands


def _bin_index(h: float) -> int:
    for i, (lo, hi) in enumerate(BINS_L1_1):
        if lo <= h < hi:
            return i
    return len(BINS_L1_1) - 1


def _order_labels_from_values(vals: Dict[str, float]) -> Optional[List[str]]:
    """Returns tab sequence from height to low; returns if non-limited values exist None。"""
    if not all(np.isfinite(float(v)) for v in vals.values()):
        return None
    return sorted(vals.keys(), key=lambda k: -float(vals[k]))


def _order_labels_from_px(chm_m: np.ndarray, points: Dict[str, Tuple[int, int]]) -> Optional[List[str]]:
    """Press center pixel High to low return tab sequence。"""
    vals = {k: float(chm_m[r, c]) for k, (c, r) in points.items()}
    return _order_labels_from_values(vals)


def _clamp_delta_to_colorbar_common(
    Delta_in: float,
    chm0: np.ndarray,
    w0: np.ndarray,
    roi_valid0: np.ndarray,
    vmin: float,
    vmax: float,
) -> float:
    """Constraints Delta，Make editor after ROI Active image holds [vmin, vmax]。"""
    m = roi_valid0 & (w0 > 1e-6) & np.isfinite(chm0)
    if not np.any(m):
        return 0.0
    ch = chm0[m].astype(np.float32, copy=False)
    ww = w0[m].astype(np.float32, copy=False)
    if Delta_in > 0:
        allow = np.min((float(vmax) - ch) / ww)
        return float(min(Delta_in, allow))
    if Delta_in < 0:
        allow = np.max((float(vmin) - ch) / ww)
        return float(max(Delta_in, allow))
    return 0.0


def build_l1_1(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    m_margin: float = 0.5,
    chm_preview_roi: bool = False,
    ablation: bool = False,
    counterctual: bool = False,
) -> None:
    """L1-1 Single box: point A，CHM(A) Keep away from the border. Balance the samples in the boxes.。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    if ablation and (not counterctual):
        script_dir = Path(__file__).resolve().parent
        preview_dir = out_dir / "previews"
        multi_rgb_dir = out_dir / "multi_image" / "rgb"
        multi_chm_dir = out_dir / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(out_dir, enabled=True)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        gt_path = out_dir / "gt_l1_1.jsonl"
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L1-1", "gt_l1_1.jsonl", gt_path, n
        )
        print(
            f"[L1-1/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                points = {"A": tuple(rec["roi"]["A"])}
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                preview_path = preview_dir / f"{sample_id}.png"
                preview_ticks = render_preview(
                    chm_p,
                    naip_p,
                    rgb_chm,
                    chm_m,
                    points,
                    preview_path,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs,
                    sample_png_name=f"{sample_id}.png",
                    preview_path=preview_path,
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=out_dir,
                    sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=True,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L1-1/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L1-1/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return

    rng = random.Random(seed)
    # counterfactual Unqualified samples are discarded; to ensure that the final sample is sufficient, the sample collection pool is first taken
    oversample_factor_cf = 5 if counterctual and (n is not None and n > 0) else 1
    # Collect candidates in boxes and then balance the sampling
    by_bin: Dict[int, List[Dict]] = {i: [] for i in range(len(BINS_L1_1))}
    total_pairs = len(pairs)
    print(f"[L1-1] Start Scanning {total_pairs} One. CHM/NAIP Match…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        # If specified n And all the boxes have been sampled, and the scan is finished early.
        if n is not None and n > 0:
            _q = _stratified_quotas(n, len(BINS_L1_1))
            target_per = [q * oversample_factor_cf for q in _q]
            if all(len(by_bin[i]) >= target_per[i] for i in range(len(BINS_L1_1))):
                print(f"  L1-1: Quotas are met in each compartment. {target_per}，End scan early.", flush=True)
                break
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L1-1: Scanned {pair_idx + 1}/{total_pairs} Match", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        H, W = chm_ds.height, chm_ds.width
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        # 0313 Inverse shortcut: chip-level filters, colour endpoints cannot be the only locking compartment（Cand_global Include at least 2 One. bin）
        vmin, vmax = _chm_display_bounds(chm_m)
        cand_global = _candidate_bins_for_range(vmin, vmax, BINS_L1_1)
        if len(cand_global) < 2:
            chm_ds.close()
            continue

        for _ in range(80):
            pt = sample_valid_point(chm_m, valid_mask, rng, margin=EDGE_MARGIN)
            if pt is None:
                break
            c, r = pt
            h = float(chm_m[r, c])
            if np.isnan(h):
                continue
            # 0313 Inverse shortcut: Avoidance point A Close to Full Chart Polar（min/max A short cut for anchors）
            R = vmax - vmin
            delta_ext = max(0.10, 0.02 * max(R, 0.0))
            if h <= vmin + delta_ext or h >= vmax - delta_ext:
                continue
            bidx = _bin_index(h)
            lo, hi = BINS_L1_1[bidx]
            if min(h - lo, hi - h) < m_margin:
                continue
            # Construct options: Correct bin + Random interference (same format)）
            options = []
            for i in range(len(BINS_L1_1)):
                a, b = BINS_L1_1[i]
                if b > 100:
                    text = f">{a}m"
                else:
                    text = f"{a}–{b}m"
                options.append({"key": BIN_LABELS[i], "text": text})
            gt_key = BIN_LABELS[bidx]

            rec = {
                "chm_path": str(chm_p.relative_to(data_root)) if data_root in chm_p.parents else str(chm_p),
                "naip_path": str(naip_p.relative_to(data_root)) if data_root in naip_p.parents else str(naip_p),
                "roi": {"A": [c, r]},
                "height_A": round(h, 4),
                "options": options,
                "gt": gt_key,
            }
            by_bin[bidx].append({
                "rec": rec,
                "chm_m": chm_m,
                "rgb_chm": rgb_chm,
                "chm_p": chm_p,
                "naip_p": naip_p,
            })
            break

        chm_ds.close()

    # Balance: Minimum number per box and cut to n（Quotas with residual distribution, so that sum can be specified n）
    desired_total = (n if (n is not None and n > 0) else None)
    # The pool phase is still drawn in a box-balanced manner, but counterfactual We keep more candidates to be able to fill in the next one after the disqualification.
    if desired_total is None:
        min_per_bin_list = [999999] * len(BINS_L1_1)
    else:
        _q = _stratified_quotas(desired_total, len(BINS_L1_1))
        min_per_bin_list = [q * oversample_factor_cf for q in _q]
    chosen: List[Dict] = []
    for i in range(len(BINS_L1_1)):
        rng.shuffle(by_bin[i])
        chosen.extend(by_bin[i][:min_per_bin_list[i]])
    if counterctual:
        chosen = _round_robin_by_bin_l1_1(chosen, rng)
    else:
        rng.shuffle(chosen)
    # baseline Non counterfactual At the same time, the original act is maintained: the final sample is n
    if (not counterctual) and desired_total is not None:
        chosen = chosen[:desired_total]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num_chosen = len(chosen)
    print(f"[L1-1] Candidate collection complete, total {num_chosen} bars;starting writing GT And Preview…", flush=True)

    def _prepare_variant_dirs(root: Path):
        preview_dir = root / "previews"
        multi_rgb_dir = root / "multi_image" / "rgb"
        multi_chm_dir = root / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(root, enabled=ablation)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        return preview_dir, multi_rgb_dir, multi_chm_dir, legend_dirs

    def _nearest_threshold(h: float, thresholds: List[float]) -> float:
        return float(min(thresholds, key=lambda t: abs(h - t)))

    def _edit_chm_l1_1(
        chm_base: np.ndarray,
        A: Tuple[int, int],
        *,
        mode: str,
        rng_local: random.Random,
        vmin: float,
        vmax: float,
        tau: float = 0.15,
        delta_m: float = 0.8,
        roi_radius_px: int = 8,
        feather_radius_px: int = 6,
        max_up_unbounded: float = 0.6,
    ) -> Tuple[np.ndarray, float]:
        """
        L1-1 counterfactual：Right. A Perimeter part feather Edit Height。
        - mode=flip：Must cross the nearest threshold，GT Change
        - mode=placebo：It’s a different height, not a transboundary one.，GT No change
        Back (edited_chm, edited_hA)，hA A caliber 3×3 median（Consistency with document）。
        """
        def _clamp_delta_to_colorbar(
            Delta_in: float, chm0: np.ndarray, w0: np.ndarray, roi_valid0: np.ndarray
        ) -> float:
            # Constraints 1：Edit ROI Internal（w>0 The effective image is not to be exceeded. [vmin,vmax]
            m = roi_valid0 & (w0 > 1e-6) & np.isfinite(chm0)
            if not np.any(m):
                return 0.0
            ch = chm0[m].astype(np.float32, copy=False)
            ww = w0[m].astype(np.float32, copy=False)
            if Delta_in > 0:
                # Delta <= min((vmax - ch)/w)
                allow = np.min((float(vmax) - ch) / ww)
                return float(min(Delta_in, allow))
            if Delta_in < 0:
                # Delta >= max((vmin - ch)/w)  (Negative)
                allow = np.max((float(vmin) - ch) / ww)
                return float(max(Delta_in, allow))
            return 0.0

        c, r = A
        H, W = chm_base.shape
        chm0 = chm_base.astype(np.float32, copy=False)
        baseline_valid = np.isfinite(chm0)
        R = float(vmax - vmin)
        min_visible = float(max(0.5, tau * max(R, 0.0)))  # Constraints 2

        # Fixed ROI Effective geometric caliber (constraint)：roi_valid_mask = roi & isfinite(chm_baseline)）
        # Note: Point Task Statistics are 3×3 median，Same thing. baseline_valid To fix the statistical caliber.。
        for attempt in range(6):
            # Try to increase delta_m / ROI Radius to meet robust verification and visibility
            delta_try = float(delta_m + attempt * 0.3)
            roi_r = int(roi_radius_px + (attempt // 2) * 2)
            feather_r = int(feather_radius_px + (attempt // 3))

            roi = _circle_mask(H, W, c, r, radius_px=roi_r)
            roi_valid = roi & baseline_valid
            w = _feather_weight(roi_valid, feather_radius_px=feather_r)

            h_before = _patch_median_3x3_fixed_valid(chm0, baseline_valid, c, r)
            if not np.isfinite(h_before):
                return chm0.copy(), float("nan")
            b_before = _bin_index(float(h_before))

            if mode == "flip":
                t = _nearest_threshold(float(h_before), [2.0, 5.0, 10.0])
                # I’m going to stay across the border. margin，And you have to see: shift the target. max(delta_try, min_visible)
                offset = float(max(delta_try, min_visible))
                h_target = (t + offset) if (h_before < t) else (t - offset)
                Delta = float(h_target - h_before)
            elif mode == "placebo":
                lo, hi = _bin_range_for_h_l1_1(float(h_before))
                if hi > 900:
                    max_up = float(max_up_unbounded)
                    max_down = float(max(0.0, (h_before - (lo + delta_try))))
                else:
                    max_up = float(max(0.0, (hi - delta_try) - h_before))
                    max_down = float(max(0.0, h_before - (lo + delta_try)))

                # Visible constraints: must be available |Delta| >= min_visible And not cross the border.
                sign = -1.0 if (rng_local.random() < 0.5) else 1.0
                max_safe = max_up if sign > 0 else max_down
                max_safe = float(max(0.0, max_safe))
                if max_safe < min_visible:
                    continue
                # Take a larger safety margin and try to be visible.
                Delta = float(sign * min(max_safe * 0.8, max_safe))
                if abs(Delta) < min_visible:
                    Delta = float(sign * min_visible)
            else:
                raise ValueError(f"unknown mode: {mode}")

            # Constraints 1：Crop before applying Delta，And then you’re gonna stay out of the way and not do anything. clip
            Delta2 = _clamp_delta_to_colorbar(Delta, chm0, w, roi_valid)
            if abs(Delta2) < min_visible:
                # Constraints 2：Change must be visible
                continue

            chm_edit = chm0 + w * float(Delta2)
            h_after = _patch_median_3x3_fixed_valid(chm_edit, baseline_valid, c, r)
            if not np.isfinite(h_after):
                continue
            b_after = _bin_index(float(h_after))

            # Constraints 3：Strong Verify
            if mode == "flip" and b_after == b_before:
                continue
            if mode == "placebo" and b_after != b_before:
                continue

            return chm_edit, float(h_after)

        # Attempt failed: discard the sample (it is up to the caller to decide whether to skip)）
        return chm0.copy(), float("nan")

    def _write_variant(root: Path, variant: str) -> None:
        root.mkdir(parents=True, exist_ok=True)
        preview_dir, multi_rgb_dir, multi_chm_dir, legend_dirs = _prepare_variant_dirs(root)
        gt_path = root / "gt_l1_1.jsonl"

        with open(gt_path, "w", encoding="utf-8") as f_gt:
            for idx, item in enumerate(chosen):
                if (idx + 1) % 20 == 0 or idx == 0 or idx == num_chosen - 1:
                    print(f"  L1-1/{variant}: Write to Sample {idx + 1}/{num_chosen}", flush=True)

                h_img, w_img = item["chm_m"].shape
                out_rec = {
                    "id": f"l1_1_{idx}",
                    "chm_path": _rel(item["chm_p"]),
                    "naip_path": _rel(item["naip_p"]),
                    "image_size": [int(h_img), int(w_img)],
                }
                rec_payload = dict(item["rec"])
                rec_payload.pop("chm_path", None)
                rec_payload.pop("naip_path", None)
                rec_payload.pop("image_size", None)
                out_rec.update(rec_payload)

                points = {"A": tuple(out_rec["roi"]["A"])}
                chm_for_preview = item["chm_m"]

                if variant in {"flip", "placebo"}:
                    chm_for_preview, hA2 = _edit_chm_l1_1(
                        item["chm_m"],
                        points["A"],
                        mode=variant,
                        rng_local=rng,
                        vmin=float(_chm_display_bounds(item["chm_m"])[0]),
                        vmax=float(_chm_display_bounds(item["chm_m"])[1]),
                    )
                    # If you don’t meet flip/placebo Strong verification or visibility/Cross-border restraint, drop the sample (not forcibly modified) gt）
                    if not np.isfinite(hA2):
                        continue
                    out_rec["height_A"] = round(float(hA2), 4)
                    out_rec["gt"] = BIN_LABELS[_bin_index(float(hA2))]

                f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

                preview_path = preview_dir / f"{out_rec['id']}.png"
                preview_ticks = render_preview(
                    item["chm_p"], item["naip_p"],
                    item["rgb_chm"], chm_for_preview,
                    points,
                    preview_path,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{out_rec['id']}.png",
                    multi_chm_path=multi_chm_dir / f"{out_rec['id']}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs,
                    sample_png_name=f"{out_rec['id']}.png",
                    preview_path=preview_path,
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_for_preview,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=root,
                    sample_png_name=f"{out_rec['id']}.png",
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_for_preview,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=ablation,
                )

        print(f"[L1-1/{variant}] Done: Writing {num_chosen} Article -> {gt_path}, previews -> {preview_dir}", flush=True)

    if not counterctual:
        # Keep the act: written directly to out_dir (But the name of the mutant is still called) baseline）
        _write_variant(out_dir, "baseline")
    else:
        # counterfactual Complementary principles：flip/placebo Any Failed, Corresponds baseline/flip/placebo All three sets.
        # So we need to try it on the same sample at the same time. flip + placebo，Only three sets are written when both pass.。

        def _write_counterfactual_triplets(counter_root: Path) -> None:
            baseline_root = counter_root / "baseline"
            flip_root = counter_root / "flip"
            placebo_root = counter_root / "placebo"

            baseline_preview_dir, baseline_multi_rgb_dir, baseline_multi_chm_dir, baseline_legend_dirs = _prepare_variant_dirs(
                baseline_root
            )
            flip_preview_dir, flip_multi_rgb_dir, flip_multi_chm_dir, flip_legend_dirs = _prepare_variant_dirs(
                flip_root
            )
            placebo_preview_dir, placebo_multi_rgb_dir, placebo_multi_chm_dir, placebo_legend_dirs = _prepare_variant_dirs(
                placebo_root
            )

            baseline_gt_path = baseline_root / "gt_l1_1.jsonl"
            flip_gt_path = flip_root / "gt_l1_1.jsonl"
            placebo_gt_path = placebo_root / "gt_l1_1.jsonl"

            # Target: Final writing is sufficient desired_total（If not specified n，And try to fill all the passages in the pool.）
            target_total = desired_total if desired_total is not None else 999999999
            # Box Balance: Press baseline pixel bin Count, quota with residual (sum yes) n）
            bin_quotas: Optional[List[int]] = None
            if desired_total is not None:
                bin_quotas = _stratified_quotas(desired_total, len(BINS_L1_1))
            per_bin_written: Dict[int, int] = {i: 0 for i in range(len(BINS_L1_1))}

            written = 0
            with open(baseline_gt_path, "w", encoding="utf-8") as f_base, open(
                flip_gt_path, "w", encoding="utf-8"
            ) as f_flip, open(placebo_gt_path, "w", encoding="utf-8") as f_placebo:
                for idx, item in enumerate(chosen):
                    if written >= target_total:
                        break
                    h_img, w_img = item["chm_m"].shape
                    out_id = f"l1_1_{written}"
                    out_rec_base = {
                        "id": out_id,
                        "chm_path": _rel(item["chm_p"]),
                        "naip_path": _rel(item["naip_p"]),
                        "image_size": [int(h_img), int(w_img)],
                    }
                    rec_payload = dict(item["rec"])
                    rec_payload.pop("chm_path", None)
                    rec_payload.pop("naip_path", None)
                    rec_payload.pop("image_size", None)
                    out_rec_base.update(rec_payload)

                    points = {"A": tuple(out_rec_base["roi"]["A"])}
                    chm_base = item["chm_m"]
                    vmin, vmax = _chm_display_bounds(chm_base)
                    cA, rA = points["A"]
                    if not (0 <= rA < chm_base.shape[0] and 0 <= cA < chm_base.shape[1]):
                        continue
                    hA_base_px = float(chm_base[rA, cA])
                    if not np.isfinite(hA_base_px):
                        continue
                    b_base_px = _bin_index(hA_base_px)
                    if bin_quotas is not None and per_bin_written.get(b_base_px, 0) >= bin_quotas[b_base_px]:
                        # The... bin We’ve got enough quota. Keep looking for the others. bin
                        continue

                    # flip/placebo Independence RNG，Avoids random symbols from sequential writing
                    rng_flip = random.Random(seed + idx * 2 + 1)
                    rng_placebo = random.Random(seed + idx * 2 + 2)

                    chm_flip, hA_flip = _edit_chm_l1_1(
                        chm_base,
                        points["A"],
                        mode="flip",
                        rng_local=rng_flip,
                        vmin=float(vmin),
                        vmax=float(vmax),
                    )
                    if not np.isfinite(hA_flip):
                        continue
                    # gt/height_A Decision ROI Coordinate image element (additional requirements) 2）
                    hA_flip_px = float(chm_flip[rA, cA])
                    if not np.isfinite(hA_flip_px):
                        continue
                    b_flip_px = _bin_index(hA_flip_px)
                    # flip：Request gt Flip Box (by Element Altitude)）
                    if b_flip_px == b_base_px:
                        continue

                    chm_placebo, hA_placebo = _edit_chm_l1_1(
                        chm_base,
                        points["A"],
                        mode="placebo",
                        rng_local=rng_placebo,
                        vmin=float(vmin),
                        vmax=float(vmax),
                    )
                    if not np.isfinite(hA_placebo):
                        continue
                    hA_placebo_px = float(chm_placebo[rA, cA])
                    if not np.isfinite(hA_placebo_px):
                        continue
                    b_placebo_px = _bin_index(hA_placebo_px)
                    # placebo：Request gt Do not flip boxes (by size)）
                    if b_placebo_px != b_base_px:
                        continue

                    # Three by: GT
                    out_rec_base["height_A"] = round(float(hA_base_px), 4)
                    out_rec_base["gt"] = BIN_LABELS[b_base_px]
                    f_base.write(json.dumps(out_rec_base, ensure_ascii=False) + "\n")

                    out_rec_flip = dict(out_rec_base)
                    out_rec_flip["height_A"] = round(float(hA_flip_px), 4)
                    out_rec_flip["gt"] = BIN_LABELS[b_flip_px]
                    f_flip.write(json.dumps(out_rec_flip, ensure_ascii=False) + "\n")

                    out_rec_placebo = dict(out_rec_base)
                    out_rec_placebo["height_A"] = round(float(hA_placebo_px), 4)
                    out_rec_placebo["gt"] = BIN_LABELS[b_placebo_px]
                    f_placebo.write(json.dumps(out_rec_placebo, ensure_ascii=False) + "\n")

                    # Three sets. previews：Use your own set. chm_m With Directory
                    preview_path_base = baseline_preview_dir / f"{out_id}.png"
                    preview_ticks_base = render_preview(
                        item["chm_p"],
                        item["naip_p"],
                        item["rgb_chm"],
                        chm_base,
                        points,
                        preview_path_base,
                        no_title=no_title,
                        cmap=cmap,
                        chm_preview_roi=chm_preview_roi,
                        multi_rgb_path=baseline_multi_rgb_dir / f"{out_id}.png",
                        multi_chm_path=baseline_multi_chm_dir / f"{out_id}.png",
                    )
                    _save_legend_ablation_samples(
                        legend_dirs=baseline_legend_dirs,
                        sample_png_name=f"{out_id}.png",
                        preview_path=preview_path_base,
                        chm_path=item["chm_p"],
                        naip_path=item["naip_p"],
                        rgb_aligned=item["rgb_chm"],
                        chm_m=chm_base,
                        points=points,
                        no_title=no_title,
                        cmap=cmap,
                        chm_preview_roi=chm_preview_roi,
                        base_ticks=preview_ticks_base,
                    )
                    _save_ablation_cmap_samples(
                        out_dir=baseline_root,
                        sample_png_name=f"{out_id}.png",
                        chm_path=item["chm_p"],
                        naip_path=item["naip_p"],
                        rgb_aligned=item["rgb_chm"],
                        chm_m=chm_base,
                        points=points,
                        no_title=no_title,
                        chm_preview_roi=chm_preview_roi,
                        enabled=ablation,
                    )

                    preview_path_flip = flip_preview_dir / f"{out_id}.png"
                    preview_ticks_flip = render_preview(
                        item["chm_p"],
                        item["naip_p"],
                        item["rgb_chm"],
                        chm_flip,
                        points,
                        preview_path_flip,
                        no_title=no_title,
                        cmap=cmap,
                        chm_preview_roi=chm_preview_roi,
                        multi_rgb_path=flip_multi_rgb_dir / f"{out_id}.png",
                        multi_chm_path=flip_multi_chm_dir / f"{out_id}.png",
                    )
                    _save_legend_ablation_samples(
                        legend_dirs=flip_legend_dirs,
                        sample_png_name=f"{out_id}.png",
                        preview_path=preview_path_flip,
                        chm_path=item["chm_p"],
                        naip_path=item["naip_p"],
                        rgb_aligned=item["rgb_chm"],
                        chm_m=chm_flip,
                        points=points,
                        no_title=no_title,
                        cmap=cmap,
                        chm_preview_roi=chm_preview_roi,
                        base_ticks=preview_ticks_flip,
                    )
                    _save_ablation_cmap_samples(
                        out_dir=flip_root,
                        sample_png_name=f"{out_id}.png",
                        chm_path=item["chm_p"],
                        naip_path=item["naip_p"],
                        rgb_aligned=item["rgb_chm"],
                        chm_m=chm_flip,
                        points=points,
                        no_title=no_title,
                        chm_preview_roi=chm_preview_roi,
                        enabled=ablation,
                    )

                    preview_path_placebo = placebo_preview_dir / f"{out_id}.png"
                    preview_ticks_placebo = render_preview(
                        item["chm_p"],
                        item["naip_p"],
                        item["rgb_chm"],
                        chm_placebo,
                        points,
                        preview_path_placebo,
                        no_title=no_title,
                        cmap=cmap,
                        chm_preview_roi=chm_preview_roi,
                        multi_rgb_path=placebo_multi_rgb_dir / f"{out_id}.png",
                        multi_chm_path=placebo_multi_chm_dir / f"{out_id}.png",
                    )
                    _save_legend_ablation_samples(
                        legend_dirs=placebo_legend_dirs,
                        sample_png_name=f"{out_id}.png",
                        preview_path=preview_path_placebo,
                        chm_path=item["chm_p"],
                        naip_path=item["naip_p"],
                        rgb_aligned=item["rgb_chm"],
                        chm_m=chm_placebo,
                        points=points,
                        no_title=no_title,
                        cmap=cmap,
                        chm_preview_roi=chm_preview_roi,
                        base_ticks=preview_ticks_placebo,
                    )
                    _save_ablation_cmap_samples(
                        out_dir=placebo_root,
                        sample_png_name=f"{out_id}.png",
                        chm_path=item["chm_p"],
                        naip_path=item["naip_p"],
                        rgb_aligned=item["rgb_chm"],
                        chm_m=chm_placebo,
                        points=points,
                        no_title=no_title,
                        chm_preview_roi=chm_preview_roi,
                        enabled=ablation,
                    )

                    written += 1
                    per_bin_written[b_base_px] = per_bin_written.get(b_base_px, 0) + 1
                    if (written % 20) == 0:
                        print(f"  counterfactual：Passed {written} Article", flush=True)

            print(
                f"[L1-1/counterfactual] Achieved: by {written}/{num_chosen} Article -> {counter_root}",
                flush=True,
            )

        # out_dir I’ve got a semantic here. L1-1 _Other Organiser；counterfactual Subdirectorate name as agreed baseline/flip/placebo
        _write_counterfactual_triplets(out_dir)


# ---------------------------------------------------------------------------
# L1-2 Single point threshold: point A，Is it? > T，Positive and negative balance
# ---------------------------------------------------------------------------

def build_l1_2(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    m_margin: float = 0.5,
    chm_preview_roi: bool = False,
    ablation: bool = False,
    counterctual: bool = False,
) -> None:
    """L1-2 Single point threshold：|CHM(A)-T|>=m_margin，Positive and negative balance。T Randomly available for each sample。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    if ablation and (not counterctual):
        script_dir = Path(__file__).resolve().parent
        preview_dir = out_dir / "previews"
        multi_rgb_dir = out_dir / "multi_image" / "rgb"
        multi_chm_dir = out_dir / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(out_dir, enabled=True)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        gt_path = out_dir / "gt_l1_2.jsonl"
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L1-2", "gt_l1_2.jsonl", gt_path, n
        )
        print(
            f"[L1-2/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                points = {"A": tuple(rec["roi"]["A"])}
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                preview_path = preview_dir / f"{sample_id}.png"
                preview_ticks = render_preview(
                    chm_p, naip_p, rgb_chm, chm_m, points, preview_path,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs,
                    sample_png_name=f"{sample_id}.png",
                    preview_path=preview_path,
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=out_dir,
                    sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=True,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L1-2/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L1-2/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return
    desired_total = (n if (n is not None and n > 0) else None)
    # counterfactual Unqualified samples are discarded; to ensure that the final sample is sufficient, the sample collection pool is first taken
    oversample_factor_cf = 5 if counterctual and desired_total is not None else 1

    if not counterctual:
        preview_dir = out_dir / "previews"
        multi_rgb_dir = out_dir / "multi_image" / "rgb"
        multi_chm_dir = out_dir / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        gt_path = out_dir / "gt_l1_2.jsonl"

    rng = random.Random(seed)
    yes_list: List[Dict] = []
    no_list: List[Dict] = []
    total_pairs = len(pairs)
    print(f"[L1-2] Start Scanning {total_pairs} One. CHM/NAIP Match…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        # If specified n And the samples are collected in sufficient quantities, and the scan is finished earlier (Yes)/No Quotas：ceil and floor）
        if desired_total is not None:
            target_yes_pool = max(1, (desired_total + 1) // 2) * oversample_factor_cf
            target_no_pool = max(1, desired_total // 2) * oversample_factor_cf
            if len(yes_list) >= target_yes_pool and len(no_list) >= target_no_pool:
                print(
                    f"  L1-2: Yes/No At least one candidate. {target_yes_pool}/{target_no_pool} Bar, finish the scan early.",
                    flush=True,
                )
                break
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L1-2: Scanned {pair_idx + 1}/{total_pairs} Match", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)
        # 0313 Anti-shortcut: threshold T ♪ To fall ♪ [0,14] And the color bars [vmin,vmax] To avoid asking questions outside the colour strip. T
        vmin, vmax = _chm_display_bounds(chm_m)
        T_lo = max(0, int(math.floor(vmin)))
        T_hi = min(14, int(math.ceil(vmax)))
        if T_hi < T_lo:
            chm_ds.close()
            continue

        for _ in range(80):
            pt = sample_valid_point(chm_m, valid_mask, rng, margin=EDGE_MARGIN)
            if pt is None:
                break
            c, r = pt
            h = float(chm_m[r, c])
            if np.isnan(h):
                continue
            # Random threshold T（Integer meters），Yes. [0,14]∩[vmin,vmax] Inline random selection to make the answer clear and within colour strip
            T = rng.randint(T_lo, T_hi)
            if abs(h - T) < m_margin:
                continue
            above = h > T
            rec = {
                "chm_path": "",
                "naip_path": "",
                "roi": {"A": [c, r]},
                "height_A": round(h, 4),
                "threshold_T": T,
                "answer_yes_no": "Yes" if above else "No",
                "gt": "Yes" if above else "No",
            }
            pack = {"rec": rec, "chm_m": chm_m, "rgb_chm": rgb_chm, "chm_p": chm_p, "naip_p": naip_p}
            if above:
                yes_list.append(pack)
            else:
                no_list.append(pack)
            break
        chm_ds.close()

    # Balance: Yes/No Every one. ceil(n/2) and floor(n/2)；counterfactual Down with L1-1 Unanimously sampled candidate pool（oversample_factor_cf），
    # ♪ To flip/placebo After a lot of dumping, we can still get the target. n And keep it that way./No quota。
    rng.shuffle(yes_list)
    rng.shuffle(no_list)
    chosen = []
    if desired_total is None:
        n_pair = min(len(yes_list), len(no_list))
        for i in range(n_pair):
            chosen.append(yes_list[i])
            chosen.append(no_list[i])
    else:
        if counterctual:
            ny = max(1, (desired_total + 1) // 2) * oversample_factor_cf
            nn = max(1, desired_total // 2) * oversample_factor_cf
        else:
            ny = (desired_total + 1) // 2
            nn = desired_total // 2
        for i in range(min(ny, len(yes_list))):
            chosen.append(yes_list[i])
        for i in range(min(nn, len(no_list))):
            chosen.append(no_list[i])
    if counterctual:
        chosen = _round_robin_yes_no_l1_2(chosen, rng)
    else:
        rng.shuffle(chosen)
    if (not counterctual) and desired_total is not None:
        chosen = chosen[:desired_total]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num_chosen = len(chosen)
    print(f"[L1-2] Candidate collection complete, total {num_chosen} bars;starting writing GT And Preview…", flush=True)
    if not counterctual:
        with open(gt_path, "w", encoding="utf-8") as f_gt:
            for idx, item in enumerate(chosen):
                if (idx + 1) % 20 == 0 or idx == 0 or idx == num_chosen - 1:
                    print(f"  L1-2: Write to Sample {idx + 1}/{num_chosen}", flush=True)
                h_img, w_img = item["chm_m"].shape
                out_rec = {
                    "id": f"l1_2_{idx}",
                    "chm_path": _rel(item["chm_p"]),
                    "naip_path": _rel(item["naip_p"]),
                    "image_size": [int(h_img), int(w_img)],
                }
                rec_payload = dict(item["rec"])
                rec_payload.pop("chm_path", None)
                rec_payload.pop("naip_path", None)
                rec_payload.pop("image_size", None)
                out_rec.update(rec_payload)
                f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                preview_path = preview_dir / f"{out_rec['id']}.png"
                points = {"A": tuple(out_rec["roi"]["A"])}
                preview_ticks = render_preview(
                    item["chm_p"],
                    item["naip_p"],
                    item["rgb_chm"],
                    item["chm_m"],
                    points,
                    preview_path,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{out_rec['id']}.png",
                    multi_chm_path=multi_chm_dir / f"{out_rec['id']}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs,
                    sample_png_name=f"{out_rec['id']}.png",
                    preview_path=preview_path,
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=item["chm_m"],
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=out_dir,
                    sample_png_name=f"{out_rec['id']}.png",
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=item["chm_m"],
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=ablation,
                )
        print(f"[L1-2] Done: Writing {num_chosen} Article -> {gt_path}, previews -> {preview_dir}", flush=True)
        return

    # ---------------- counterfactual for L1-2 ----------------
    def _prepare_variant_dirs(root: Path):
        preview_dir = root / "previews"
        multi_rgb_dir = root / "multi_image" / "rgb"
        multi_chm_dir = root / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(root, enabled=ablation)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        return preview_dir, multi_rgb_dir, multi_chm_dir, legend_dirs

    def _edit_chm_l1_2(
        chm_base: np.ndarray,
        A: Tuple[int, int],
        *,
        T: float,
        mode: str,
        rng_local: random.Random,
        vmin: float,
        vmax: float,
        tau: float = 0.15,
        delta_m: float = 0.8,
        roi_radius_px: int = 8,
        feather_radius_px: int = 6,
    ) -> Tuple[np.ndarray, float]:
        """
        L1-2 counterfactual（Follow L1-1 Additional constraints）：
        - edit/Force Validation Use 3×3 median Calculator
        - Back (edited_chm, hA_after_median)；Failed to return (base_copy, nan)
        """
        def _clamp_delta_to_colorbar(
            Delta_in: float, chm0: np.ndarray, w0: np.ndarray, roi_valid0: np.ndarray
        ) -> float:
            m = roi_valid0 & (w0 > 1e-6) & np.isfinite(chm0)
            if not np.any(m):
                return 0.0
            ch = chm0[m].astype(np.float32, copy=False)
            ww = w0[m].astype(np.float32, copy=False)
            if Delta_in > 0:
                allow = np.min((float(vmax) - ch) / ww)
                return float(min(Delta_in, allow))
            if Delta_in < 0:
                allow = np.max((float(vmin) - ch) / ww)
                return float(max(Delta_in, allow))
            return 0.0

        c, r = A
        H, W = chm_base.shape
        chm0 = chm_base.astype(np.float32, copy=False)
        baseline_valid = np.isfinite(chm0)
        R = float(vmax - vmin)
        min_visible = float(max(0.5, tau * max(R, 0.0)))

        for attempt in range(6):
            delta_try = float(delta_m + attempt * 0.3)
            roi_r = int(roi_radius_px + (attempt // 2) * 2)
            feather_r = int(feather_radius_px + (attempt // 3))

            roi = _circle_mask(H, W, c, r, radius_px=roi_r)
            roi_valid = roi & baseline_valid
            w = _feather_weight(roi_valid, feather_radius_px=feather_r)

            h_before = _patch_median_3x3_fixed_valid(chm0, baseline_valid, c, r)
            if not np.isfinite(h_before):
                return chm0.copy(), float("nan")
            side_before = bool(h_before > T)

            if mode == "flip":
                offset = float(max(delta_try, min_visible))
                h_target = (T - offset) if side_before else (T + offset)
                Delta = float(h_target - h_before)
            elif mode == "placebo":
                # Remains at the same side of the threshold and at least off the threshold delta_try；And it’s for visibility.
                if side_before:
                    max_down = float(max(0.0, h_before - (T + delta_try)))
                    if max_down < min_visible:
                        continue
                    Delta = -float(min(max_down * 0.8, max_down))
                    if abs(Delta) < min_visible:
                        Delta = -float(min_visible)
                else:
                    max_up = float(max(0.0, (T - delta_try) - h_before))
                    if max_up < min_visible:
                        continue
                    Delta = float(min(max_up * 0.8, max_up))
                    if abs(Delta) < min_visible:
                        Delta = float(min_visible)
            else:
                raise ValueError(f"unknown mode: {mode}")

            Delta2 = _clamp_delta_to_colorbar(Delta, chm0, w, roi_valid)
            if abs(Delta2) < min_visible:
                continue

            chm_edit = chm0 + w * float(Delta2)
            h_after = _patch_median_3x3_fixed_valid(chm_edit, baseline_valid, c, r)
            if not np.isfinite(h_after):
                continue
            side_after = bool(h_after > T)

            if mode == "flip" and (side_after == side_before):
                continue
            if mode == "placebo" and (side_after != side_before):
                continue

            return chm_edit, float(h_after)

        return chm0.copy(), float("nan")

    def _write_counterfactual_triplets(counter_root: Path) -> None:
        baseline_root = counter_root / "baseline"
        flip_root = counter_root / "flip"
        placebo_root = counter_root / "placebo"

        baseline_preview_dir, baseline_multi_rgb_dir, baseline_multi_chm_dir, baseline_legend_dirs = _prepare_variant_dirs(
            baseline_root
        )
        flip_preview_dir, flip_multi_rgb_dir, flip_multi_chm_dir, flip_legend_dirs = _prepare_variant_dirs(
            flip_root
        )
        placebo_preview_dir, placebo_multi_rgb_dir, placebo_multi_chm_dir, placebo_legend_dirs = _prepare_variant_dirs(
            placebo_root
        )

        baseline_gt_path = baseline_root / "gt_l1_2.jsonl"
        flip_gt_path = flip_root / "gt_l1_2.jsonl"
        placebo_gt_path = placebo_root / "gt_l1_2.jsonl"

        target_total = desired_total if desired_total is not None else 999999999
        if desired_total is not None:
            target_yes_quota = (target_total + 1) // 2
            target_no_quota = target_total // 2
        else:
            target_yes_quota = target_no_quota = 999999999
        written_yes = 0
        written_no = 0
        written = 0

        with open(baseline_gt_path, "w", encoding="utf-8") as f_base, open(
            flip_gt_path, "w", encoding="utf-8"
        ) as f_flip, open(placebo_gt_path, "w", encoding="utf-8") as f_placebo:
            for idx, item in enumerate(chosen):
                if written >= target_total:
                    break
                h_img, w_img = item["chm_m"].shape
                # threshold_T Fixed from baseline record
                T = float(item["rec"].get("threshold_T"))
                points = {"A": tuple(item["rec"]["roi"]["A"])}
                cA, rA = points["A"]
                chm_base = item["chm_m"]
                if not (0 <= rA < chm_base.shape[0] and 0 <= cA < chm_base.shape[1]):
                    continue
                hA_base_px = float(chm_base[rA, cA])
                if not np.isfinite(hA_base_px):
                    continue
                above_base_px = bool(hA_base_px > T)
                if desired_total is not None:
                    if above_base_px and written_yes >= target_yes_quota:
                        continue
                    if (not above_base_px) and written_no >= target_no_quota:
                        continue

                vmin, vmax = _chm_display_bounds(chm_base)
                rng_flip = random.Random(seed + idx * 2 + 1)
                rng_placebo = random.Random(seed + idx * 2 + 2)

                chm_flip, hA_flip_med = _edit_chm_l1_2(
                    chm_base,
                    points["A"],
                    T=T,
                    mode="flip",
                    rng_local=rng_flip,
                    vmin=float(vmin),
                    vmax=float(vmax),
                )
                if not np.isfinite(hA_flip_med):
                    continue
                hA_flip_px = float(chm_flip[rA, cA])
                if not np.isfinite(hA_flip_px):
                    continue
                above_flip_px = bool(hA_flip_px > T)
                if above_flip_px == above_base_px:
                    continue

                chm_placebo, hA_placebo_med = _edit_chm_l1_2(
                    chm_base,
                    points["A"],
                    T=T,
                    mode="placebo",
                    rng_local=rng_placebo,
                    vmin=float(vmin),
                    vmax=float(vmax),
                )
                if not np.isfinite(hA_placebo_med):
                    continue
                hA_placebo_px = float(chm_placebo[rA, cA])
                if not np.isfinite(hA_placebo_px):
                    continue
                above_placebo_px = bool(hA_placebo_px > T)
                if above_placebo_px != above_base_px:
                    continue

                out_id = f"l1_2_{written}"
                out_rec_base = {
                    "id": out_id,
                    "chm_path": _rel(item["chm_p"]),
                    "naip_path": _rel(item["naip_p"]),
                    "image_size": [int(h_img), int(w_img)],
                }
                rec_payload = dict(item["rec"])
                rec_payload.pop("chm_path", None)
                rec_payload.pop("naip_path", None)
                rec_payload.pop("image_size", None)
                out_rec_base.update(rec_payload)
                out_rec_base["height_A"] = round(float(hA_base_px), 4)
                out_rec_base["answer_yes_no"] = "Yes" if above_base_px else "No"
                out_rec_base["gt"] = out_rec_base["answer_yes_no"]

                out_rec_flip = dict(out_rec_base)
                out_rec_flip["height_A"] = round(float(hA_flip_px), 4)
                out_rec_flip["answer_yes_no"] = "Yes" if above_flip_px else "No"
                out_rec_flip["gt"] = out_rec_flip["answer_yes_no"]

                out_rec_placebo = dict(out_rec_base)
                out_rec_placebo["height_A"] = round(float(hA_placebo_px), 4)
                out_rec_placebo["answer_yes_no"] = "Yes" if above_placebo_px else "No"
                out_rec_placebo["gt"] = out_rec_placebo["answer_yes_no"]

                f_base.write(json.dumps(out_rec_base, ensure_ascii=False) + "\n")
                f_flip.write(json.dumps(out_rec_flip, ensure_ascii=False) + "\n")
                f_placebo.write(json.dumps(out_rec_placebo, ensure_ascii=False) + "\n")

                # baseline previews
                preview_path_base = baseline_preview_dir / f"{out_id}.png"
                preview_ticks_base = render_preview(
                    item["chm_p"],
                    item["naip_p"],
                    item["rgb_chm"],
                    chm_base,
                    points,
                    preview_path_base,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=baseline_multi_rgb_dir / f"{out_id}.png",
                    multi_chm_path=baseline_multi_chm_dir / f"{out_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=baseline_legend_dirs,
                    sample_png_name=f"{out_id}.png",
                    preview_path=preview_path_base,
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_base,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks_base,
                )
                _save_ablation_cmap_samples(
                    out_dir=baseline_root,
                    sample_png_name=f"{out_id}.png",
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_base,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=ablation,
                )

                # flip previews
                preview_path_flip = flip_preview_dir / f"{out_id}.png"
                preview_ticks_flip = render_preview(
                    item["chm_p"],
                    item["naip_p"],
                    item["rgb_chm"],
                    chm_flip,
                    points,
                    preview_path_flip,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=flip_multi_rgb_dir / f"{out_id}.png",
                    multi_chm_path=flip_multi_chm_dir / f"{out_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=flip_legend_dirs,
                    sample_png_name=f"{out_id}.png",
                    preview_path=preview_path_flip,
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_flip,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks_flip,
                )
                _save_ablation_cmap_samples(
                    out_dir=flip_root,
                    sample_png_name=f"{out_id}.png",
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_flip,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=ablation,
                )

                # placebo previews
                preview_path_placebo = placebo_preview_dir / f"{out_id}.png"
                preview_ticks_placebo = render_preview(
                    item["chm_p"],
                    item["naip_p"],
                    item["rgb_chm"],
                    chm_placebo,
                    points,
                    preview_path_placebo,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=placebo_multi_rgb_dir / f"{out_id}.png",
                    multi_chm_path=placebo_multi_chm_dir / f"{out_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=placebo_legend_dirs,
                    sample_png_name=f"{out_id}.png",
                    preview_path=preview_path_placebo,
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_placebo,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks_placebo,
                )
                _save_ablation_cmap_samples(
                    out_dir=placebo_root,
                    sample_png_name=f"{out_id}.png",
                    chm_path=item["chm_p"],
                    naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"],
                    chm_m=chm_placebo,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=ablation,
                )

                written += 1
                if above_base_px:
                    written_yes += 1
                else:
                    written_no += 1
                if (written % 20) == 0:
                    print(f"  L1-2/counterfactual：Passed {written} Article", flush=True)

        print(
            f"[L1-2/counterfactual] Achieved: by {written}/{num_chosen} Article -> {counter_root}",
            flush=True,
        )

    _write_counterfactual_triplets(out_dir)


# ---------------------------------------------------------------------------
# L1-3 Sort Four Points：A,B,C,D Strictly single, right order.
# ---------------------------------------------------------------------------

def build_l1_3(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    delta_margin: float = 0.5,
    min_dist_px: int = MIN_POINT_DIST_PX,
    chm_preview_roi: bool = False,
    ablation: bool = False,
    counterctual: bool = False,
) -> None:
    """L1-3 Sort of four points: four points. CHM Strictly single, in order of height to low。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    desired_total = (n if (n is not None and n > 0) else None)
    oversample_factor_cf = 5 if counterctual and desired_total is not None else 1
    if ablation and (not counterctual):
        script_dir = Path(__file__).resolve().parent
        preview_dir = out_dir / "previews"
        multi_rgb_dir = out_dir / "multi_image" / "rgb"
        multi_chm_dir = out_dir / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(out_dir, enabled=True)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        gt_path = out_dir / "gt_l1_3.jsonl"
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L1-3", "gt_l1_3.jsonl", gt_path, n
        )
        print(
            f"[L1-3/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                points = {k: tuple(v) for k, v in rec["roi"].items()}
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                preview_path = preview_dir / f"{sample_id}.png"
                preview_ticks = render_preview(
                    chm_p, naip_p, rgb_chm, chm_m, points, preview_path,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs,
                    sample_png_name=f"{sample_id}.png",
                    preview_path=preview_path,
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=out_dir,
                    sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=True,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L1-3/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L1-3/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return
    rng = random.Random(seed)
    candidates: List[Dict[str, Any]] = []
    total_pairs = len(pairs)
    print(f"[L1-3] Start Scanning {total_pairs} One. CHM/NAIP Matching (target sample number): {n or 'No limit.'}）…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L1-3: Scanned {pair_idx + 1}/{total_pairs} Match", flush=True)
        if desired_total is not None and len(candidates) >= desired_total * oversample_factor_cf:
            break
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        pts = sample_point_set(4, chm_m, valid_mask, rng, min_dist_px=min_dist_px)
        if pts is None:
            chm_ds.close()
            continue
        heights = [float(chm_m[r, c]) for c, r in pts]
        if any(np.isnan(h) for h in heights):
            chm_ds.close()
            continue
        # Sort: High to Low
        order = sorted(range(4), key=lambda i: -heights[i])
        for i in range(3):
            if heights[order[i]] - heights[order[i + 1]] < delta_margin:
                break
        else:
            def _rel(p: Path) -> str:
                try:
                    return str(p.relative_to(data_root))
                except ValueError:
                    return str(p)
            labels = ["A", "B", "C", "D"]
            roi = {labels[i]: list(pts[i]) for i in range(4)}
            order_labels = [labels[order[i]] for i in range(4)]
            rec = {"roi": roi, "correct_order_high_to_low": order_labels, "gt": ",".join(order_labels)}
            candidates.append({
                "rec": rec,
                "chm_m": chm_m,
                "rgb_chm": rgb_chm,
                "chm_p": chm_p,
                "naip_p": naip_p,
            })
        chm_ds.close()

    if desired_total is None:
        chosen = list(candidates)
    else:
        chosen = candidates[: desired_total * oversample_factor_cf if counterctual else desired_total]
    rng.shuffle(chosen)
    if (not counterctual) and desired_total is not None:
        chosen = chosen[:desired_total]
    num_chosen = len(chosen)
    print(f"[L1-3] Candidate collection complete, total {num_chosen} bars;starting writing GT And Preview…", flush=True)

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    def _prepare_variant_dirs(root: Path):
        preview_dir = root / "previews"
        multi_rgb_dir = root / "multi_image" / "rgb"
        multi_chm_dir = root / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(root, enabled=ablation)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        return preview_dir, multi_rgb_dir, multi_chm_dir, legend_dirs

    def _edit_chm_l1_3(
        chm_base: np.ndarray,
        points: Dict[str, Tuple[int, int]],
        *,
        mode: str,
        rng_local: random.Random,
        vmin: float,
        vmax: float,
        tau: float = 0.15,
        delta_m: float = 0.8,
        roi_radius_px: int = 8,
        feather_radius_px: int = 6,
    ) -> Tuple[np.ndarray, Optional[List[str]]]:
        H, W = chm_base.shape
        chm0 = chm_base.astype(np.float32, copy=False)
        baseline_valid = np.isfinite(chm0)
        min_visible = float(max(0.5, tau * max(vmax - vmin, 0.0)))
        labels = ["A", "B", "C", "D"]
        order_before_px = _order_labels_from_px(chm0, points)
        if order_before_px is None:
            return chm0.copy(), None

        for attempt in range(8):
            delta_try = float(delta_m + attempt * 0.3)
            roi_r = int(roi_radius_px + (attempt // 2) * 2)
            feather_r = int(feather_radius_px + (attempt // 3))
            h_med = {
                k: _patch_median_3x3_fixed_valid(chm0, baseline_valid, points[k][0], points[k][1])
                for k in labels
            }
            order_before = _order_labels_from_values(h_med)
            if order_before is None:
                return chm0.copy(), None

            candidates_delta: List[Tuple[str, float]] = []
            if mode == "flip":
                gaps = []
                for i in range(3):
                    x, y = order_before[i], order_before[i + 1]
                    gaps.append((float(h_med[x] - h_med[y]), x, y))
                gaps.sort(key=lambda t: t[0])
                _, x, y = gaps[0]
                off = float(max(delta_try, min_visible))
                candidates_delta.append((x, float((h_med[y] - off) - h_med[x])))
                candidates_delta.append((y, float((h_med[x] + off) - h_med[y])))
            elif mode == "placebo":
                rank = {k: i for i, k in enumerate(order_before)}
                for k in labels:
                    i = rank[k]
                    hk = float(h_med[k])
                    max_up = float("inf") if i == 0 else float(h_med[order_before[i - 1]] - delta_try - hk)
                    max_down = float("inf") if i == 3 else float(hk - (h_med[order_before[i + 1]] + delta_try))
                    if max_up >= min_visible:
                        candidates_delta.append((k, float(min(max_up * 0.8, max_up))))
                    if max_down >= min_visible:
                        candidates_delta.append((k, -float(min(max_down * 0.8, max_down))))
            else:
                raise ValueError(f"unknown mode: {mode}")

            rng_local.shuffle(candidates_delta)
            candidates_delta.sort(key=lambda t: abs(t[1]))
            for k, Delta in candidates_delta:
                c, r = points[k]
                roi = _circle_mask(H, W, c, r, radius_px=roi_r)
                roi_valid = roi & baseline_valid
                w = _feather_weight(roi_valid, feather_radius_px=feather_r)
                Delta2 = _clamp_delta_to_colorbar_common(Delta, chm0, w, roi_valid, vmin, vmax)
                if abs(Delta2) < min_visible:
                    continue
                chm_edit = chm0 + w * float(Delta2)
                order_after_px = _order_labels_from_px(chm_edit, points)
                if order_after_px is None:
                    continue
                if mode == "flip" and order_after_px != order_before_px:
                    return chm_edit, order_after_px
                if mode == "placebo" and order_after_px == order_before_px:
                    return chm_edit, order_after_px
        return chm0.copy(), None

    if not counterctual:
        preview_dir, multi_rgb_dir, multi_chm_dir, legend_dirs = _prepare_variant_dirs(out_dir)
        gt_path = out_dir / "gt_l1_3.jsonl"
        with open(gt_path, "w", encoding="utf-8") as f_gt:
            for idx, item in enumerate(chosen):
                h_img, w_img = item["chm_m"].shape
                points_dict = {k: tuple(v) for k, v in item["rec"]["roi"].items()}
                order_px = _order_labels_from_px(item["chm_m"], points_dict)
                if order_px is None:
                    continue
                out_rec = {
                    "id": f"l1_3_{idx}",
                    "chm_path": _rel(item["chm_p"]),
                    "naip_path": _rel(item["naip_p"]),
                    "image_size": [int(h_img), int(w_img)],
                    "roi": {k: list(v) for k, v in points_dict.items()},
                    "height_A": round(float(item["chm_m"][points_dict["A"][1], points_dict["A"][0]]), 4),
                    "height_B": round(float(item["chm_m"][points_dict["B"][1], points_dict["B"][0]]), 4),
                    "height_C": round(float(item["chm_m"][points_dict["C"][1], points_dict["C"][0]]), 4),
                    "height_D": round(float(item["chm_m"][points_dict["D"][1], points_dict["D"][0]]), 4),
                    "correct_order_high_to_low": order_px,
                    "gt": ",".join(order_px),
                }
                f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                preview_path = preview_dir / f"{out_rec['id']}.png"
                preview_ticks = render_preview(
                    item["chm_p"], item["naip_p"], item["rgb_chm"], item["chm_m"], points_dict,
                    preview_path, no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{out_rec['id']}.png",
                    multi_chm_path=multi_chm_dir / f"{out_rec['id']}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs, sample_png_name=f"{out_rec['id']}.png", preview_path=preview_path,
                    chm_path=item["chm_p"], naip_path=item["naip_p"], rgb_aligned=item["rgb_chm"],
                    chm_m=item["chm_m"], points=points_dict, no_title=no_title, cmap=cmap,
                    chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=out_dir, sample_png_name=f"{out_rec['id']}.png", chm_path=item["chm_p"],
                    naip_path=item["naip_p"], rgb_aligned=item["rgb_chm"], chm_m=item["chm_m"],
                    points=points_dict, no_title=no_title, chm_preview_roi=chm_preview_roi, enabled=ablation,
                )
        print(f"[L1-3] Done: Writing {len(chosen)} Article -> {gt_path}, previews -> {preview_dir}", flush=True)
        return

    baseline_root = out_dir / "baseline"
    flip_root = out_dir / "flip"
    placebo_root = out_dir / "placebo"
    b_prev, b_mrgb, b_mchm, b_legend = _prepare_variant_dirs(baseline_root)
    f_prev, f_mrgb, f_mchm, f_legend = _prepare_variant_dirs(flip_root)
    p_prev, p_mrgb, p_mchm, p_legend = _prepare_variant_dirs(placebo_root)
    b_gt = baseline_root / "gt_l1_3.jsonl"
    f_gt = flip_root / "gt_l1_3.jsonl"
    p_gt = placebo_root / "gt_l1_3.jsonl"
    target_total = desired_total if desired_total is not None else 999999999
    written = 0
    with open(b_gt, "w", encoding="utf-8") as fb, open(f_gt, "w", encoding="utf-8") as ff, open(
        p_gt, "w", encoding="utf-8"
    ) as fp:
        for idx, item in enumerate(chosen):
            if written >= target_total:
                break
            points = {k: tuple(v) for k, v in item["rec"]["roi"].items()}
            chm_base = item["chm_m"]
            order_base_px = _order_labels_from_px(chm_base, points)
            if order_base_px is None:
                continue
            vmin, vmax = _chm_display_bounds(chm_base)
            chm_flip, order_flip_px = _edit_chm_l1_3(
                chm_base, points, mode="flip", rng_local=random.Random(seed + idx * 2 + 1), vmin=float(vmin), vmax=float(vmax)
            )
            if order_flip_px is None:
                continue
            chm_placebo, order_placebo_px = _edit_chm_l1_3(
                chm_base, points, mode="placebo", rng_local=random.Random(seed + idx * 2 + 2), vmin=float(vmin), vmax=float(vmax)
            )
            if order_placebo_px is None:
                continue
            h_img, w_img = chm_base.shape
            out_id = f"l1_3_{written}"
            base_rec = {
                "id": out_id,
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
                "roi": {k: list(v) for k, v in points.items()},
                "height_A": round(float(chm_base[points["A"][1], points["A"][0]]), 4),
                "height_B": round(float(chm_base[points["B"][1], points["B"][0]]), 4),
                "height_C": round(float(chm_base[points["C"][1], points["C"][0]]), 4),
                "height_D": round(float(chm_base[points["D"][1], points["D"][0]]), 4),
                "correct_order_high_to_low": order_base_px,
                "gt": ",".join(order_base_px),
            }
            flip_rec = dict(base_rec)
            flip_rec["height_A"] = round(float(chm_flip[points["A"][1], points["A"][0]]), 4)
            flip_rec["height_B"] = round(float(chm_flip[points["B"][1], points["B"][0]]), 4)
            flip_rec["height_C"] = round(float(chm_flip[points["C"][1], points["C"][0]]), 4)
            flip_rec["height_D"] = round(float(chm_flip[points["D"][1], points["D"][0]]), 4)
            flip_rec["correct_order_high_to_low"] = order_flip_px
            flip_rec["gt"] = ",".join(order_flip_px)
            placebo_rec = dict(base_rec)
            placebo_rec["height_A"] = round(float(chm_placebo[points["A"][1], points["A"][0]]), 4)
            placebo_rec["height_B"] = round(float(chm_placebo[points["B"][1], points["B"][0]]), 4)
            placebo_rec["height_C"] = round(float(chm_placebo[points["C"][1], points["C"][0]]), 4)
            placebo_rec["height_D"] = round(float(chm_placebo[points["D"][1], points["D"][0]]), 4)
            placebo_rec["correct_order_high_to_low"] = order_placebo_px
            placebo_rec["gt"] = ",".join(order_placebo_px)
            fb.write(json.dumps(base_rec, ensure_ascii=False) + "\n")
            ff.write(json.dumps(flip_rec, ensure_ascii=False) + "\n")
            fp.write(json.dumps(placebo_rec, ensure_ascii=False) + "\n")

            for root_preview, root_mrgb, root_mchm, root_legend, chm_img in [
                (b_prev, b_mrgb, b_mchm, b_legend, chm_base),
                (f_prev, f_mrgb, f_mchm, f_legend, chm_flip),
                (p_prev, p_mrgb, p_mchm, p_legend, chm_placebo),
            ]:
                preview_path = root_preview / f"{out_id}.png"
                preview_ticks = render_preview(
                    item["chm_p"], item["naip_p"], item["rgb_chm"], chm_img, points,
                    preview_path, no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=root_mrgb / f"{out_id}.png",
                    multi_chm_path=root_mchm / f"{out_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=root_legend, sample_png_name=f"{out_id}.png", preview_path=preview_path,
                    chm_path=item["chm_p"], naip_path=item["naip_p"], rgb_aligned=item["rgb_chm"],
                    chm_m=chm_img, points=points, no_title=no_title, cmap=cmap,
                    chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=(baseline_root if root_preview == b_prev else flip_root if root_preview == f_prev else placebo_root),
                    sample_png_name=f"{out_id}.png", chm_path=item["chm_p"], naip_path=item["naip_p"],
                    rgb_aligned=item["rgb_chm"], chm_m=chm_img, points=points, no_title=no_title,
                    chm_preview_roi=chm_preview_roi, enabled=ablation,
                )
            written += 1
    print(f"[L1-3/counterfactual] Achieved: by {written}/{num_chosen} Article -> {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# L1-4 Difference Sub-Box：A、B Two points, height falls into a certain area.
# ---------------------------------------------------------------------------

# Difference Sub-Box：0–1m / 1–3m / 3–5m / >5m
DIFF_BINS_L1_4 = [(0, 1), (1, 3), (3, 5), (5, 999)]
DIFF_LABELS = "ABCD"


def _diff_bin_index(d: float) -> int:
    for i, (lo, hi) in enumerate(DIFF_BINS_L1_4):
        if lo <= d < hi:
            return i
    return len(DIFF_BINS_L1_4) - 1


def _diff_bin_range_l1_4(d: float) -> Tuple[float, float]:
    bidx = _diff_bin_index(d)
    lo, hi = DIFF_BINS_L1_4[bidx]
    return float(lo), float(hi)


def build_l1_4(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    m_margin: float = 0.5,
    min_dist_px: int = MIN_POINT_DIST_PX,
    chm_preview_roi: bool = False,
    ablation: bool = False,
    counterctual: bool = False,
) -> None:
    """L1-4 Difference Sub-Box：|CHM(A)-CHM(B)| Clear the border. Balance the range box.。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    desired_total = (n if (n is not None and n > 0) else None)
    oversample_factor_cf = 5 if counterctual and desired_total is not None else 1
    if ablation and (not counterctual):
        script_dir = Path(__file__).resolve().parent
        preview_dir = out_dir / "previews"
        multi_rgb_dir = out_dir / "multi_image" / "rgb"
        multi_chm_dir = out_dir / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(out_dir, enabled=True)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        gt_path = out_dir / "gt_l1_4.jsonl"
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L1-4", "gt_l1_4.jsonl", gt_path, n
        )
        print(
            f"[L1-4/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                points = {k: tuple(v) for k, v in rec["roi"].items()}
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                preview_path = preview_dir / f"{sample_id}.png"
                preview_ticks = render_preview(
                    chm_p, naip_p, rgb_chm, chm_m, points, preview_path,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs,
                    sample_png_name=f"{sample_id}.png",
                    preview_path=preview_path,
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=out_dir,
                    sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p,
                    naip_path=naip_p,
                    rgb_aligned=rgb_chm,
                    chm_m=chm_m,
                    points=points,
                    no_title=no_title,
                    chm_preview_roi=chm_preview_roi,
                    enabled=True,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L1-4/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L1-4/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return
    rng = random.Random(seed)
    by_bin: Dict[int, List[Dict]] = {i: [] for i in range(len(DIFF_BINS_L1_4))}
    total_pairs = len(pairs)
    print(f"[L1-4] Start Scanning {total_pairs} One. CHM/NAIP Match…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        # If specified n And the difference compartments collect enough samples to finish the scan earlier.
        if desired_total is not None:
            _q = _stratified_quotas(desired_total, len(DIFF_BINS_L1_4))
            target_per = [q * oversample_factor_cf for q in _q]
            if all(len(by_bin[i]) >= target_per[i] for i in range(len(DIFF_BINS_L1_4))):
                print(f"  L1-4: At least in the differential compartments. {target_per} Bar, finish the scan early.", flush=True)
                break
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L1-4: Scanned {pair_idx + 1}/{total_pairs} Match", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        # 0313 Anti-Treatment C1：Chip-level filter, color strip range R The answer cannot be determined only.）
        vmin, vmax = _chm_display_bounds(chm_m)
        R = vmax - vmin
        delta_R = 0.10  # Recommended level：1.0 + δ_R
        if R < 1.0 + delta_R:
            chm_ds.close()
            continue

        # Same one. chip Multiple attempts to sample points inside (A,B)，Avoid“One end sticker vmin、One end sticker vmax”A short cut for anchors
        success = False
        for _ in range(40):
            pts = sample_point_set(2, chm_m, valid_mask, rng, min_dist_px=min_dist_px)
            if pts is None:
                break
            (c1, r1), (c2, r2) = pts
            h1, h2 = float(chm_m[r1, c1]), float(chm_m[r2, c2])
            if np.isnan(h1) or np.isnan(h2):
                continue

            # 0313 Anti-Treatment C2：Ban one end paste vmin、Another end vmax The polar point is right
            h_min = min(h1, h2)
            h_max = max(h1, h2)
            delta_ext = max(0.10, 0.02 * max(R, 0.0))
            if h_min <= vmin + delta_ext and h_max >= vmax - delta_ext:
                continue

            diff = abs(h1 - h2)
            bidx = _diff_bin_index(diff)
            lo, hi = DIFF_BINS_L1_4[bidx]
            if hi > 100:
                dist_to_b = diff - lo
            else:
                dist_to_b = min(diff - lo, hi - diff)
            if dist_to_b < m_margin:
                continue

            options = []
            for i in range(len(DIFF_BINS_L1_4)):
                a, b = DIFF_BINS_L1_4[i]
                if b > 100:
                    text = f">{a}m"
                else:
                    text = f"{a}–{b}m"
                options.append({"key": DIFF_LABELS[i], "text": text})
            gt_key = DIFF_LABELS[bidx]

            rec = {
                "chm_path": str(chm_p.relative_to(data_root)) if data_root in chm_p.parents else str(chm_p),
                "naip_path": str(naip_p.relative_to(data_root)) if data_root in naip_p.parents else str(naip_p),
                "roi": {"A": [c1, r1], "B": [c2, r2]},
                "height_A": round(h1, 4),
                "height_B": round(h2, 4),
                "height_difference": round(diff, 4),
                "options": options,
                "gt": gt_key,
            }
            by_bin[bidx].append({
                "rec": rec,
                "chm_m": chm_m,
                "rgb_chm": rgb_chm,
                "chm_p": chm_p,
                "naip_p": naip_p,
            })
            success = True
            break

        chm_ds.close()

    if desired_total is None:
        min_per_bin_list = [999999] * len(DIFF_BINS_L1_4)
    else:
        _q = _stratified_quotas(desired_total, len(DIFF_BINS_L1_4))
        min_per_bin_list = [q * oversample_factor_cf for q in _q]
    chosen: List[Dict[str, Any]] = []
    for i in range(len(DIFF_BINS_L1_4)):
        rng.shuffle(by_bin[i])
        chosen.extend(by_bin[i][:min_per_bin_list[i]])
    rng.shuffle(chosen)
    if (not counterctual) and desired_total is not None:
        chosen = chosen[:desired_total]

    num_chosen = len(chosen)
    print(f"[L1-4] Candidate collection complete, total {num_chosen} bars;starting writing GT And Preview…", flush=True)
    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    def _prepare_variant_dirs(root: Path):
        preview_dir = root / "previews"
        multi_rgb_dir = root / "multi_image" / "rgb"
        multi_chm_dir = root / "multi_image" / "chm"
        legend_dirs = _prepare_legend_dirs(root, enabled=ablation)
        preview_dir.mkdir(parents=True, exist_ok=True)
        multi_rgb_dir.mkdir(parents=True, exist_ok=True)
        multi_chm_dir.mkdir(parents=True, exist_ok=True)
        return preview_dir, multi_rgb_dir, multi_chm_dir, legend_dirs

    def _nearest_diff_threshold(d: float) -> float:
        return float(min([1.0, 3.0, 5.0], key=lambda t: abs(d - t)))

    def _edit_chm_l1_4(
        chm_base: np.ndarray,
        A: Tuple[int, int],
        B: Tuple[int, int],
        *,
        mode: str,
        rng_local: random.Random,
        vmin: float,
        vmax: float,
        tau: float = 0.15,
        delta_m: float = 0.8,
        roi_radius_px: int = 8,
        feather_radius_px: int = 6,
    ) -> Tuple[np.ndarray, float]:
        H, W = chm_base.shape
        chm0 = chm_base.astype(np.float32, copy=False)
        baseline_valid = np.isfinite(chm0)
        min_visible = float(max(0.5, tau * max(vmax - vmin, 0.0)))
        for attempt in range(6):
            delta_try = float(delta_m + attempt * 0.3)
            roi_r = int(roi_radius_px + (attempt // 2) * 2)
            feather_r = int(feather_radius_px + (attempt // 3))
            hA = _patch_median_3x3_fixed_valid(chm0, baseline_valid, A[0], A[1])
            hB = _patch_median_3x3_fixed_valid(chm0, baseline_valid, B[0], B[1])
            if not np.isfinite(hA) or not np.isfinite(hB):
                return chm0.copy(), float("nan")
            d_before = float(abs(hA - hB))
            candidates: List[Tuple[str, float]] = []
            if mode == "flip":
                t = _nearest_diff_threshold(d_before)
                d_target = (t + max(delta_try, min_visible)) if d_before < t else (t - max(delta_try, min_visible))
                if d_target <= 0:
                    continue
                if hA >= hB:
                    candidates.append(("A", float((hB + d_target) - hA)))
                    candidates.append(("B", float((hA - d_target) - hB)))
                else:
                    candidates.append(("A", float((hB - d_target) - hA)))
                    candidates.append(("B", float((hA + d_target) - hB)))
            elif mode == "placebo":
                lo, hi = _diff_bin_range_l1_4(d_before)
                d_targets: List[float] = []
                if hi > 900:
                    if (d_before + min_visible) > (lo + delta_try):
                        d_targets.append(float(d_before + min_visible))
                    if (d_before - min_visible) > (lo + delta_try):
                        d_targets.append(float(d_before - min_visible))
                else:
                    low_safe = lo + delta_try
                    high_safe = hi - delta_try
                    if (d_before - min_visible) > low_safe:
                        d_targets.append(float(d_before - min_visible))
                    if (d_before + min_visible) < high_safe:
                        d_targets.append(float(d_before + min_visible))
                for d_target in d_targets:
                    if hA >= hB:
                        candidates.append(("A", float((hB + d_target) - hA)))
                        candidates.append(("B", float((hA - d_target) - hB)))
                    else:
                        candidates.append(("A", float((hB - d_target) - hA)))
                        candidates.append(("B", float((hA + d_target) - hB)))
            else:
                raise ValueError(f"unknown mode: {mode}")

            rng_local.shuffle(candidates)
            for which, Delta in candidates:
                if abs(Delta) < min_visible:
                    continue
                c, r = A if which == "A" else B
                roi = _circle_mask(H, W, c, r, radius_px=roi_r)
                roi_valid = roi & baseline_valid
                w = _feather_weight(roi_valid, feather_radius_px=feather_r)
                Delta2 = _clamp_delta_to_colorbar_common(Delta, chm0, w, roi_valid, vmin, vmax)
                if abs(Delta2) < min_visible:
                    continue
                chm_edit = chm0 + w * float(Delta2)
                hA_px = float(chm_edit[A[1], A[0]])
                hB_px = float(chm_edit[B[1], B[0]])
                hA0_px = float(chm0[A[1], A[0]])
                hB0_px = float(chm0[B[1], B[0]])
                if not (np.isfinite(hA_px) and np.isfinite(hB_px) and np.isfinite(hA0_px) and np.isfinite(hB0_px)):
                    continue
                b_after = _diff_bin_index(abs(hA_px - hB_px))
                b_before_px = _diff_bin_index(abs(hA0_px - hB0_px))
                if mode == "flip" and b_after != b_before_px:
                    return chm_edit, float(abs(hA_px - hB_px))
                if mode == "placebo" and b_after == b_before_px:
                    return chm_edit, float(abs(hA_px - hB_px))
        return chm0.copy(), float("nan")

    if not counterctual:
        preview_dir, multi_rgb_dir, multi_chm_dir, legend_dirs = _prepare_variant_dirs(out_dir)
        gt_path = out_dir / "gt_l1_4.jsonl"
        with open(gt_path, "w", encoding="utf-8") as f_gt:
            for idx, item in enumerate(chosen):
                if (idx + 1) % 20 == 0 or idx == 0 or idx == num_chosen - 1:
                    print(f"  L1-4: Write to Sample {idx + 1}/{num_chosen}", flush=True)
                h_img, w_img = item["chm_m"].shape
                points = {"A": tuple(item["rec"]["roi"]["A"]), "B": tuple(item["rec"]["roi"]["B"])}
                hA_px = float(item["chm_m"][points["A"][1], points["A"][0]])
                hB_px = float(item["chm_m"][points["B"][1], points["B"][0]])
                if not (np.isfinite(hA_px) and np.isfinite(hB_px)):
                    continue
                d_px = abs(hA_px - hB_px)
                out_rec = {
                    "id": f"l1_4_{idx}",
                    "chm_path": _rel(item["chm_p"]),
                    "naip_path": _rel(item["naip_p"]),
                    "image_size": [int(h_img), int(w_img)],
                    "roi": {"A": list(points["A"]), "B": list(points["B"])},
                    "height_A": round(hA_px, 4),
                    "height_B": round(hB_px, 4),
                    "height_difference": round(d_px, 4),
                    "options": item["rec"]["options"],
                    "gt": DIFF_LABELS[_diff_bin_index(d_px)],
                }
                f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                preview_path = preview_dir / f"{out_rec['id']}.png"
                preview_ticks = render_preview(
                    item["chm_p"], item["naip_p"], item["rgb_chm"], item["chm_m"], points, preview_path,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{out_rec['id']}.png",
                    multi_chm_path=multi_chm_dir / f"{out_rec['id']}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=legend_dirs, sample_png_name=f"{out_rec['id']}.png", preview_path=preview_path,
                    chm_path=item["chm_p"], naip_path=item["naip_p"], rgb_aligned=item["rgb_chm"],
                    chm_m=item["chm_m"], points=points, no_title=no_title, cmap=cmap,
                    chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=out_dir, sample_png_name=f"{out_rec['id']}.png", chm_path=item["chm_p"],
                    naip_path=item["naip_p"], rgb_aligned=item["rgb_chm"], chm_m=item["chm_m"],
                    points=points, no_title=no_title, chm_preview_roi=chm_preview_roi, enabled=ablation,
                )
        print(f"[L1-4] Done: Writing {len(chosen)} Article -> {gt_path}, previews -> {preview_dir}", flush=True)
        return

    baseline_root = out_dir / "baseline"
    flip_root = out_dir / "flip"
    placebo_root = out_dir / "placebo"
    b_prev, b_mrgb, b_mchm, b_legend = _prepare_variant_dirs(baseline_root)
    f_prev, f_mrgb, f_mchm, f_legend = _prepare_variant_dirs(flip_root)
    p_prev, p_mrgb, p_mchm, p_legend = _prepare_variant_dirs(placebo_root)
    b_gt = baseline_root / "gt_l1_4.jsonl"
    f_gt = flip_root / "gt_l1_4.jsonl"
    p_gt = placebo_root / "gt_l1_4.jsonl"
    target_total = desired_total if desired_total is not None else 999999999
    bin_quotas: Optional[List[int]] = _stratified_quotas(desired_total, len(DIFF_BINS_L1_4)) if desired_total is not None else None
    per_bin_written: Dict[int, int] = {i: 0 for i in range(len(DIFF_BINS_L1_4))}
    written = 0
    with open(b_gt, "w", encoding="utf-8") as fb, open(f_gt, "w", encoding="utf-8") as ff, open(
        p_gt, "w", encoding="utf-8"
    ) as fp:
        for idx, item in enumerate(chosen):
            if written >= target_total:
                break
            points = {"A": tuple(item["rec"]["roi"]["A"]), "B": tuple(item["rec"]["roi"]["B"])}
            A, B = points["A"], points["B"]
            chm_base = item["chm_m"]
            hA0 = float(chm_base[A[1], A[0]])
            hB0 = float(chm_base[B[1], B[0]])
            if not (np.isfinite(hA0) and np.isfinite(hB0)):
                continue
            b_base = _diff_bin_index(abs(hA0 - hB0))
            if bin_quotas is not None and per_bin_written[b_base] >= bin_quotas[b_base]:
                continue
            vmin, vmax = _chm_display_bounds(chm_base)
            chm_flip, d_flip = _edit_chm_l1_4(
                chm_base, A, B, mode="flip", rng_local=random.Random(seed + idx * 2 + 1), vmin=float(vmin), vmax=float(vmax)
            )
            if not np.isfinite(d_flip):
                continue
            chm_placebo, d_placebo = _edit_chm_l1_4(
                chm_base, A, B, mode="placebo", rng_local=random.Random(seed + idx * 2 + 2), vmin=float(vmin), vmax=float(vmax)
            )
            if not np.isfinite(d_placebo):
                continue
            hA_flip = float(chm_flip[A[1], A[0]])
            hB_flip = float(chm_flip[B[1], B[0]])
            hA_p = float(chm_placebo[A[1], A[0]])
            hB_p = float(chm_placebo[B[1], B[0]])
            if not all(np.isfinite(v) for v in [hA_flip, hB_flip, hA_p, hB_p]):
                continue
            d0 = abs(hA0 - hB0)
            df = abs(hA_flip - hB_flip)
            dp = abs(hA_p - hB_p)
            bf = _diff_bin_index(df)
            bp = _diff_bin_index(dp)
            if bf == b_base or bp != b_base:
                continue

            h_img, w_img = chm_base.shape
            out_id = f"l1_4_{written}"
            options = item["rec"]["options"]
            base_rec = {
                "id": out_id,
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
                "roi": {"A": list(A), "B": list(B)},
                "height_A": round(hA0, 4),
                "height_B": round(hB0, 4),
                "height_difference": round(d0, 4),
                "options": options,
                "gt": DIFF_LABELS[b_base],
            }
            flip_rec = dict(base_rec)
            flip_rec["height_A"] = round(hA_flip, 4)
            flip_rec["height_B"] = round(hB_flip, 4)
            flip_rec["height_difference"] = round(df, 4)
            flip_rec["gt"] = DIFF_LABELS[bf]
            placebo_rec = dict(base_rec)
            placebo_rec["height_A"] = round(hA_p, 4)
            placebo_rec["height_B"] = round(hB_p, 4)
            placebo_rec["height_difference"] = round(dp, 4)
            placebo_rec["gt"] = DIFF_LABELS[bp]
            fb.write(json.dumps(base_rec, ensure_ascii=False) + "\n")
            ff.write(json.dumps(flip_rec, ensure_ascii=False) + "\n")
            fp.write(json.dumps(placebo_rec, ensure_ascii=False) + "\n")

            for root_preview, root_mrgb, root_mchm, root_legend, chm_img, root_dir in [
                (b_prev, b_mrgb, b_mchm, b_legend, chm_base, baseline_root),
                (f_prev, f_mrgb, f_mchm, f_legend, chm_flip, flip_root),
                (p_prev, p_mrgb, p_mchm, p_legend, chm_placebo, placebo_root),
            ]:
                preview_path = root_preview / f"{out_id}.png"
                preview_ticks = render_preview(
                    item["chm_p"], item["naip_p"], item["rgb_chm"], chm_img, points, preview_path,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=root_mrgb / f"{out_id}.png",
                    multi_chm_path=root_mchm / f"{out_id}.png",
                )
                _save_legend_ablation_samples(
                    legend_dirs=root_legend, sample_png_name=f"{out_id}.png", preview_path=preview_path,
                    chm_path=item["chm_p"], naip_path=item["naip_p"], rgb_aligned=item["rgb_chm"],
                    chm_m=chm_img, points=points, no_title=no_title, cmap=cmap,
                    chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                )
                _save_ablation_cmap_samples(
                    out_dir=root_dir, sample_png_name=f"{out_id}.png", chm_path=item["chm_p"],
                    naip_path=item["naip_p"], rgb_aligned=item["rgb_chm"], chm_m=chm_img,
                    points=points, no_title=no_title, chm_preview_roi=chm_preview_roi, enabled=ablation,
                )
            written += 1
            per_bin_written[b_base] += 1
            if (written % 20) == 0:
                print(f"  L1-4/counterfactual：Passed {written} Article", flush=True)
    print(f"[L1-4/counterfactual] Achieved: by {written}/{num_chosen} Article -> {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _abs_path(p: str) -> Path:
    return Path(p).resolve()


def main():
    parser = argparse.ArgumentParser(description="L1 Four missions GT and preview generation (press CHM/NAIP The title agreed to find the pair.）")
    parser.add_argument("--data", type=_abs_path, default=None, help="data Directory (for default scripts from directory) ../data）")
    parser.add_argument("--out_root", type=_abs_path, default=None, help="Output Root Directory (Default) data Same level. data/gt_l1_output）")
    parser.add_argument("--n", type=int, default=None, help="Maximum number of samples per task generated, default all")
    parser.add_argument("--no_title", action="store_true", help="No preview RGB/CHM Title")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cmap", type=str, default=DEFAULT_CMAP, choices=CMAP_CHOICES, help="CHM/Colour Scheme")
    parser.add_argument(
        "--counterfactual",
        "--counterctual",
        dest="counterctual",
        action="store_true",
        help="Yeah. L1 Four task generation counterfactual：Generate under task directory baseline/flip/placebo Three sets of subdirectories (two spelling equivalents)）",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Enable Melting Output：legend2/legend3_1/legend3_2/legend3_3 + gray/viridis/turbo",
    )
    parser.add_argument(
        "--chm_preview_roi",
        action="store_true",
        help="Preview of CHM Draws up ROI（Default: Only RGB Up draw）",
    )

    sub = parser.add_subparsers(dest="task", required=True)
    for t in ["L1-1", "L1-2", "L1-3", "L1-4"]:
        sp = sub.add_parser(t.replace("-", "_").lower(), help=f"One key to generate tasks {t}")
        sp.set_defaults(task=t)
    all_sp = sub.add_parser("all", help="One-time generation L1-1 to L1-4 Four missions")
    all_sp.set_defaults(task="all")

    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    data_root = args.data or (script_dir.parent / "data")
    out_root = args.out_root or (script_dir.parent / "data" / "gt_l1_output")

    if not data_root.exists():
        raise SystemExit(f"Data Directory does not exist: {data_root}")

    print("We’re working on it by the name of the document. CHM/NAIP Match…", flush=True)
    pairs = discover_pairs(data_root)
    if not pairs:
        raise SystemExit("No one found CHM/NAIP Match, please check. data Down chm/ and naip/ Directory and filename format")
    print(f"Loaded {len(pairs)} One. CHM/NAIP pairing;out directory: {out_root}", flush=True)

    n = getattr(args, "n", None) or args.n
    no_title = getattr(args, "no_title", False) or args.no_title
    seed = getattr(args, "seed", 42) or args.seed
    cmap = getattr(args, "cmap", DEFAULT_CMAP) or DEFAULT_CMAP
    ablation = bool(getattr(args, "ablation", False))
    chm_preview_roi = bool(getattr(args, "chm_preview_roi", False))
    counterctual = bool(getattr(args, "counterctual", False))

    if args.task == "L1-1":
        print("========== Task L1-1 Single box ==========", flush=True)
        build_l1_1(
            pairs,
            data_root,
            out_root / "L1-1",
            n,
            seed,
            no_title,
            cmap=cmap,
            chm_preview_roi=chm_preview_roi,
            ablation=ablation,
            counterctual=counterctual,
        )
    elif args.task == "L1-2":
        print("========== Task L1-2 Single point threshold ==========", flush=True)
        build_l1_2(
            pairs,
            data_root,
            out_root / "L1-2",
            n,
            seed,
            no_title,
            cmap=cmap,
            chm_preview_roi=chm_preview_roi,
            ablation=ablation,
            counterctual=counterctual,
        )
    elif args.task == "L1-3":
        print("========== Task L1-3 Sort Four Points ==========", flush=True)
        build_l1_3(
            pairs, data_root, out_root / "L1-3", n, seed, no_title,
            cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation, counterctual=counterctual
        )
    elif args.task == "L1-4":
        print("========== Task L1-4 Difference Sub-Box ==========", flush=True)
        build_l1_4(
            pairs, data_root, out_root / "L1-4", n, seed, no_title,
            cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation, counterctual=counterctual
        )
    elif args.task == "all":
        print("========== Task L1-1 Single box ==========", flush=True)
        build_l1_1(
            pairs,
            data_root,
            out_root / "L1-1",
            n,
            seed,
            no_title,
            cmap=cmap,
            chm_preview_roi=chm_preview_roi,
            ablation=ablation,
            counterctual=counterctual,
        )
        print("========== Task L1-2 Single point threshold ==========", flush=True)
        build_l1_2(
            pairs,
            data_root,
            out_root / "L1-2",
            n,
            seed,
            no_title,
            cmap=cmap,
            chm_preview_roi=chm_preview_roi,
            ablation=ablation,
            counterctual=counterctual,
        )
        print("========== Task L1-3 Sort Four Points ==========", flush=True)
        build_l1_3(
            pairs, data_root, out_root / "L1-3", n, seed, no_title,
            cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation, counterctual=counterctual
        )
        print("========== Task L1-4 Difference Sub-Box ==========", flush=True)
        build_l1_4(
            pairs, data_root, out_root / "L1-4", n, seed, no_title,
            cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation, counterctual=counterctual
        )
    else:
        raise SystemExit(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()
