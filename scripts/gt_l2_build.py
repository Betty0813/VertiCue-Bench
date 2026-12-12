#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gt_l2_build.py

According to tasks.md Medium L2 4 tasks defined from data/ Down CHM-NAIP Data generation GT And Preview。
- General segment (matching discovery)、CHM/NAIP Read and match) gt_l1_build.py。
- ROI As Area (Rectangle Box)），Named by A/B/C/D；L2-3 Split the four quadrants by field in addition to the rectangle。
- L2-1/L2-4 Support regional statistical values: average height (mean)、median (median)、variance (variance)【L2-4】、High value as a percentage (fraction_above)【L2-4】，Yes. jsonl Useable region_stat Description；L2-4 The threshold for the high value ratio is 9–12m Random。
- _Other Organiser（L2-1/ … L2-4/）、previews/、gt_l2_*.jsonl。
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

# Uniform previews Output Size (Wide), High）
PREVIEW_TARGET_SIZE = (1755, 761)


def normalize_preview_png(out_path: Path, target_size: Tuple[int, int] = PREVIEW_TARGET_SIZE) -> None:
    """Same gt_l1_build.py：Will preview PNG Regularize to fixed size (under-suffering, fills the white side, or scals the whole）。"""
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

CHM_NODATA = 65535
EDGE_MARGIN = 28
ROI_SIZE = 64  # Fixed ROI Side Length (Pixels)）
NODATA_RATIO_MAX = 0.01  # ROI Internal NoData Upper limit of share
# L2-3 Quadrant Options (top left, upper right, bottom left, bottom right)）
QUADRANT_LABELS = ["upper left", "upper right", "lower left", "lower right"]
QUADRANT_KEYS = "ABCD"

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
    final_gt_path = script_dir.parent / "data" / "VertiCueBench" / "gt_l2" / task_name / gt_filename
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

    blocked_indices: Set[int] = set(matched_final_indices) | set(matched_variant_indices)
    existing_rows = _read_jsonl_rows(out_gt_path)
    existing_ids: Set[str] = set()
    for row in existing_rows:
        sid = row.get("id")
        if sid is not None:
            existing_ids.add(str(sid))

    selected: List[Dict[str, Any]] = []
    for idx, row in enumerate(final_rows):
        if idx in blocked_indices:
            continue
        sid = str(row.get("id", ""))
        if not sid or sid in existing_ids:
            continue
        selected.append(row)
        if n is not None and n > 0 and len(selected) >= n:
            break
    return selected, matched_final_indices, matched_variant_indices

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


# ---------------------------------------------------------------------------
# L2 Preview: Area Box (Rectangle)），Selectable T-Four Element
# ---------------------------------------------------------------------------

def _draw_l2_rois_on_ax(
    ax,
    rois: Dict[str, List[int]],
    draw_quadrants: bool,
    roi_lw: float = 2.0,
) -> None:
    for label, box in rois.items():
        c0, r0, c1, r1 = box
        rect = mpatches.Rectangle(
            (c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="red", linewidth=roi_lw
        )
        ax.add_patch(rect)
        ax.text(c0, r0 - 4, label, color="red", fontsize=12, weight="bold")
        if draw_quadrants:
            _draw_quadrants(ax, box)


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


def render_preview_l2(
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    rois: Dict[str, List[int]],
    out_path: Path,
    no_title: bool = False,
    draw_quadrants: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    Draw L2 Jigsaw: Left RGB，right CHM + Colour strips。
    rois: Label -> [c0, r0, c1, r1] Rectangle Box (pixels)）。
    draw_quadrants: If True，Draw field grids in box for four Quadrants。
    chm_preview_roi: Yes. True ♪ Time is on ♪ CHM Draws up ROI（and quadrant lines）；default False。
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
    roi_lw = 2.0

    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")
    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")

    _draw_l2_rois_on_ax(ax_rgb, rois, draw_quadrants, roi_lw)
    if chm_preview_roi:
        _draw_l2_rois_on_ax(ax_chm, rois, draw_quadrants, roi_lw)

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
            draw_rgb_extra=lambda ax: _draw_l2_rois_on_ax(ax, rois, draw_quadrants, roi_lw),
            draw_chm_extra=(
                (lambda ax: _draw_l2_rois_on_ax(ax, rois, draw_quadrants, roi_lw))
                if chm_preview_roi
                else None
            ),
        )
    return ticks_used


# Field frame drawing: crosses with dashed lines
def _draw_quadrants(ax, box: List[int], color: str = "red"):
    c0, r0, c1, r1 = box
    cmid = (c0 + c1) / 2.0
    rmid = (r0 + r1) / 2.0
    ax.plot([cmid, cmid], [r0, r1], color=color, linewidth=1, alpha=0.8, linestyle="--")
    ax.plot([c0, c1], [rmid, rmid], color=color, linewidth=1, alpha=0.8, linestyle="--")


def render_preview_l2_quadrant(
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    rois: Dict[str, List[int]],
    out_path: Path,
    no_title: bool = False,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """L2-3 Specialized：ROI Rectangle + Four Quadrants of the T-bed。"""
    if colorbar_mode not in COLORBAR_MODE_CHOICES:
        raise ValueError(f"Unknown colorbar_mode: {colorbar_mode}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vmin, vmax = _chm_display_bounds(chm_m)

    fig, axs = plt.subplots(1, 3, figsize=(11, 5), dpi=160,
                            gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05})
    ax_rgb, ax_chm, ax_cbar = axs
    roi_lw = 2.0

    ax_rgb.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")
    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")
    _draw_l2_rois_on_ax(ax_rgb, rois, True, roi_lw)
    if chm_preview_roi:
        _draw_l2_rois_on_ax(ax_chm, rois, True, roi_lw)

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
            draw_rgb_extra=lambda ax: _draw_l2_rois_on_ax(ax, rois, True, roi_lw),
            draw_chm_extra=(
                (lambda ax: _draw_l2_rois_on_ax(ax, rois, True, roi_lw))
                if chm_preview_roi
                else None
            ),
        )
    return ticks_used


def _save_legend_ablation_samples_l2(
    legend_dirs: Optional[Dict[str, Path]],
    sample_png_name: str,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    rois: Dict[str, List[int]],
    no_title: bool,
    cmap: str,
    chm_preview_roi: bool,
    base_ticks: Optional[np.ndarray],
    draw_quadrants: bool = False,
) -> None:
    if legend_dirs is None:
        return
    render_fn = render_preview_l2_quadrant if draw_quadrants else render_preview_l2
    render_fn(
        chm_path, naip_path, rgb_aligned, chm_m, rois, legend_dirs["legend2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="blank",
        fixed_ticks=base_ticks,
    )
    render_fn(
        chm_path, naip_path, rgb_aligned, chm_m, rois, legend_dirs["legend3_1"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_shift_plus2",
        fixed_ticks=base_ticks,
    )
    render_fn(
        chm_path, naip_path, rgb_aligned, chm_m, rois, legend_dirs["legend3_2"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x1_5",
        fixed_ticks=base_ticks,
    )
    render_fn(
        chm_path, naip_path, rgb_aligned, chm_m, rois, legend_dirs["legend3_3"] / sample_png_name,
        no_title=no_title,
        cmap=cmap,
        chm_preview_roi=chm_preview_roi,
        colorbar_mode="tick_scale_x2",
        fixed_ticks=base_ticks,
    )


def _save_ablation_cmap_samples_l2(
    out_dir: Path,
    sample_png_name: str,
    chm_path: Path,
    naip_path: Path,
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    rois: Dict[str, List[int]],
    no_title: bool,
    chm_preview_roi: bool,
    enabled: bool,
    draw_quadrants: bool = False,
) -> None:
    if not enabled:
        return
    render_fn = render_preview_l2_quadrant if draw_quadrants else render_preview_l2
    for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
        dst_dir = out_dir / folder_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        render_fn(
            chm_path, naip_path, rgb_aligned, chm_m, rois, dst_dir / sample_png_name,
            no_title=no_title,
            cmap=cmap_name,
            chm_preview_roi=chm_preview_roi,
            colorbar_mode="normal",
        )


# ---------------------------------------------------------------------------
# Tools: sampling within active areas ROI Rectangle Box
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
    min_dist: int = ROI_SIZE,
    min_gap_between: int = 0,
) -> Optional[List[List[int]]]:
    """Sample n One without the other. ROI box, returns [box1, box2, ...]。If min_gap_between>0，Make at least the pixel spacing between two boxes, so that the rendering is not too close。"""
    H, W = chm_m.shape
    boxes = []
    for _ in range(200):
        if len(boxes) >= n:
            break
        box = sample_roi_box(chm_m, valid_mask, rng, size=size, margin=margin)
        if box is None:
            continue
        c0, r0, c1, r1 = box
        ok = True
        for b in boxes:
            bc0, br0, bc1, br1 = b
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


def roi_mean(chm_m: np.ndarray, box: List[int]) -> float:
    """ROI Average height of internal effective mitom）。"""
    c0, r0, c1, r1 = box
    patch = chm_m[r0:r1, c0:c1]
    valid = np.isfinite(patch)
    if not np.any(valid):
        return np.nan
    return float(np.nanmean(patch))

def roi_median(chm_m: np.ndarray, box: List[int]) -> float:
    """ROI Median number of internal effective images (m)）。"""
    c0, r0, c1, r1 = box
    patch = chm_m[r0:r1, c0:c1]
    valid = np.isfinite(patch)
    if not np.any(valid):
        return np.nan
    return float(np.nanmedian(patch))


def roi_variance(chm_m: np.ndarray, box: List[int]) -> float:
    """ROI Inner effective image height variance (m)²）。"""
    c0, r0, c1, r1 = box
    patch = chm_m[r0:r1, c0:c1]
    valid = np.isfinite(patch)
    if not np.any(valid) or np.sum(valid) < 2:
        return np.nan
    return float(np.nanvar(patch))


def roi_fraction_above(chm_m: np.ndarray, box: List[int], thresh: float) -> float:
    """ROI Internal height > thresh The image share。"""
    c0, r0, c1, r1 = box
    patch = chm_m[r0:r1, c0:c1]
    valid = np.isfinite(patch)
    if not np.any(valid):
        return np.nan
    return float(np.sum(patch[valid] > thresh) / np.sum(valid))


def roi_argmax_quadrant(chm_m: np.ndarray, box: List[int]) -> int:
    """
    Back ROI Quadrant index for maximum value in 0..3：upper left=0, upper right=1, lower left=2, lower right=3。
    Font: Small=Up, down, down.=Left。
    """
    c0, r0, c1, r1 = box
    patch = chm_m[r0:r1, c0:c1]
    valid = np.isfinite(patch)
    if not np.any(valid):
        return 0
    flat_idx = np.nanargmax(patch)
    r_local = flat_idx // patch.shape[1]
    c_local = flat_idx % patch.shape[1]
    cmid = patch.shape[1] / 2.0
    rmid = patch.shape[0] / 2.0
    top = r_local < rmid
    left = c_local < cmid
    if top and left:
        return 0   # upper left
    if top and not left:
        return 1   # upper right
    if not top and left:
        return 2   # lower left
    return 3   # lower right


def roi_max_per_quadrant(chm_m: np.ndarray, box: List[int]) -> Tuple[float, float, float, float]:
    """
    Back ROI Maximum altitude (m) for each of the four unimeters）：(upper left, upper right, lower left, lower right)。
    Field-specific classification: rows < rmid To Top, Columns < cmid To Left。
    """
    c0, r0, c1, r1 = box
    patch = chm_m[r0:r1, c0:c1].astype(np.float64)
    H, W = patch.shape
    rmid, cmid = H // 2, W // 2
    # upper left [0:rmid, 0:cmid], upper right [0:rmid, cmid:W], lower left [rmid:H, 0:cmid], lower right [rmid:H, cmid:W]
    q0 = np.nanmax(patch[:rmid, :cmid]) if np.any(np.isfinite(patch[:rmid, :cmid])) else np.nan
    q1 = np.nanmax(patch[:rmid, cmid:]) if np.any(np.isfinite(patch[:rmid, cmid:])) else np.nan
    q2 = np.nanmax(patch[rmid:, :cmid]) if np.any(np.isfinite(patch[rmid:, :cmid])) else np.nan
    q3 = np.nanmax(patch[rmid:, cmid:]) if np.any(np.isfinite(patch[rmid:, cmid:])) else np.nan
    return (
        float(q0) if np.isfinite(q0) else 0.0,
        float(q1) if np.isfinite(q1) else 0.0,
        float(q2) if np.isfinite(q2) else 0.0,
        float(q3) if np.isfinite(q3) else 0.0,
    )


# ---------------------------------------------------------------------------
# L2-1 ROI Mean/Median box (single) ROI A，Four and L1-1 Unanimously.，region_stat Description）
# ---------------------------------------------------------------------------

# Mean L1-1 Unanimously.：0–2, 2–5, 5–10, >10
BINS_L2_1 = [(0, 2), (2, 5), (5, 10), (10, 999)]
# MedianBox：0–1, 1–2, 2–5, >5
BINS_L2_1_MEDIAN = [(0, 1), (1, 2), (2, 5), (5, 999)]
BIN_LABELS_L2_1 = "ABCD"


def _candidate_bins_for_range(lo_v: float, hi_v: float, bins: List[Tuple[float, float]]) -> List[int]:
    """
    Give a height range [lo_v, hi_v] Returns the box index pool between the compartments that may be in contact with this range。
    For 0313 In reverse shortcut Cand_global / Cand_roi Calculate。
    """
    if not np.isfinite(lo_v) or not np.isfinite(hi_v):
        return []
    if hi_v < lo_v:
        lo_v, hi_v = hi_v, lo_v
    cands: List[int] = []
    for i, (lo, hi) in enumerate(bins):
        if hi_v <= lo or lo_v >= hi:
            continue
        cands.append(i)
    return cands


def _bin_index_l2_1(h: float) -> int:
    """Average box split index。"""
    for i, (lo, hi) in enumerate(BINS_L2_1):
        if lo <= h < hi:
            return i
    return len(BINS_L2_1) - 1


def _bin_index_l2_1_median(h: float) -> int:
    """Median box index。"""
    for i, (lo, hi) in enumerate(BINS_L2_1_MEDIAN):
        if lo <= h < hi:
            return i
    return len(BINS_L2_1_MEDIAN) - 1


def _options_text_l2_1_mean() -> List[str]:
    """Text of the altitude option, with L1-1 Unanimously.（0–2m, 2–5m, 5–10m, >10m）。"""
    return ["0–2m", "2–5m", "5–10m", ">10m"]


def _options_text_l2_1_median() -> List[str]:
    """MediumBox Options Text：0–1m, 1–2m, 2–5m, >5m。"""
    return ["0–1m", "1–2m", "2–5m", ">5m"]


def build_l2_1(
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
) -> None:
    """L2-1：Single ROI A，Regional statistics（mean/median）Box，region_stat It’s written options Front。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    preview_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l2_1.jsonl"

    if ablation:
        script_dir = Path(__file__).resolve().parent
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L2-1", "gt_l2_1.jsonl", gt_path, n
        )
        print(
            f"[L2-1/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                rois = rec["roi"]
                preview_ticks = render_preview_l2(
                    chm_p, naip_p, rgb_chm, chm_m, rois, preview_dir / f"{sample_id}.png",
                    no_title=no_title, draw_quadrants=False, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples_l2(
                    legend_dirs=legend_dirs, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                    draw_quadrants=False,
                )
                _save_ablation_cmap_samples_l2(
                    out_dir=out_dir, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, chm_preview_roi=chm_preview_roi, enabled=True, draw_quadrants=False,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L2-1/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L2-1/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return

    rng = random.Random(seed)
    # Press (stat_type, bin_index) Collecting candidates, balancing them.
    by_key: Dict[Tuple[str, int], List[Dict]] = {}
    for stat in ("mean", "median"):
        n_bins = len(BINS_L2_1) if stat == "mean" else len(BINS_L2_1_MEDIAN)
        for i in range(n_bins):
            by_key[(stat, i)] = []

    total_pairs = len(pairs)
    print(f"[L2-1] Start Scanning {total_pairs} A pair.…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        # If specified n And all (stat, bin) All the combinations collect enough samples to finish the scan earlier.
        if n is not None and n > 0:
            keys_all = list(by_key.keys())
            target_per = max(1, n // max(len(keys_all), 1))
            if all(len(by_key[k]) >= target_per for k in keys_all):
                print(f"  L2-1: Each (stat, bin) At least. {target_per} Bar, finish the scan early.", flush=True)
                break
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L2-1: Scanned {pair_idx + 1}/{total_pairs}", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        # 0313 Anti-Treatment B1：Chip-level filter. The colour endpoint cannot be the only lock-down mean./MedianBox
        vmin, vmax = _chm_display_bounds(chm_m)
        cand_global_mean = _candidate_bins_for_range(vmin, vmax, BINS_L2_1)
        cand_global_median = _candidate_bins_for_range(vmin, vmax, BINS_L2_1_MEDIAN)

        for _ in range(50):
            box = sample_roi_box(chm_m, valid_mask, rng)
            if box is None:
                break
            # 0313 Anti-Treatment B2：ROI The inner heights cannot be singled out. bin Internal
            c0, r0, c1, r1 = box
            patch = chm_m[r0:r1, c0:c1]
            valid_roi = np.isfinite(patch)
            if not np.any(valid_roi):
                continue
            roi_vals = patch[valid_roi]
            roi_min = float(np.nanmin(roi_vals))
            roi_max = float(np.nanmax(roi_vals))
            cand_roi_mean = _candidate_bins_for_range(roi_min, roi_max, BINS_L2_1)
            cand_roi_median = _candidate_bins_for_range(roi_min, roi_max, BINS_L2_1_MEDIAN)

            mean_h = roi_mean(chm_m, box)
            median_h = roi_median(chm_m, box)
            if np.isnan(mean_h) or np.isnan(median_h):
                continue
            for stat, val in [("mean", mean_h), ("median", median_h)]:
                if stat == "mean":
                    bins = BINS_L2_1
                    bidx = _bin_index_l2_1(val)
                    texts = _options_text_l2_1_mean()
                    if len(cand_global_mean) < 2 or len(cand_roi_mean) < 2:
                        continue
                else:
                    bins = BINS_L2_1_MEDIAN
                    bidx = _bin_index_l2_1_median(val)
                    texts = _options_text_l2_1_median()
                    if len(cand_global_median) < 2 or len(cand_roi_median) < 2:
                        continue
                lo, hi = bins[bidx]
                hi_cap = 999 if hi > 100 else hi
                dist_b = min(val - lo, hi_cap - val) if hi_cap < 999 else (val - lo)
                if dist_b < m_margin:
                    continue
                options = [{"key": BIN_LABELS_L2_1[i], "text": texts[i]} for i in range(len(bins))]
                rec = {
                    "chm_path": "",
                    "naip_path": "",
                    "roi": {"A": box},
                    "region_stat": stat,
                    "mean_A": round(mean_h, 4),
                    "median_A": round(median_h, 4),
                    "options": options,
                    "gt": BIN_LABELS_L2_1[bidx],
                }
                by_key[(stat, bidx)].append({
                    "rec": rec,
                    "chm_m": chm_m, "rgb_chm": rgb_chm, "chm_p": chm_p, "naip_p": naip_p,
                })
                break
        chm_ds.close()

    # Balance: each (stat, bin) Take some and cut it off. n
    keys = list(by_key.keys())
    min_per = max(1, (n or 999999) // max(len(keys), 1))
    chosen = []
    for k in keys:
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
    print(f"[L2-1] Total {num_chosen} articles;writing GT And Preview…", flush=True)
    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            rec = item["rec"].copy()
            h_img, w_img = item["chm_m"].shape
            out_rec = {
                "id": f"l2_1_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
                "roi": rec["roi"],
                "region_stat": rec["region_stat"],
                "mean_A": rec["mean_A"],
                "median_A": rec["median_A"],
                "options": rec["options"],
                "gt": rec["gt"],
            }
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            preview_ticks = render_preview_l2(
                item["chm_p"], item["naip_p"],
                item["rgb_chm"], item["chm_m"],
                rec["roi"], preview_dir / f"l2_1_{idx}.png",
                no_title=no_title, draw_quadrants=False,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / f"l2_1_{idx}.png",
                multi_chm_path=multi_chm_dir / f"l2_1_{idx}.png",
            )
            _save_legend_ablation_samples_l2(
                legend_dirs=legend_dirs,
                sample_png_name=f"l2_1_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                base_ticks=preview_ticks,
                draw_quadrants=False,
            )
            _save_ablation_cmap_samples_l2(
                out_dir=out_dir,
                sample_png_name=f"l2_1_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                chm_preview_roi=chm_preview_roi,
                enabled=ablation,
                draw_quadrants=False,
            )
    print(f"[L2-1] completed：{num_chosen} Article -> {gt_path}", flush=True)


# ---------------------------------------------------------------------------
# L2-2 ROI Proportional reasoning（>T Jim, four.）
# ---------------------------------------------------------------------------

FRAC_BINS = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
FRAC_LABELS = "ABCD"
FRAC_TEXTS = ["<25%", "25–50%", "50–75%", ">75%"]


def _frac_bin_index(f: float) -> int:
    for i, (lo, hi) in enumerate(FRAC_BINS):
        if lo <= f < hi:
            return i
    return 3


def build_l2_2(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    frac_margin: float = 0.08,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """L2-2：Single ROI A，Height > T The pixels are in four.；T and L1-2 Unanimously, from 0–14 Random Selection。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    preview_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l2_2.jsonl"

    if ablation:
        script_dir = Path(__file__).resolve().parent
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L2-2", "gt_l2_2.jsonl", gt_path, n
        )
        print(
            f"[L2-2/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                rois = rec["roi"]
                preview_ticks = render_preview_l2(
                    chm_p, naip_p, rgb_chm, chm_m, rois, preview_dir / f"{sample_id}.png",
                    no_title=no_title, draw_quadrants=False, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples_l2(
                    legend_dirs=legend_dirs, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                    draw_quadrants=False,
                )
                _save_ablation_cmap_samples_l2(
                    out_dir=out_dir, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, chm_preview_roi=chm_preview_roi, enabled=True, draw_quadrants=False,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L2-2/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L2-2/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return

    rng = random.Random(seed)
    by_bin: Dict[int, List[Dict]] = {i: [] for i in range(4)}
    total_pairs = len(pairs)
    print(f"[L2-2] Start Scanning {total_pairs} A pair.…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        # If specified n And all four sub-boxes collect enough samples to finish the scan earlier.
        if n is not None and n > 0:
            target_per = max(1, n // 4)
            if all(len(by_bin[i]) >= target_per for i in range(4)):
                print(f"  L2-2: At least in the sub-box. {target_per} Bar, finish the scan early.", flush=True)
                break
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L2-2: Scanned {pair_idx + 1}/{total_pairs}", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)
        # 0313 Anti-shortcut: threshold T Just [0,14] And the color bars [vmin,vmax] The intersection sample
        vmin, vmax = _chm_display_bounds(chm_m)
        T_lo = max(0, int(math.floor(vmin)))
        T_hi = min(14, int(math.ceil(vmax)))
        if T_hi < T_lo:
            chm_ds.close()
            continue

        for _ in range(50):
            box = sample_roi_box(chm_m, valid_mask, rng)
            if box is None:
                break
            T = rng.randint(T_lo, T_hi)
            frac = roi_fraction_above(chm_m, box, float(T))
            if np.isnan(frac):
                continue
            bidx = _frac_bin_index(frac)
            lo, hi = FRAC_BINS[bidx]
            dist = min(frac - lo, hi - frac) if hi <= 1.0 else frac - lo
            if dist < frac_margin:
                continue
            options = [{"key": FRAC_LABELS[i], "text": FRAC_TEXTS[i]} for i in range(4)]
            rec = {
                "chm_path": "", "naip_path": "",
                "roi": {"A": box},
                "threshold_T": T,
                "fraction_above_A": round(frac, 4),
                "options": options,
                "gt": FRAC_LABELS[bidx],
            }
            by_bin[bidx].append({
                "rec": rec,
                "chm_m": chm_m, "rgb_chm": rgb_chm, "chm_p": chm_p, "naip_p": naip_p,
            })
            break
        chm_ds.close()

    min_per = max(1, (n or 999999) // 4)
    chosen = []
    for i in range(4):
        rng.shuffle(by_bin[i])
        chosen.extend(by_bin[i][:min_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            rec = item["rec"].copy()
            h_img, w_img = item["chm_m"].shape
            out_rec = {
                "id": f"l2_2_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
                "roi": rec["roi"],
                "threshold_T": rec["threshold_T"],
                "fraction_above_A": rec["fraction_above_A"],
                "options": rec["options"],
                "gt": rec["gt"],
            }
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            preview_ticks = render_preview_l2(
                item["chm_p"], item["naip_p"],
                item["rgb_chm"], item["chm_m"],
                rec["roi"], preview_dir / f"l2_2_{idx}.png",
                no_title=no_title, draw_quadrants=False,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / f"l2_2_{idx}.png",
                multi_chm_path=multi_chm_dir / f"l2_2_{idx}.png",
            )
            _save_legend_ablation_samples_l2(
                legend_dirs=legend_dirs,
                sample_png_name=f"l2_2_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                base_ticks=preview_ticks,
                draw_quadrants=False,
            )
            _save_ablation_cmap_samples_l2(
                out_dir=out_dir,
                sample_png_name=f"l2_2_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                chm_preview_roi=chm_preview_roi,
                enabled=ablation,
                draw_quadrants=False,
            )
    print(f"[L2-2] completed：{len(chosen)} Article -> {gt_path}", flush=True)


# ---------------------------------------------------------------------------
# L2-3 Local polar position（argmax Quadrant, field grid four Quadrant, record the height of the four Quadrants.）
# ---------------------------------------------------------------------------

def build_l2_3(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    delta_margin: float = 0.5,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """L2-3：Single ROI A，The quame of the highest point (Dial-Dial-Dial-Dial Cross)）；jsonl Record height of four quadrants each; correct options are balanced by quadrants。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    preview_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l2_3.jsonl"

    if ablation:
        script_dir = Path(__file__).resolve().parent
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L2-3", "gt_l2_3.jsonl", gt_path, n
        )
        print(
            f"[L2-3/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                rois = rec["roi"]
                preview_ticks = render_preview_l2_quadrant(
                    chm_p, naip_p, rgb_chm, chm_m, rois, preview_dir / f"{sample_id}.png",
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples_l2(
                    legend_dirs=legend_dirs, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                    draw_quadrants=True,
                )
                _save_ablation_cmap_samples_l2(
                    out_dir=out_dir, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, chm_preview_roi=chm_preview_roi, enabled=True, draw_quadrants=True,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L2-3/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L2-3/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return

    rng = random.Random(seed)
    by_quadrant: Dict[int, List[Dict]] = {0: [], 1: [], 2: [], 3: []}
    total_pairs = len(pairs)
    print(f"[L2-3] Start Scanning {total_pairs} A pair.…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L2-3: Scanned {pair_idx + 1}/{total_pairs}", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        for _ in range(80):
            box = sample_roi_box(chm_m, valid_mask, rng)
            if box is None:
                break
            c0, r0, c1, r1 = box
            patch = chm_m[r0:r1, c0:c1]
            valid_patch = np.isfinite(patch)
            if not np.any(valid_patch):
                continue
            vmax = float(np.nanmax(patch))
            v95 = float(np.nanpercentile(patch, 95))
            if vmax - v95 < delta_margin:
                continue
            qidx = roi_argmax_quadrant(chm_m, box)
            max_q0, max_q1, max_q2, max_q3 = roi_max_per_quadrant(chm_m, box)
            options = [{"key": QUADRANT_KEYS[i], "text": QUADRANT_LABELS[i]} for i in range(4)]
            rec = {
                "chm_path": "",
                "naip_path": "",
                "roi": {"A": box},
                "max_height_quadrant_A": round(max_q0, 4),
                "max_height_quadrant_B": round(max_q1, 4),
                "max_height_quadrant_C": round(max_q2, 4),
                "max_height_quadrant_D": round(max_q3, 4),
                "options": options,
                "gt": QUADRANT_KEYS[qidx],
            }
            by_quadrant[qidx].append({
                "rec": rec,
                "chm_m": chm_m, "rgb_chm": rgb_chm, "chm_p": chm_p, "naip_p": naip_p,
            })
            break
        chm_ds.close()

        # If specified n，And the scan is finished early when enough samples are collected at each quadrant.
        if n is not None and n > 0:
            target_per = max(1, (n or 0) // 4)
            if all(len(by_quadrant[q]) >= target_per for q in range(4)):
                print(f"  L2-3: At least in every quadrant. {target_per} Bar, finish the scan early.", flush=True)
                break

    # Four quadrant balanced sampling
    min_per = max(1, (n or 999999) // 4)
    chosen = []
    for q in range(4):
        rng.shuffle(by_quadrant[q])
        chosen.extend(by_quadrant[q][:min_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(data_root))
        except ValueError:
            return str(p)

    num_chosen = len(chosen)
    print(f"[L2-3] Total {num_chosen} articles;writing GT And Preview…", flush=True)
    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            rec = item["rec"].copy()
            h_img, w_img = item["chm_m"].shape
            out_rec = {
                "id": f"l2_3_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
                "roi": rec["roi"],
                "max_height_quadrant_A": rec["max_height_quadrant_A"],
                "max_height_quadrant_B": rec["max_height_quadrant_B"],
                "max_height_quadrant_C": rec["max_height_quadrant_C"],
                "max_height_quadrant_D": rec["max_height_quadrant_D"],
                "options": rec["options"],
                "gt": rec["gt"],
            }
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            preview_ticks = render_preview_l2_quadrant(
                item["chm_p"], item["naip_p"],
                item["rgb_chm"], item["chm_m"],
                rec["roi"], preview_dir / f"l2_3_{idx}.png",
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / f"l2_3_{idx}.png",
                multi_chm_path=multi_chm_dir / f"l2_3_{idx}.png",
            )
            _save_legend_ablation_samples_l2(
                legend_dirs=legend_dirs,
                sample_png_name=f"l2_3_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                base_ticks=preview_ticks,
                draw_quadrants=True,
            )
            _save_ablation_cmap_samples_l2(
                out_dir=out_dir,
                sample_png_name=f"l2_3_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                chm_preview_roi=chm_preview_roi,
                enabled=ablation,
                draw_quadrants=True,
            )
    print(f"[L2-3] completed：{num_chosen} Article -> {gt_path}", flush=True)


# ---------------------------------------------------------------------------
# L2-4 ROI Contrast（A vs B，mean/median/variance/fraction_above，region_stat）
# ---------------------------------------------------------------------------

# High value as a range (m)），L2-4 High value as a proportion type randomly selected within this range
FRAC_ABOVE_T_MIN, FRAC_ABOVE_T_MAX = 6, 10
# Lower limit of difference in high value (percentage)），Two. ROI The difference in the percentage is at least included for that reason.
DELTA_FRAC_ABOVE = 0.05
# L2-4 Two. ROI Minimum interval between (pixels)），Avoid rendering too close or overlapping
L2_4_MIN_GAP_BETWEEN_ROIS = ROI_SIZE
# L2-4 Compare type: larger than who / It’s smaller than who?，jsonl Write options Front
COMPARE_LARGER, COMPARE_SMALLER = "larger", "smaller"


def build_l2_4(
    pairs: List[Tuple[Path, Path]],
    data_root: Path,
    out_dir: Path,
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    delta_margin: float = 1.0,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """L2-4：Two. ROI A、B Comparison of regional statistics, for example“Bigger than who?”or“It’s smaller than who?”；compare_type It’s written options Front。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    preview_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l2_4.jsonl"

    if ablation:
        script_dir = Path(__file__).resolve().parent
        selected_rows, matched_f, matched_v = _load_ablation_final_samples(
            script_dir, "L2-4", "gt_l2_4.jsonl", gt_path, n
        )
        print(
            f"[L2-4/ablation] final candidate {len(selected_rows)} Bar (Jumping) matched final={len(matched_f)}, matched variant={len(matched_v)}）",
            flush=True,
        )
        with open(gt_path, "a", encoding="utf-8") as f_gt:
            for idx, rec in enumerate(selected_rows):
                chm_p = data_root / str(rec["chm_path"])
                naip_p = data_root / str(rec["naip_path"])
                chm_m, chm_ds = read_chm_meters(chm_p)
                rgb_chm, _ = read_naip_warp_to_chm(naip_p, chm_ds)
                chm_ds.close()
                f_gt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sample_id = str(rec["id"])
                rois = rec["roi"]
                preview_ticks = render_preview_l2(
                    chm_p, naip_p, rgb_chm, chm_m, rois, preview_dir / f"{sample_id}.png",
                    no_title=no_title, draw_quadrants=False, cmap=cmap, chm_preview_roi=chm_preview_roi,
                    multi_rgb_path=multi_rgb_dir / f"{sample_id}.png",
                    multi_chm_path=multi_chm_dir / f"{sample_id}.png",
                )
                _save_legend_ablation_samples_l2(
                    legend_dirs=legend_dirs, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, base_ticks=preview_ticks,
                    draw_quadrants=False,
                )
                _save_ablation_cmap_samples_l2(
                    out_dir=out_dir, sample_png_name=f"{sample_id}.png",
                    chm_path=chm_p, naip_path=naip_p, rgb_aligned=rgb_chm, chm_m=chm_m, rois=rois,
                    no_title=no_title, chm_preview_roi=chm_preview_roi, enabled=True, draw_quadrants=False,
                )
                if (idx + 1) % 20 == 0 or idx == 0 or idx == len(selected_rows) - 1:
                    print(f"  L2-4/ablation: Added {idx + 1}/{len(selected_rows)}", flush=True)
        print(f"[L2-4/ablation] Completed: Additional {len(selected_rows)} Article -> {gt_path}", flush=True)
        return

    rng = random.Random(seed)
    # (stat, compare_type, gt_key) Balance：4 stat × 2 compare × 2 gt = 16 Classes
    by_key: Dict[Tuple[str, str, str], List[Dict]] = {}
    for stat in ("mean", "median", "variance", "fraction_above"):
        for cmp in (COMPARE_LARGER, COMPARE_SMALLER):
            for g in ("A", "B"):
                by_key[(stat, cmp, g)] = []
    total_pairs = len(pairs)
    print(f"[L2-4] Start Scanning {total_pairs} A pair.…", flush=True)

    for pair_idx, (chm_p, naip_p) in enumerate(rng.sample(pairs, total_pairs)):
        if (pair_idx + 1) % 100 == 0 or pair_idx == 0:
            print(f"  L2-4: Scanned {pair_idx + 1}/{total_pairs}", flush=True)
        chm_m, chm_ds = read_chm_meters(chm_p)
        rgb_chm, valid_chm = read_naip_warp_to_chm(naip_p, chm_ds)
        valid_mask = (np.isfinite(chm_m) & (valid_chm == 1)).astype(np.uint8)

        boxes = sample_roi_boxes(
            2, chm_m, valid_mask, rng,
            min_gap_between=L2_4_MIN_GAP_BETWEEN_ROIS,
        )
        if boxes is None:
            chm_ds.close()
            continue
        box_a, box_b = boxes
        options = [{"key": "A", "text": "ROI-A"}, {"key": "B", "text": "ROI-B"}]
        pack = {"chm_m": chm_m, "rgb_chm": rgb_chm, "chm_p": chm_p, "naip_p": naip_p}

        # mean
        mean_a = roi_mean(chm_m, box_a)
        mean_b = roi_mean(chm_m, box_b)
        if np.isfinite(mean_a) and np.isfinite(mean_b) and abs(mean_a - mean_b) >= delta_margin:
            gt_larger = "A" if mean_a > mean_b else "B"
            gt_smaller = "B" if mean_a > mean_b else "A"
            for compare_type, gt_key in [(COMPARE_LARGER, gt_larger), (COMPARE_SMALLER, gt_smaller)]:
                rec = {
                    "roi": {"A": box_a, "B": box_b},
                    "region_stat": "mean",
                    "compare_type": compare_type,
                    "mean_A": round(mean_a, 4), "mean_B": round(mean_b, 4),
                    "options": options,
                    "gt": gt_key,
                }
                by_key[("mean", compare_type, gt_key)].append({"rec": rec, **pack})

        # median
        median_a = roi_median(chm_m, box_a)
        median_b = roi_median(chm_m, box_b)
        if np.isfinite(median_a) and np.isfinite(median_b) and abs(median_a - median_b) >= delta_margin:
            gt_larger = "A" if median_a > median_b else "B"
            gt_smaller = "B" if median_a > median_b else "A"
            for compare_type, gt_key in [(COMPARE_LARGER, gt_larger), (COMPARE_SMALLER, gt_smaller)]:
                rec = {
                    "roi": {"A": box_a, "B": box_b},
                    "region_stat": "median",
                    "compare_type": compare_type,
                    "median_A": round(median_a, 4), "median_B": round(median_b, 4),
                    "options": options,
                    "gt": gt_key,
                }
                by_key[("median", compare_type, gt_key)].append({"rec": rec, **pack})

        # variance
        var_a = roi_variance(chm_m, box_a)
        var_b = roi_variance(chm_m, box_b)
        if np.isfinite(var_a) and np.isfinite(var_b) and abs(var_a - var_b) >= delta_margin:
            gt_larger = "A" if var_a > var_b else "B"
            gt_smaller = "B" if var_a > var_b else "A"
            for compare_type, gt_key in [(COMPARE_LARGER, gt_larger), (COMPARE_SMALLER, gt_smaller)]:
                rec = {
                    "roi": {"A": box_a, "B": box_b},
                    "region_stat": "variance",
                    "compare_type": compare_type,
                    "variance_A": round(var_a, 4), "variance_B": round(var_b, 4),
                    "options": options,
                    "gt": gt_key,
                }
                by_key[("variance", compare_type, gt_key)].append({"rec": rec, **pack})

        # fraction_above
        T_frac = rng.randint(FRAC_ABOVE_T_MIN, FRAC_ABOVE_T_MAX)
        frac_a = roi_fraction_above(chm_m, box_a, float(T_frac))
        frac_b = roi_fraction_above(chm_m, box_b, float(T_frac))
        if np.isfinite(frac_a) and np.isfinite(frac_b) and abs(frac_a - frac_b) >= DELTA_FRAC_ABOVE:
            gt_larger = "A" if frac_a > frac_b else "B"
            gt_smaller = "B" if frac_a > frac_b else "A"
            for compare_type, gt_key in [(COMPARE_LARGER, gt_larger), (COMPARE_SMALLER, gt_smaller)]:
                rec = {
                    "roi": {"A": box_a, "B": box_b},
                    "region_stat": "fraction_above",
                    "compare_type": compare_type,
                    "fraction_above_threshold_T": T_frac,
                    "fraction_above_A": round(frac_a, 4), "fraction_above_B": round(frac_b, 4),
                    "options": options,
                    "gt": gt_key,
                }
                by_key[("fraction_above", compare_type, gt_key)].append({"rec": rec, **pack})

        chm_ds.close()

        # If specified n，& Each (stat, compare_type, gt) We’ll have enough samples collected to finish the scan earlier.
        if n is not None and n > 0:
            keys_all = list(by_key.keys())
            target_per = max(1, n // max(len(keys_all), 1))
            if all(len(by_key[k]) >= target_per for k in keys_all):
                print(f"  L2-4: Each (stat, compare_type, gt) At least. {target_per} Bar, finish the scan early.", flush=True)
                break

    min_per = max(1, (n or 999999) // 16)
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

    with open(gt_path, "w", encoding="utf-8") as f_gt:
        for idx, item in enumerate(chosen):
            rec = item["rec"].copy()
            # Order：id、Path、roi、region_stat、compare_type（Bigger than who?/Smaller）、and stat The associated height、options、gt
            h_img, w_img = item["chm_m"].shape
            out_rec = {
                "id": f"l2_4_{idx}",
                "chm_path": _rel(item["chm_p"]),
                "naip_path": _rel(item["naip_p"]),
                "image_size": [int(h_img), int(w_img)],
                "roi": rec["roi"],
                "region_stat": rec["region_stat"],
                "compare_type": rec["compare_type"],
            }
            stat = rec["region_stat"]
            if stat == "mean":
                out_rec["mean_A"] = rec["mean_A"]
                out_rec["mean_B"] = rec["mean_B"]
            elif stat == "median":
                out_rec["median_A"] = rec["median_A"]
                out_rec["median_B"] = rec["median_B"]
            elif stat == "variance":
                out_rec["variance_A"] = rec["variance_A"]
                out_rec["variance_B"] = rec["variance_B"]
            else:
                out_rec["fraction_above_threshold_T"] = rec["fraction_above_threshold_T"]
                out_rec["fraction_above_A"] = rec["fraction_above_A"]
                out_rec["fraction_above_B"] = rec["fraction_above_B"]
            out_rec["options"] = rec["options"]
            out_rec["gt"] = rec["gt"]
            f_gt.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            preview_ticks = render_preview_l2(
                item["chm_p"], item["naip_p"],
                item["rgb_chm"], item["chm_m"],
                rec["roi"], preview_dir / f"l2_4_{idx}.png",
                no_title=no_title, draw_quadrants=False,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / f"l2_4_{idx}.png",
                multi_chm_path=multi_chm_dir / f"l2_4_{idx}.png",
            )
            _save_legend_ablation_samples_l2(
                legend_dirs=legend_dirs,
                sample_png_name=f"l2_4_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                base_ticks=preview_ticks,
                draw_quadrants=False,
            )
            _save_ablation_cmap_samples_l2(
                out_dir=out_dir,
                sample_png_name=f"l2_4_{idx}.png",
                chm_path=item["chm_p"],
                naip_path=item["naip_p"],
                rgb_aligned=item["rgb_chm"],
                chm_m=item["chm_m"],
                rois=rec["roi"],
                no_title=no_title,
                chm_preview_roi=chm_preview_roi,
                enabled=ablation,
                draw_quadrants=False,
            )
    print(f"[L2-4] completed：{len(chosen)} Article -> {gt_path}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _abs_path(p: str) -> Path:
    return Path(p).resolve()


def main():
    parser = argparse.ArgumentParser(description="L2 Four missions GT and preview generation (sections) ROI，A/B/C/D Named）")
    parser.add_argument("--data", type=_abs_path, default=None, help="Data Root Directory")
    parser.add_argument("--out_root", type=_abs_path, default=None, help="Output Root Directory (Default) data/gt_l2_output）")
    parser.add_argument("--n", type=int, default=None, help="Maximum sample per mission")
    parser.add_argument("--no_title", action="store_true", help="Preview map does not show title")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cmap", type=str, default=DEFAULT_CMAP, choices=CMAP_CHOICES, help="CHM/Colour Scheme")
    parser.add_argument("--ablation", action="store_true", help="Enable Seduction Mode (with L1 Alignment）")
    parser.add_argument(
        "--chm_preview_roi",
        action="store_true",
        help="Preview of CHM Draws up ROI（Default: Only RGB Up draw）",
    )

    sub = parser.add_subparsers(dest="task", required=True)
    for t in ["L2-1", "L2-2", "L2-3", "L2-4"]:
        sp = sub.add_parser(t.replace("-", "_").lower(), help=f"Generate Task {t}")
        sp.set_defaults(task=t)
    all_sp = sub.add_parser("all", help="One-time generation L2-1 to L2-4")
    all_sp.set_defaults(task="all")

    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    data_root = args.data or (script_dir.parent / "data")
    out_root = args.out_root or (script_dir.parent / "data" / "gt_l2_output")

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

    if args.task == "L2-1":
        print("========== Task L2-1 ROI Mean/MedianBox ==========", flush=True)
        build_l2_1(pairs, data_root, out_root / "L2-1", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L2-2":
        print("========== Task L2-2 ROI Proportional reasoning ==========", flush=True)
        build_l2_2(pairs, data_root, out_root / "L2-2", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L2-3":
        print("========== Task L2-3 Local polar position (quadrant)） ==========", flush=True)
        build_l2_3(pairs, data_root, out_root / "L2-3", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L2-4":
        print("========== Task L2-4 ROI Contrast ==========", flush=True)
        build_l2_4(pairs, data_root, out_root / "L2-4", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "all":
        print("========== L2-1 ==========", flush=True)
        build_l2_1(pairs, data_root, out_root / "L2-1", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        print("========== L2-2 ==========", flush=True)
        build_l2_2(pairs, data_root, out_root / "L2-2", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        print("========== L2-3 ==========", flush=True)
        build_l2_3(pairs, data_root, out_root / "L2-3", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        print("========== L2-4 ==========", flush=True)
        build_l2_4(pairs, data_root, out_root / "L2-4", n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    else:
        raise SystemExit(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()
