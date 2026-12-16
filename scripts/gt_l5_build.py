#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate SGF, CMD and OSP candidates from registered imagery.

The corresponding legacy configuration keys are L5_1, L5_3 and L5_4.
See docs/construction.md for the limitations of the legacy OSP sampler.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches

from scipy import ndimage

from gt_multi_image import save_multi_l5_1_rgb_chm, save_multi_l5_2_rgb_chm, save_multi_rgb_chm_3col


CHM_NODATA = 65535
PREVIEW_TARGET_SIZE = (1755, 761)  # (W, H)
CHM_SIZE = 256


DEFAULT_CMAP = "terrain"
CMAP_CHOICES = ["terrain", "gray", "viridis", "turbo"]
COLORBAR_MODE_CHOICES = {"normal", "blank", "tick_shift_plus2", "tick_scale_x1_5", "tick_scale_x2"}
LEGEND_DIR_NAMES = ("legend2", "legend3_1", "legend3_2", "legend3_3")
ABLATION_CMAP_DIR_TO_NAME = {
    "gray": "gray",
    "viridis": "viridis",
    "turbo": "turbo",
}


L5_RGB_FIG_TITLE_PAD_PX = 32
L5_RGB_FIG_TITLE_FS = 12
L5_RGB_FIG_TITLE_TEXT_KW = dict(
    fontsize=L5_RGB_FIG_TITLE_FS,
    color="black",
    ha="center",
    va="center",
    fontfamily="sans-serif",
)


def normalize_preview_png(out_path: Path, target_size: Tuple[int, int] = PREVIEW_TARGET_SIZE) -> None:
    """Normalize the rendered preview dimensions without changing the source raster."""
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


def normalize_preview_png_width_only(out_path: Path, target_width: int = PREVIEW_TARGET_SIZE[0]) -> None:

    img = mpimg.imread(out_path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    h, w = img.shape[:2]
    if w == target_width or w == 0:
        return
    zoom = target_width / float(w)
    img_r = ndimage.zoom(img, (zoom, zoom, 1), order=1)
    img_r = np.clip(img_r, 0.0, 1.0)
    mpimg.imsave(out_path, img_r)


def _format_tick_label(v: float) -> str:
    if not np.isfinite(v):
        return ""
    vr = round(v)
    if abs(v - vr) < 1e-6:
        return str(int(vr))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _prepare_legend_dirs(out_dir: Path, enabled: bool = False) -> Optional[Dict[str, Path]]:
    if not enabled:
        return None
    legend_dirs = {name: out_dir / name for name in LEGEND_DIR_NAMES}
    for p in legend_dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return legend_dirs


def lc_code_to_name(code: int) -> Optional[str]:
    # Use the class labels from calibrate_l5_params.py.
    mapping = {
        11: "water",
        41: "forest",
        52: "shrubland",
        71: "grassland",
        21: "developed",
        31: "barren",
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
    except Exception:
        return None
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
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class ChipRow:
    chm_rel: str
    naip_rel: str
    chm_path: Path
    naip_path: Path
    utm_zone: int
    y3: str
    land_cover_code: int
    land_cover_name: Optional[str]
    partition: str


def load_chip_rows(files_csv: Path, data_root: Path, zone: int = 10) -> List[ChipRow]:
    out: List[ChipRow] = []
    with files_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            chm_rel = row.get("chm")
            naip_rel = row.get("naip")
            z = row.get("utm_zone")
            lc = row.get("land_cover")
            part = row.get("partition") or ""
            if not chm_rel or not naip_rel or not z or lc is None:
                continue
            try:
                z_i = int(z)
                lc_i = int(lc)
            except ValueError:
                continue
            if z_i != zone:
                continue
            chm_path = resolve_chm_path(data_root, chm_rel)
            naip_path = resolve_naip_path(data_root, naip_rel)
            if chm_path is None or naip_path is None:
                continue
            parts = chm_rel.replace("\\", "/").split("/")
            y3 = parts[2] if len(parts) >= 3 else ""
            out.append(
                ChipRow(
                    chm_rel=chm_rel,
                    naip_rel=naip_rel,
                    chm_path=chm_path,
                    naip_path=naip_path,
                    utm_zone=z_i,
                    y3=y3,
                    land_cover_code=lc_i,
                    land_cover_name=lc_code_to_name(lc_i),
                    partition=part,
                )
            )
    return out


# Align the source imagery to the CHM grid.


def read_chm_meters(chm_path: Path) -> Tuple[np.ndarray, rasterio.DatasetReader]:
    ds = rasterio.open(chm_path)
    arr = ds.read(1).astype(np.float32)
    chm_m = np.where(arr == CHM_NODATA, np.nan, arr / 100.0)
    return chm_m, ds


def read_naip_rgbn_mask_warp_to_chm(
    naip_path: Path, chm_ds: rasterio.DatasetReader
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Align the RGB and near-infrared bands and the valid-pixel mask to the CHM grid."""
    with rasterio.open(naip_path) as nds:
        r = nds.read(1).astype(np.float32)
        g = nds.read(2).astype(np.float32)
        b = nds.read(3).astype(np.float32) if nds.count >= 3 else r
        nir = nds.read(4).astype(np.float32) if nds.count >= 4 else None
        mask = nds.read(5).astype(np.uint8) if nds.count >= 5 else np.ones(g.shape, dtype=np.uint8)

        H, W = chm_ds.height, chm_ds.width
        r_chm = np.zeros((H, W), dtype=np.float32)
        g_chm = np.zeros((H, W), dtype=np.float32)
        b_chm = np.zeros((H, W), dtype=np.float32)
        mask_chm = np.zeros((H, W), dtype=np.uint8)
        nir_chm = np.zeros((H, W), dtype=np.float32) if nir is not None else None

        for src, dst, resamp in [
            (r, r_chm, Resampling.bilinear),
            (g, g_chm, Resampling.bilinear),
            (b, b_chm, Resampling.bilinear),
            (mask, mask_chm, Resampling.nearest),
        ]:
            reproject(
                source=src,
                destination=dst,
                src_transform=nds.transform,
                src_crs=nds.crs,
                dst_transform=chm_ds.transform,
                dst_crs=chm_ds.crs,
                resampling=resamp,
            )
        if nir is not None and nir_chm is not None:
            reproject(
                source=nir,
                destination=nir_chm,
                src_transform=nds.transform,
                src_crs=nds.crs,
                dst_transform=chm_ds.transform,
                dst_crs=chm_ds.crs,
                resampling=Resampling.bilinear,
            )

    rgb = np.stack([r_chm, g_chm, b_chm], axis=-1)
    rgb = np.clip(rgb / 255.0, 0.0, 1.0).astype(np.float32)
    valid = (mask_chm == 1).astype(np.uint8)
    g_n = np.clip(g_chm / 255.0, 0.0, 1.0).astype(np.float32)
    nir_n = None if nir_chm is None else np.clip(nir_chm / 255.0, 0.0, 1.0).astype(np.float32)
    return rgb, valid, nir_n, g_n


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


def rgb_hist_feature(rgb: np.ndarray, bins: int = 8) -> np.ndarray:

    x = np.clip(rgb, 0.0, 1.0)
    H, W, _ = x.shape
    if H == 0 or W == 0:
        return np.zeros((bins ** 3,), dtype=np.float32)
    # Map normalized color values to histogram bins.
    q = np.floor(x * bins).astype(np.int32)
    q = np.clip(q, 0, bins - 1)
    idx = q[..., 0] * (bins * bins) + q[..., 1] * bins + q[..., 2]
    hist = np.bincount(idx.reshape(-1), minlength=bins ** 3).astype(np.float32)
    s = float(hist.sum())
    if s <= 0:
        return hist
    hist /= s
    return hist


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    da = float(np.dot(a, a))
    db = float(np.dot(b, b))
    if da <= 0 or db <= 0:
        return 0.0
    return float(np.dot(a, b) / (math.sqrt(da * db) + eps))


def ndvi(nir: np.ndarray, red: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (nir - red) / (nir + red + eps)


def ndwi(g: np.ndarray, nir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (g - nir) / (g + nir + eps)


def compute_mean_h_for_land_cover(
    chm_m: np.ndarray,
    rgb: np.ndarray,
    nir: Optional[np.ndarray],
    g: np.ndarray,
    valid: np.ndarray,
    land_cover: str,
    cfg: Dict[str, Any],
) -> Optional[float]:
    """Restrict the height mean to valid pixels under the requested class mask."""
    M_valid = (valid == 1) & np.isfinite(chm_m)
    n_valid = int(M_valid.sum())
    if n_valid == 0:
        return None

    N_min = int(cfg.get("N_min", 100))
    p_min_veg = float(cfg.get("p_min_veg", 0.30))
    p_min_water = float(cfg.get("p_min_water", 0.50))
    t_veg = float(cfg.get("t_veg", 0.20))
    t_ndwi = float(cfg.get("t_ndwi_water", 0.20))
    t_ndvi_water = float(cfg.get("t_ndvi_water", 0.00))
    t_nir_water = float(cfg.get("t_nir_water", 0.25))

    if land_cover in ("forest", "shrubland"):
        if nir is None:
            return None
        red = rgb[..., 0].astype(np.float32)
        NDVI = ndvi(nir.astype(np.float32), red)
        M = M_valid & (NDVI > t_veg)
        n = int(M.sum())
        if n < N_min or n / float(n_valid) < p_min_veg:
            return None
        return float(np.nanmean(chm_m[M]))

    if land_cover == "water":
        if nir is None:
            return None
        red = rgb[..., 0].astype(np.float32)
        NDVI = ndvi(nir.astype(np.float32), red)
        NDWI = ndwi(g.astype(np.float32), nir.astype(np.float32))
        M = M_valid & (NDWI > t_ndwi) & (NDVI < t_ndvi_water) & (nir < t_nir_water)
        n = int(M.sum())
        if n < N_min or n / float(n_valid) < p_min_water:
            return None
        return float(np.nanmean(chm_m[M]))

    return None


def circle_mask(H: int, W: int, center_rc: Tuple[int, int], radius: int) -> np.ndarray:
    rr, cc = np.ogrid[:H, :W]
    r0, c0 = center_rc
    return (rr - r0) ** 2 + (cc - c0) ** 2 <= radius ** 2


def ring_mask(H: int, W: int, center_rc: Tuple[int, int], r_in: int, r_out: int) -> np.ndarray:
    rr, cc = np.ogrid[:H, :W]
    r0, c0 = center_rc
    d2 = (rr - r0) ** 2 + (cc - c0) ** 2
    return (d2 > r_in ** 2) & (d2 <= r_out ** 2)


def water_frac_in_circle(
    rgb: np.ndarray,
    nir: Optional[np.ndarray],
    g: np.ndarray,
    valid: np.ndarray,
    center_rc: Tuple[int, int],
    r_in: int,
    T_ndwi: List[float],
    t_nir: float,
) -> Optional[float]:
    if nir is None:
        return None
    H, W, _ = rgb.shape
    m_in = circle_mask(H, W, center_rc, r_in) & (valid == 1)
    n_valid = int(m_in.sum())
    if n_valid == 0:
        return None
    NDWI = ndwi(g.astype(np.float32), nir.astype(np.float32))
    fracs = []
    for t in T_ndwi:
        w = m_in & (NDWI > float(t)) & (nir < float(t_nir))
        fracs.append(float(w.sum()) / float(n_valid))
    return float(np.mean(fracs)) if fracs else None


def save_rgb_png(out_path: Path, rgb: np.ndarray) -> bool:

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        return False
    mpimg.imsave(out_path, np.clip(rgb, 0.0, 1.0))

    img = mpimg.imread(out_path)
    return img.shape[0] == rgb.shape[0] and img.shape[1] == rgb.shape[1]


def render_colorbar_axis(
    fig: plt.Figure,
    ax_cbar: plt.Axes,
    im: Any,
    show: bool,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    if colorbar_mode not in COLORBAR_MODE_CHOICES:
        raise ValueError(f"Unknown colorbar_mode: {colorbar_mode}")
    if show and colorbar_mode != "blank":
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
                vmin, vmax = im.get_clim()
                ticks = np.linspace(vmin, vmax, num=5, dtype=np.float64)
        vmin, vmax = im.get_clim()
        eps = 1e-9 * max(1.0, abs(vmax - vmin))
        ticks = ticks[(ticks >= vmin - eps) & (ticks <= vmax + eps)]
        if ticks.size == 0:
            ticks = np.linspace(vmin, vmax, num=5, dtype=np.float64)
        cb.set_ticks(ticks)
        if colorbar_mode in {"tick_shift_plus2", "tick_scale_x1_5", "tick_scale_x2"}:
            if colorbar_mode == "tick_shift_plus2":
                mapped = ticks + 2.0
            elif colorbar_mode == "tick_scale_x1_5":
                mapped = ticks * 1.5
            else:
                mapped = ticks * 2.0
            cb.set_ticklabels([_format_tick_label(float(v)) for v in mapped])
        return np.asarray(ticks, dtype=np.float64)
    else:
        ax_cbar.set_facecolor("white")
        ax_cbar.set_xticks([])
        ax_cbar.set_yticks([])
        for spine in ax_cbar.spines.values():
            spine.set_visible(False)
    return None


def render_preview_l5_1(
    rgbs: Dict[str, np.ndarray],
    chms: Dict[str, np.ndarray],
    vmin: float,
    vmax: float,
    out_path: Path,
    show_colorbar: bool,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:

    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["A", "B", "C", "D"]

    gap = max(1, (CHM_SIZE // 16) * 2)
    tile = CHM_SIZE
    mos_h = 2 * tile + gap
    mos_w = 2 * tile + gap
    rgb_mos = np.ones((mos_h, mos_w, 3), dtype=np.float32)
    chm_mos = np.full((mos_h, mos_w), np.nan, dtype=np.float32)

    def place_rgb(k: str, top: int, left: int) -> None:
        rgb_mos[top : top + tile, left : left + tile, :] = rgbs[k]

    def place_chm(k: str, top: int, left: int) -> None:
        chm_mos[top : top + tile, left : left + tile] = chms[k]

    place_rgb("A", 0, 0)
    place_rgb("B", 0, tile + gap)
    place_rgb("C", tile + gap, 0)
    place_rgb("D", tile + gap, tile + gap)

    place_chm("A", 0, 0)
    place_chm("B", 0, tile + gap)
    place_chm("C", tile + gap, 0)
    place_chm("D", tile + gap, tile + gap)

    fig, axs = plt.subplots(
        1,
        3,
        figsize=(11, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm, ax_cbar = axs
    ax_rgb.imshow(np.clip(rgb_mos, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")

    im = ax_chm.imshow(chm_mos, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")


    text_kwargs = dict(color="black", fontsize=12, ha="center", va="top")
    # RGB Panel
    tile = CHM_SIZE
    # Upper row.
    ax_rgb.text(tile * 0.5, tile + 2, "A", **text_kwargs)
    ax_rgb.text(tile + gap + tile * 0.5, tile + 2, "B", **text_kwargs)
    # Lower row.
    ax_rgb.text(tile * 0.5, tile + gap + tile + 2, "C", **text_kwargs)
    ax_rgb.text(tile + gap + tile * 0.5, tile + gap + tile + 2, "D", **text_kwargs)

    # CHM Panel
    ax_chm.text(tile * 0.5, tile + 2, "A", **text_kwargs)
    ax_chm.text(tile + gap + tile * 0.5, tile + 2, "B", **text_kwargs)
    ax_chm.text(tile * 0.5, tile + gap + tile + 2, "C", **text_kwargs)
    ax_chm.text(tile + gap + tile * 0.5, tile + gap + tile + 2, "D", **text_kwargs)

    ticks_used = render_colorbar_axis(
        fig, ax_cbar, im, show=show_colorbar, colorbar_mode=colorbar_mode, fixed_ticks=fixed_ticks
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.05)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)

    _ = chm_preview_roi  # L5-1 None ROI Circle/Box
    if multi_rgb_path is not None and multi_chm_path is not None:
        save_multi_l5_1_rgb_chm(
            rgb_mos,
            chm_mos,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            gap,
            tile,
            show_colorbar=show_colorbar,
        )
    return ticks_used


def render_preview_l5_2(
    rgb_up: np.ndarray,
    chm_up: np.ndarray,
    rgb_down: np.ndarray,
    chm_down: np.ndarray,
    vmin: float,
    vmax: float,
    out_path: Path,
    show_colorbar: bool,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(11, 11), dpi=160)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.06], wspace=0.05, hspace=0.03)
    ax_rgb_up = fig.add_subplot(gs[0, 0])
    ax_chm_up = fig.add_subplot(gs[0, 1])
    ax_rgb_dn = fig.add_subplot(gs[1, 0])
    ax_chm_dn = fig.add_subplot(gs[1, 1])
    ax_cbar = fig.add_subplot(gs[:, 2])

    for ax in [ax_rgb_up, ax_rgb_dn, ax_chm_up, ax_chm_dn]:
        ax.axis("off")

    ax_rgb_up.imshow(np.clip(rgb_up, 0, 1))
    ax_rgb_dn.imshow(np.clip(rgb_down, 0, 1))
    im = ax_chm_up.imshow(chm_up, vmin=vmin, vmax=vmax, cmap=cmap)
    ax_chm_dn.imshow(chm_down, vmin=vmin, vmax=vmax, cmap=cmap)

    if not no_title:
        ax_rgb_up.set_title("RGB", fontsize=12)
        ax_chm_up.set_title("CHM", fontsize=12)


    text_kwargs = dict(color="black", fontsize=12, ha="right", va="center", clip_on=False)
    ax_rgb_up.text(
        -0.03,
        0.5,
        "up",
        transform=ax_rgb_up.transAxes,
        **text_kwargs,
    )
    ax_rgb_dn.text(
        -0.03,
        0.5,
        "low",
        transform=ax_rgb_dn.transAxes,
        **text_kwargs,
    )

    ticks_used = render_colorbar_axis(
        fig, ax_cbar, im, show=show_colorbar, colorbar_mode=colorbar_mode, fixed_ticks=fixed_ticks
    )

    fig.subplots_adjust(left=0.03, right=0.97, top=0.96, bottom=0.04)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)

    _ = chm_preview_roi
    if multi_rgb_path is not None and multi_chm_path is not None:
        save_multi_l5_2_rgb_chm(
            rgb_up,
            chm_up,
            rgb_down,
            chm_down,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            show_colorbar,
        )
    return ticks_used


def _draw_l5_3_roi_circles(
    ax,
    rgb: np.ndarray,
    centers_rc: Dict[str, Tuple[int, int]],
    r_in: int,
) -> None:
    H, W = rgb.shape[:2]
    for k, (r, c) in centers_rc.items():
        circ = mpatches.Circle((c, r), radius=r_in, fill=False, edgecolor="red", linewidth=2.0)
        ax.add_patch(circ)
        label_x = min(c + r_in + 3, W - 5)
        ax.text(label_x, r, k, color="red", fontsize=12, weight="bold", va="center")


def render_preview_l5_3(
    rgb: np.ndarray,
    chm_m: np.ndarray,
    centers_rc: Dict[str, Tuple[int, int]],
    r_in: int,
    vmin: float,
    vmax: float,
    out_path: Path,
    show_colorbar: bool,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    multi_rgb_path: Optional[Path] = None,
    multi_chm_path: Optional[Path] = None,
    colorbar_mode: str = "normal",
    fixed_ticks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(
        1,
        3,
        figsize=(11, 5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )
    ax_rgb, ax_chm, ax_cbar = axs
    ax_rgb.imshow(np.clip(rgb, 0, 1))
    if not no_title:
        ax_rgb.set_title("RGB", fontsize=12)
    ax_rgb.axis("off")
    im = ax_chm.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_chm.set_title("CHM", fontsize=12)
    ax_chm.axis("off")

    H, W = rgb.shape[:2]
    for k, (r, c) in centers_rc.items():
        circ = mpatches.Circle((c, r), radius=r_in, fill=False, edgecolor="red", linewidth=2.0)
        ax_rgb.add_patch(circ)
        label_x = min(c + r_in + 3, W - 5)
        ax_rgb.text(label_x, r, k, color="red", fontsize=12, weight="bold", va="center")
        if chm_preview_roi:
            ax_chm.add_patch(
                mpatches.Circle((c, r), radius=r_in, fill=False, edgecolor="red", linewidth=2.0)
            )
            ax_chm.text(label_x, r, k, color="red", fontsize=12, weight="bold", va="center")

    ticks_used = render_colorbar_axis(
        fig, ax_cbar, im, show=show_colorbar, colorbar_mode=colorbar_mode, fixed_ticks=fixed_ticks
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.05)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    normalize_preview_png(out_path, PREVIEW_TARGET_SIZE)

    if multi_rgb_path is not None and multi_chm_path is not None:
        save_multi_rgb_chm_3col(
            rgb,
            chm_m,
            vmin,
            vmax,
            cmap,
            no_title,
            multi_rgb_path,
            multi_chm_path,
            title_fs=12,
            draw_rgb_extra=lambda ax: _draw_l5_3_roi_circles(ax, rgb, centers_rc, r_in),
            draw_chm_extra=(
                (lambda ax: _draw_l5_3_roi_circles(ax, rgb, centers_rc, r_in))
                if chm_preview_roi
                else None
            ),
        )
    return ticks_used


def _rel_to_data_root(data_root: Path, p: Path) -> str:
    try:
        return str(p.relative_to(data_root))
    except ValueError:
        return str(p)


def load_l5_config(cfg_path: Path) -> Dict[str, Any]:
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_l5_1(
    chips: List[ChipRow],
    data_root: Path,
    out_dir: Path,
    cfg: Dict[str, Any],
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    disable_rgb_ambiguity: bool = False,
    S_rgb_override: Optional[float] = None,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """Generate candidates and reference records for L5-1 (semantic and geometric fusion)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    rgb_dir = out_dir / "rgb"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    ablation_cmap_dirs = (
        {k: (out_dir / k) for k in ABLATION_CMAP_DIR_TO_NAME.keys()} if ablation else {}
    )
    preview_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    for p in ablation_cmap_dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l5_1.jsonl"

    rng = random.Random(seed)
    # Limit SGF to the three supported land-cover classes.
    pool = [c for c in chips if c.land_cover_name in ("forest", "shrubland", "water")]
    if not pool:
        raise SystemExit("L5-1 requires forest, shrubland or water chips in files.csv.")


    params = cfg["L5_1"]
    T_range = params["T_range"]
    delta_in = float(params.get("delta_in", 0.0))
    delta_out = float(params.get("delta_out", 0.0))
    S_rgb = float(params.get("S_rgb", 0.0)) if S_rgb_override is None else float(S_rgb_override)


    mean_cfg = {
        "t_veg": 0.20,
        "N_min": 100,
        # Follow the calibration mask definitions.
        "p_min_veg": 0.05,
        "p_min_water": 0.05,
        "t_ndwi_water": 0.20,
        "t_ndvi_water": 0.00,
        "t_nir_water": 0.25,
    }

    by_gt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in "ABCD"}
    targets = ["forest", "shrubland", "water"]

    max_trials = 60000 if n is None else max(2000, n * 200)

    pool_counts: Dict[str, int] = {"forest": 0, "shrubland": 0, "water": 0}
    for c in pool:
        if c.land_cover_name in pool_counts:
            pool_counts[c.land_cover_name] += 1

    print(
        f"[L5-1] pool={len(pool)} (forest/shrubland/water), target_n={n or 'No limit.'}, "
        f"max_trials={max_trials}, seed={seed}",
        flush=True,
    )
    print(f"[L5-1] pool_by_lc={pool_counts}", flush=True)
    print(
        f"[L5-1] T_range(forest)=[{T_range['forest']['T_low']:.3f},{T_range['forest']['T_high']:.3f}], "
        f"T_range(shrubland)=[{T_range['shrubland']['T_low']:.3f},{T_range['shrubland']['T_high']:.3f}], "
        f"T_range(water)=[{T_range['water']['T_low']:.3f},{T_range['water']['T_high']:.3f}]",
        flush=True,
    )
    print(
        f"[L5-1] delta_in={delta_in:.4f}, delta_out={delta_out:.4f}, "
        f"rgb_ambiguity={'OFF' if disable_rgb_ambiguity else 'ON'}"
        + (f", S_rgb={S_rgb:.4f}" if not disable_rgb_ambiguity else ""),
        flush=True,
    )


    fail = {
        "mean_h_none": 0,
        "unique_gt_fail": 0,
        "pos_delta_in_fail": 0,
        "missing_strong_distractors": 0,
        "neg_geo_far_fail": 0,
        "rgb_ambiguity_fail": 0,
        "empty_chm_vals": 0,
        "other": 0,
    }
    for trial in range(max_trials):
        if trial == 0 or (trial + 1) % 200 == 0:
            print(
                f"[L5-1] tried={trial+1}/{max_trials}, collected(A/B/C/D)="
                f"{len(by_gt['A'])}/{len(by_gt['B'])}/{len(by_gt['C'])}/{len(by_gt['D'])}",
                flush=True,
            )
        x = rng.choice(targets)

        opts = rng.sample(pool, 4)
        opt_keys = ["A", "B", "C", "D"]
        per_opt: Dict[str, Dict[str, Any]] = {}
        rgbs: Dict[str, np.ndarray] = {}
        chms: Dict[str, np.ndarray] = {}

        ok_flags: Dict[str, bool] = {}
        sem_flags: Dict[str, bool] = {}
        geo_flags: Dict[str, bool] = {}

        chm_vals_all: List[np.ndarray] = []
        success = True
        for k, chip in zip(opt_keys, opts):
            chm_m, chm_ds = read_chm_meters(chip.chm_path)
            rgb, valid, nir, g = read_naip_rgbn_mask_warp_to_chm(chip.naip_path, chm_ds)
            chm_ds.close()
            if rgb.shape[0] != CHM_SIZE or rgb.shape[1] != CHM_SIZE or chm_m.shape != (CHM_SIZE, CHM_SIZE):
                success = False
                break
            lc = chip.land_cover_name
            if lc is None:
                success = False
                break
            mean_h = compute_mean_h_for_land_cover(chm_m, rgb, nir, g, valid, lc, mean_cfg)
            if mean_h is None:
                fail["mean_h_none"] += 1
                success = False
                break

            Tr = T_range[x]
            t_low = float(Tr["T_low"])
            t_high = float(Tr["T_high"])
            cond_sem = (lc == x)

            cond_geo = (t_low <= mean_h <= t_high)
            sem_flags[k] = cond_sem
            geo_flags[k] = cond_geo
            ok_flags[k] = cond_sem and cond_geo

            per_opt[k] = {
                "lc": lc,
                "mean_h_m": round(float(mean_h), 6),
                "cond_sem": bool(cond_sem),
                "cond_geo": bool(cond_geo),
                "ok": bool(cond_sem and cond_geo),
            }
            rgbs[k] = rgb
            chms[k] = chm_m.astype(np.float32)
            chm_vals_all.append(chm_m)

        if not success:
            continue
        # Require a unique answer.
        oks = [k for k in opt_keys if ok_flags.get(k)]
        if len(oks) != 1:
            fail["unique_gt_fail"] += 1
            continue
        gt = oks[0]

        t_low = float(T_range[x]["T_low"])
        t_high = float(T_range[x]["T_high"])
        mh_gt = float(per_opt[gt]["mean_h_m"])
        if not (t_low + delta_in <= mh_gt <= t_high - delta_in):
            fail["pos_delta_in_fail"] += 1
            continue


        has_sem_ok_geo_bad = any(sem_flags[k] and (not geo_flags[k]) for k in opt_keys if k != gt)  # A Type
        has_geo_ok_sem_bad = any((not sem_flags[k]) and geo_flags[k] for k in opt_keys if k != gt)  # B Type
        if x in ("forest", "shrubland"):
            if not has_sem_ok_geo_bad:
                fail["missing_strong_distractors"] += 1
                continue
        else:
            if not (has_geo_ok_sem_bad or has_sem_ok_geo_bad):
                fail["missing_strong_distractors"] += 1
                continue


        if not disable_rgb_ambiguity:
            f_gt = rgb_hist_feature(rgbs[gt], bins=8)

            if not any(cosine_sim(f_gt, rgb_hist_feature(rgbs[k], bins=8)) >= S_rgb for k in opt_keys if k != gt):
                fail["rgb_ambiguity_fail"] += 1
                continue


        all_vals = np.concatenate([xv[np.isfinite(xv)].reshape(-1) for xv in chm_vals_all if np.any(np.isfinite(xv))], axis=0)
        if all_vals.size == 0:
            fail["empty_chm_vals"] += 1
            continue
        vmin = float(np.percentile(all_vals, 1))
        vmax = float(np.percentile(all_vals, 99))
        if vmax <= vmin:
            vmax = vmin + 1.0


        evidence = {
            "target": {"x": x, "T_range_m": [float(T_range[x]["T_low"]), float(T_range[x]["T_high"])]},
            "per_option": per_opt,
            "gt": gt,
        }
        rec = {
            "chm_path": "",
            "naip_path": "",
            "evidence_gt": evidence,
            "options": [
                {"key": "A", "text": "upper left"},
                {"key": "B", "text": "upper right"},
                {"key": "C", "text": "lower left"},
                {"key": "D", "text": "lower right"},
            ],
            "gt": gt,
        }
        by_gt[gt].append(
            {
                "rec": rec,
                "chips": opts,
                "rgbs": rgbs,
                "chms": chms,
                "vmin": vmin,
                "vmax": vmax,
            }
        )

        if n is not None and n > 0:
            target_per = max(1, n // 4)
            if min(len(by_gt[k]) for k in "ABCD") >= target_per:
                print(f"[L5-1] Reached the minimum per group ({target_per}), stopping sampling", flush=True)
                break

    # Balance the sampled candidates.
    target_per = max(1, (n or 999999) // 4)
    chosen: List[Dict[str, Any]] = []
    for k in "ABCD":
        rng.shuffle(by_gt[k])
        chosen.extend(by_gt[k][:target_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    with gt_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(chosen):
            if idx == 0 or (idx + 1) % 10 == 0 or idx == len(chosen) - 1:
                print(f"[L5-1] writing {idx+1}/{len(chosen)} -> {gt_path.name}", flush=True)
            base = dict(item["rec"])
            gt_key = base["gt"]
            chip_map = {k: c for k, c in zip(["A", "B", "C", "D"], item["chips"])}
            chm_path = _rel_to_data_root(data_root, chip_map[gt_key].chm_path)
            naip_path = _rel_to_data_root(data_root, chip_map[gt_key].naip_path)
            ev = dict(base["evidence_gt"])
            # Store the evidence used during construction.
            ev.pop("gt", None)
            ev["per_option_paths"] = {

                "image_size": [CHM_SIZE, CHM_SIZE],
                **{
                    k: {
                        "chm_path": _rel_to_data_root(data_root, chip_map[k].chm_path),
                        "naip_path": _rel_to_data_root(data_root, chip_map[k].naip_path),
                    }
                    for k in ["A", "B", "C", "D"]
                },
            }
            rec = {
                "id": f"l5_1_{idx}",
                "chm_path": chm_path,
                "naip_path": naip_path,
                "evidence_gt": ev,
                "options": base["options"],
                "gt": base["gt"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


            gap = max(1, (CHM_SIZE // 16) * 2)
            tile = CHM_SIZE
            mos_h = 2 * tile + gap
            mos_w = 2 * tile + gap
            rgb_mos = np.ones((mos_h, mos_w, 3), dtype=np.float32)
            rgb_mos[0:tile, 0:tile] = item["rgbs"]["A"]
            rgb_mos[0:tile, tile + gap : tile + gap + tile] = item["rgbs"]["B"]
            rgb_mos[tile + gap : tile + gap + tile, 0:tile] = item["rgbs"]["C"]
            rgb_mos[tile + gap : tile + gap + tile, tile + gap : tile + gap + tile] = item["rgbs"]["D"]


            pad_rgb_title = L5_RGB_FIG_TITLE_PAD_PX
            pad_y = CHM_SIZE // 16
            pad_x = CHM_SIZE // 16       # White Side, Left and Right
            pad_bottom = CHM_SIZE // 8   # The bottom white side is bigger. Make sure the letters are empty below.
            top0 = pad_rgb_title + pad_y
            canvas_h = top0 + mos_h + pad_bottom
            canvas_w = mos_w + 2 * pad_x
            canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.float32)
            canvas[top0 : top0 + mos_h, pad_x : pad_x + mos_w, :] = rgb_mos

            rgb_out = rgb_dir / f"{rec['id']}.png"
            fig_rgb = plt.figure(figsize=(canvas_w / 100.0, canvas_h / 100.0), dpi=160)
            ax_rgb = fig_rgb.add_axes([0.0, 0.0, 1.0, 1.0])
            ax_rgb.imshow(np.clip(canvas, 0.0, 1.0))
            ax_rgb.axis("off")
            ax_rgb.text(
                canvas_w * 0.5,
                pad_rgb_title * 0.8,
                "RGB",
                **L5_RGB_FIG_TITLE_TEXT_KW,
            )
            text_kwargs = dict(color="black", fontsize=12, ha="center", va="top")
            # Upper row.
            ax_rgb.text(pad_x + tile * 0.5, top0 + tile + 4, "A", **text_kwargs)
            ax_rgb.text(pad_x + tile + gap + tile * 0.5, top0 + tile + 4, "B", **text_kwargs)

            ax_rgb.text(pad_x + tile * 0.5, top0 + tile + gap + tile + 4, "C", **text_kwargs)
            ax_rgb.text(
                pad_x + tile + gap + tile * 0.5,
                top0 + tile + gap + tile + 4,
                "D",
                **text_kwargs,
            )
            fig_rgb.savefig(rgb_out, dpi=160)
            plt.close(fig_rgb)

            preview_ticks = render_preview_l5_1(
                item["rgbs"],
                item["chms"],
                item["vmin"],
                item["vmax"],
                preview_dir / f"{rec['id']}.png",
                show_colorbar=True,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / f"{rec['id']}.png",
                multi_chm_path=multi_chm_dir / f"{rec['id']}.png",
            )
            if ablation and legend_dirs is not None:
                sample_png = f"{rec['id']}.png"
                render_preview_l5_1(
                    item["rgbs"],
                    item["chms"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend2"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="blank",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_1(
                    item["rgbs"],
                    item["chms"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_1"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_shift_plus2",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_1(
                    item["rgbs"],
                    item["chms"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_2"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x1_5",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_1(
                    item["rgbs"],
                    item["chms"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_3"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x2",
                    fixed_ticks=preview_ticks,
                )
                for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
                    render_preview_l5_1(
                        item["rgbs"],
                        item["chms"],
                        item["vmin"],
                        item["vmax"],
                        ablation_cmap_dirs[folder_name] / sample_png,
                        show_colorbar=True,
                        no_title=no_title,
                        cmap=cmap_name,
                        chm_preview_roi=chm_preview_roi,
                    )
    print(
        f"[L5-1] done: {len(chosen)} samples -> {gt_path}; previews -> {preview_dir}; rgb -> {rgb_dir}",
        flush=True,
    )
    if len(chosen) == 0:

        print(f"[L5-1] NOTE: 0 samples collected. fail_reasons={fail}", flush=True)


def build_l5_2(
    chips: List[ChipRow],
    data_root: Path,
    out_dir: Path,
    cfg: Dict[str, Any],
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """Generate candidates and reference records for L5-2 (canopy maturity discrimination)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    rgb_dir = out_dir / "rgb"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    ablation_cmap_dirs = (
        {k: (out_dir / k) for k in ABLATION_CMAP_DIR_TO_NAME.keys()} if ablation else {}
    )
    preview_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    for p in ablation_cmap_dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l5_2.jsonl"

    rng = random.Random(seed)

    params = cfg["L5_3"]
    T_range = params["T_range"]
    K_T = int(params["K_T"])
    P_HIGH = float(params["P_HIGH"])
    P_LOW = float(params["P_LOW"])
    S_rgb_pair = float(params["S_rgb_pair"])

    pool = [c for c in chips if c.land_cover_name in ("forest", "shrubland")]
    if len(pool) < 20:
        raise SystemExit("L5-2 requires more forest or shrubland chips.")

    mean_cfg = {
        "t_veg": 0.20,
        "N_min": 100,
        "p_min_veg": 0.05,
        "p_min_water": 0.05,
        "t_ndwi_water": 0.20,
        "t_ndvi_water": 0.00,
        "t_nir_water": 0.25,
    }

    def geo_score(mean_h: float, lc: str) -> float:
        Tr = T_range[lc]
        t_low = float(Tr["T_low"])
        t_high = float(Tr["T_high"])
        if K_T <= 1:
            Tset = [t_low]
        else:
            Tset = np.linspace(t_low, t_high, K_T, endpoint=bool(cfg["global"]["linspace_includes_end"]))
        # operator fixed to ">"
        wins = [(1.0 if (mean_h > float(t)) else 0.0) for t in Tset]
        return float(np.mean(wins)) if wins else 0.0

    def classify(chip: ChipRow, mean_h: float) -> Optional[Dict[str, Any]]:
        lc = chip.land_cover_name
        if lc not in ("forest", "shrubland"):
            return None
        gs = geo_score(mean_h, lc)
        is_high = gs >= P_HIGH
        is_low = gs <= P_LOW
        if not (is_high or is_low):
            return None
        if lc == "forest" and is_high:
            tname = "mature high-canopy forest"
        elif lc == "forest" and is_low:
            tname = "young forest"
        elif lc == "shrubland" and is_low:
            tname = "low-stature shrubland"
        else:
            return None
        return {
            "land_cover": lc,
            "mean_h_m": float(mean_h),
            "geo_score": float(gs),
            "is_high": bool(is_high),
            "is_low": bool(is_low),
            "type": tname,
        }

    targets = ["mature high-canopy forest", "young forest", "low-stature shrubland"]
    by_target_gt: Dict[str, Dict[str, List[Dict[str, Any]]]] = {t: {"A": [], "B": []} for t in targets}

    max_trials = 120000 if n is None else max(5000, n * 300)
    print(
        f"[L5-2] pool={len(pool)} (forest/shrubland), target_n={n or 'No limit.'}, max_trials={max_trials}, seed={seed}",
        flush=True,
    )
    print(
        f"[L5-2] K_T={K_T}, P_HIGH={P_HIGH:.2f}, P_LOW={P_LOW:.2f}, S_rgb_pair={S_rgb_pair:.4f}",
        flush=True,
    )
    for trial in range(max_trials):
        if trial == 0 or (trial + 1) % 300 == 0:
            a = {t: len(by_target_gt[t]["A"]) for t in targets}
            b = {t: len(by_target_gt[t]["B"]) for t in targets}
            print(
                f"[L5-2] tried={trial+1}/{max_trials}, collected A={a}, B={b}",
                flush=True,
            )
        target = rng.choice(targets)

        c1, c2 = rng.sample(pool, 2)
        # Load both candidate images.
        chm1, ds1 = read_chm_meters(c1.chm_path)
        rgb1, v1, nir1, g1 = read_naip_rgbn_mask_warp_to_chm(c1.naip_path, ds1)
        ds1.close()
        chm2, ds2 = read_chm_meters(c2.chm_path)
        rgb2, v2, nir2, g2 = read_naip_rgbn_mask_warp_to_chm(c2.naip_path, ds2)
        ds2.close()
        if rgb1.shape[:2] != (CHM_SIZE, CHM_SIZE) or rgb2.shape[:2] != (CHM_SIZE, CHM_SIZE):
            continue
        lc1 = c1.land_cover_name
        lc2 = c2.land_cover_name
        if lc1 is None or lc2 is None:
            continue
        mh1 = compute_mean_h_for_land_cover(chm1, rgb1, nir1, g1, v1, lc1, mean_cfg)
        mh2 = compute_mean_h_for_land_cover(chm2, rgb2, nir2, g2, v2, lc2, mean_cfg)
        if mh1 is None or mh2 is None:
            continue
        info1 = classify(c1, mh1)
        info2 = classify(c2, mh2)
        if info1 is None or info2 is None:
            continue
        is_t1 = info1["type"] == target
        is_t2 = info2["type"] == target
        if is_t1 == is_t2:
            continue  # It has to happen. target
        # Check visual similarity between candidates.
        sim = cosine_sim(rgb_hist_feature(rgb1, bins=8), rgb_hist_feature(rgb2, bins=8))
        if sim < S_rgb_pair:
            continue


        if rng.random() < 0.5:
            up = (c1, rgb1, chm1, info1, is_t1)
            dn = (c2, rgb2, chm2, info2, is_t2)
        else:
            up = (c2, rgb2, chm2, info2, is_t2)
            dn = (c1, rgb1, chm1, info1, is_t1)
        gt = "A" if up[4] else "B"

        # Use the same color limits for both CHM panels.
        vals = np.concatenate(
            [up[2][np.isfinite(up[2])].reshape(-1), dn[2][np.isfinite(dn[2])].reshape(-1)], axis=0
        )
        if vals.size == 0:
            continue
        vmin = float(np.percentile(vals, 1))
        vmax = float(np.percentile(vals, 99))
        if vmax <= vmin:
            vmax = vmin + 1.0

        evidence = {
            "target": target,
            "rgb_hist_cosine": round(float(sim), 6),
            "per_option": {
                "A": {**{k: up[3][k] for k in ["land_cover", "mean_h_m", "geo_score", "is_high", "is_low", "type"]}, "is_target": bool(up[4])},
                "B": {**{k: dn[3][k] for k in ["land_cover", "mean_h_m", "geo_score", "is_high", "is_low", "type"]}, "is_target": bool(dn[4])},
            },
            "gt": gt,
        }
        rec = {


            "chm_path": _rel_to_data_root(data_root, up[0].chm_path) if gt == "A" else _rel_to_data_root(data_root, dn[0].chm_path),
            "naip_path": _rel_to_data_root(data_root, up[0].naip_path) if gt == "A" else _rel_to_data_root(data_root, dn[0].naip_path),
            "evidence_gt": evidence,
            "options": [{"key": "A", "text": "Up"}, {"key": "B", "text": "Bottom"}],
            "gt": gt,
        }

        # Store the panel dimensions as [height, width].

        h_img, w_img, _ = up[1].shape
        rec["evidence_gt"]["per_option_paths"] = {
            "image_size": [int(h_img), int(w_img)],
            "up": {
                "chm_path": _rel_to_data_root(data_root, up[0].chm_path),
                "naip_path": _rel_to_data_root(data_root, up[0].naip_path),
            },
            "low": {
                "chm_path": _rel_to_data_root(data_root, dn[0].chm_path),
                "naip_path": _rel_to_data_root(data_root, dn[0].naip_path),
            },
        }
        by_target_gt[target][gt].append(
            {
                "rec": rec,
                "rgb_up": up[1],
                "chm_up": up[2],
                "rgb_dn": dn[1],
                "chm_dn": dn[2],
                "vmin": vmin,
                "vmax": vmax,
            }
        )

        if n is not None and n > 0:

            per_target = max(1, n // 3)
            if all(
                min(len(by_target_gt[t]["A"]), len(by_target_gt[t]["B"])) >= max(1, per_target // 2)
                for t in targets
            ):
                print("[L5-2] Three categories are met target It’s... A/B Balance collection threshold, early end of sampling", flush=True)
                break

    # Balance by target class.
    per_target_total = (n or 999999) // 3
    if per_target_total <= 0:
        per_target_total = 999999
    chosen: List[Dict[str, Any]] = []
    for t in targets:
        A_list = by_target_gt[t]["A"]
        B_list = by_target_gt[t]["B"]
        rng.shuffle(A_list)
        rng.shuffle(B_list)
        per_side = max(1, per_target_total // 2)
        sub = A_list[:per_side] + B_list[:per_side]
        rng.shuffle(sub)
        chosen.extend(sub[: per_target_total if per_target_total < 999999 else len(sub)])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    with gt_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(chosen):
            if idx == 0 or (idx + 1) % 10 == 0 or idx == len(chosen) - 1:
                print(f"[L5-2] writing {idx+1}/{len(chosen)} -> {gt_path.name}", flush=True)
            base = dict(item["rec"])
            ev = dict(base["evidence_gt"])
            ev.pop("gt", None)
            rec = {
                "id": f"l5_2_{idx}",
                "chm_path": base["chm_path"],
                "naip_path": base["naip_path"],
                "evidence_gt": ev,
                "options": base["options"],
                "gt": base["gt"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


            rgb_up = item["rgb_up"]
            rgb_dn = item["rgb_dn"]
            h, w, _ = rgb_up.shape
            gap = max(1, CHM_SIZE // 16)
            inner_h = h * 2 + gap
            inner_w = w
            rgb_stack = np.ones((inner_h, inner_w, 3), dtype=np.float32)
            rgb_stack[:h, :, :] = rgb_up
            rgb_stack[h + gap : h + gap + h, :, :] = rgb_dn


            pad_rgb_title = L5_RGB_FIG_TITLE_PAD_PX
            pad_left = CHM_SIZE // 8
            pad_right = CHM_SIZE // 16
            pad_top = CHM_SIZE // 16 + pad_rgb_title
            pad_bottom = CHM_SIZE // 16
            canvas_h = inner_h + pad_top + pad_bottom
            canvas_w = inner_w + pad_left + pad_right
            canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.float32)
            canvas[pad_top : pad_top + inner_h, pad_left : pad_left + inner_w, :] = rgb_stack

            rgb_out = rgb_dir / f"{rec['id']}.png"
            fig_rgb = plt.figure(figsize=(canvas_w / 100.0, canvas_h / 100.0), dpi=160)
            ax_rgb = fig_rgb.add_axes([0.0, 0.0, 1.0, 1.0])
            ax_rgb.imshow(np.clip(canvas, 0.0, 1.0))
            ax_rgb.axis("off")
            ax_rgb.text(
                canvas_w * 0.5,
                pad_rgb_title * 0.8,
                "RGB",
                **L5_RGB_FIG_TITLE_TEXT_KW,
            )

            text_kwargs = dict(color="black", fontsize=10, ha="right", va="center")

            y_up = pad_top + h * 0.5

            y_low = pad_top + h + gap + h * 0.5

            x_label = pad_left * 0.8
            ax_rgb.text(x_label, y_up, "up", **text_kwargs)
            ax_rgb.text(x_label, y_low, "low", **text_kwargs)
            fig_rgb.savefig(rgb_out, dpi=160)
            plt.close(fig_rgb)

            preview_ticks = render_preview_l5_2(
                item["rgb_up"],
                item["chm_up"],
                item["rgb_dn"],
                item["chm_dn"],
                item["vmin"],
                item["vmax"],
                preview_dir / f"{rec['id']}.png",
                show_colorbar=True,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / f"{rec['id']}.png",
                multi_chm_path=multi_chm_dir / f"{rec['id']}.png",
            )
            if ablation and legend_dirs is not None:
                sample_png = f"{rec['id']}.png"
                render_preview_l5_2(
                    item["rgb_up"],
                    item["chm_up"],
                    item["rgb_dn"],
                    item["chm_dn"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend2"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="blank",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_2(
                    item["rgb_up"],
                    item["chm_up"],
                    item["rgb_dn"],
                    item["chm_dn"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_1"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_shift_plus2",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_2(
                    item["rgb_up"],
                    item["chm_up"],
                    item["rgb_dn"],
                    item["chm_dn"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_2"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x1_5",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_2(
                    item["rgb_up"],
                    item["chm_up"],
                    item["rgb_dn"],
                    item["chm_dn"],
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_3"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x2",
                    fixed_ticks=preview_ticks,
                )
                for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
                    render_preview_l5_2(
                        item["rgb_up"],
                        item["chm_up"],
                        item["rgb_dn"],
                        item["chm_dn"],
                        item["vmin"],
                        item["vmax"],
                        ablation_cmap_dirs[folder_name] / sample_png,
                        show_colorbar=True,
                        no_title=no_title,
                        cmap=cmap_name,
                        chm_preview_roi=chm_preview_roi,
                    )
    print(
        f"[L5-2] done: {len(chosen)} samples -> {gt_path}; previews -> {preview_dir}; rgb -> {rgb_dir}",
        flush=True,
    )


def build_l5_3(
    chips: List[ChipRow],
    data_root: Path,
    out_dir: Path,
    cfg: Dict[str, Any],
    n: Optional[int],
    seed: int,
    no_title: bool,
    cmap: str = DEFAULT_CMAP,
    chm_preview_roi: bool = False,
    ablation: bool = False,
) -> None:
    """Generate OSP candidate sites and apply the structural and water filters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    rgb_dir = out_dir / "rgb"
    multi_rgb_dir = out_dir / "multi_image" / "rgb"
    multi_chm_dir = out_dir / "multi_image" / "chm"
    legend_dirs = _prepare_legend_dirs(out_dir, enabled=ablation)
    ablation_cmap_dirs = (
        {k: (out_dir / k) for k in ABLATION_CMAP_DIR_TO_NAME.keys()} if ablation else {}
    )
    preview_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_rgb_dir.mkdir(parents=True, exist_ok=True)
    multi_chm_dir.mkdir(parents=True, exist_ok=True)
    for p in ablation_cmap_dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "gt_l5_3.jsonl"

    rng = random.Random(seed)

    params = cfg["L5_4"]
    r_in = int(params["r_in"])
    R_out_min = int(params["R_out_min"])
    R_out_max = int(params["R_out_max"])
    K_R = int(params["K_R"])
    M_sep = int(params["M_sep"])
    T_open = float(params["T_open"])
    T_shelter = float(params["T_shelter"])
    water_cfg = params["water"]
    P_water_hard = float(water_cfg["P_water_hard"])
    P_water_trap = float(water_cfg["P_water_trap"])
    P_water_ok = float(water_cfg["P_water_ok"])
    T_ndwi = [float(x) for x in water_cfg["T_ndwi"]]
    t_nir = float(water_cfg["t_nir"])
    P_win = float(params["stability"]["P_win"])
    delta_score = float(params["stability"]["delta_score"])


    pool = list(chips)
    if not pool:
        raise SystemExit("L5-3 has no candidate chips.")

    by_gt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in "ABC"}
    R_set = np.linspace(R_out_min, R_out_max, K_R).astype(int).tolist()
    max_trials = 120000 if n is None else max(3000, n * 300)
    print(
        f"[L5-3] pool={len(pool)}, target_n={n or 'No limit.'}, max_trials={max_trials}, seed={seed}",
        flush=True,
    )
    print(
        f"[L5-3] r_in={r_in}, R_out=[{R_out_min},{R_out_max}] K_R={K_R}, M_sep={M_sep}, "
        f"T_open={T_open:.3f}, T_shelter={T_shelter:.3f}",
        flush=True,
    )
    print(
        f"[L5-3] water: P_hard={P_water_hard:.3f}, P_trap={P_water_trap:.3f}, P_ok={P_water_ok:.3f}, "
        f"T_ndwi={T_ndwi}, t_nir={t_nir:.3f}, stability: P_win={P_win:.2f}, delta_score={delta_score:.2f}",
        flush=True,
    )

    fail = {
        "nir_missing": 0,
        "shape_mismatch": 0,
        "valid_ratio_fail": 0,
        "sample_centers_fail": 0,
        "water_frac_none": 0,
        "no_trap": 0,
        "metrics_invalid": 0,
        "all_invalid_by_water": 0,
        "best_not_water_ok": 0,
        "trap_open_rank_fail": 0,
        "margin_fail": 0,
    }

    def sample_centers() -> Optional[Dict[str, Tuple[int, int]]]:
        # Sampling uses (row, column) internally. The exported coordinates are reversed.


        min_sep = 2 * r_in + M_sep  # Just don’t overlap in the inner circle.
        margin = max(r_in + 2, (CHM_SIZE - 1) // 2 - min_sep)
        margin = min(margin, R_out_max + 2)  # Still trying to keep the outer circle from crossing.
        H = W = CHM_SIZE
        if margin <= 0 or margin * 2 >= H:
            return None
        centers: Dict[str, Tuple[int, int]] = {}
        for k in "ABC":
            for _ in range(200):
                r = rng.randint(margin, H - margin - 1)
                c = rng.randint(margin, W - margin - 1)
                ok = True
                for (r0, c0) in centers.values():
                    if (r - r0) ** 2 + (c - c0) ** 2 < min_sep ** 2:
                        ok = False
                        break
                if ok:
                    centers[k] = (r, c)
                    break
            if k not in centers:
                return None
        return centers

    for trial in range(max_trials):
        if trial == 0 or (trial + 1) % 300 == 0:
            print(
                f"[L5-3] tried={trial+1}/{max_trials}, collected(A/B/C)="
                f"{len(by_gt['A'])}/{len(by_gt['B'])}/{len(by_gt['C'])}",
                flush=True,
            )
        chip = rng.choice(pool)
        chm_m, chm_ds = read_chm_meters(chip.chm_path)
        rgb, valid, nir, g = read_naip_rgbn_mask_warp_to_chm(chip.naip_path, chm_ds)
        chm_ds.close()
        if nir is None:
            fail["nir_missing"] += 1
            continue
        if rgb.shape[:2] != (CHM_SIZE, CHM_SIZE) or chm_m.shape != (CHM_SIZE, CHM_SIZE):
            fail["shape_mismatch"] += 1
            continue

        centers = sample_centers()
        if centers is None:
            fail["sample_centers_fail"] += 1
            continue


        valid_frac_rgb_roi = float(params.get("valid_frac_rgb_roi", 0.95))
        valid_frac_chm_roi = float(params.get("valid_frac_chm_roi", 0.95))
        H = W = CHM_SIZE
        roi_ok = True
        for rc in centers.values():

            in_mask = circle_mask(H, W, rc, r_in)
            ring_max_mask = ring_mask(H, W, rc, r_in, R_out_max)
            roi_mask = (in_mask | ring_max_mask)
            n_roi = int(roi_mask.sum())
            if n_roi == 0:
                roi_ok = False
                break
            rgb_valid_frac = float(((roi_mask & (valid == 1))).sum()) / float(n_roi)
            chm_valid_frac = float(((roi_mask & np.isfinite(chm_m))).sum()) / float(n_roi)
            if rgb_valid_frac < valid_frac_rgb_roi or chm_valid_frac < valid_frac_chm_roi:
                roi_ok = False
                break
        if not roi_ok:
            fail["valid_ratio_fail"] += 1
            continue


        wfrac: Dict[str, float] = {}
        for k, rc in centers.items():
            wf = water_frac_in_circle(rgb, nir, g, valid, rc, r_in, T_ndwi, t_nir)
            if wf is None:
                break
            wfrac[k] = float(wf)
        if len(wfrac) != 3:
            fail["water_frac_none"] += 1
            continue


        if max(wfrac.values()) < P_water_trap:
            fail["no_trap"] += 1
            continue


        M_valid = (valid == 1) & np.isfinite(chm_m)
        if int(M_valid.sum()) == 0:
            continue

        metrics: Dict[str, Dict[str, float]] = {}
        for k, rc in centers.items():
            in_m = circle_mask(CHM_SIZE, CHM_SIZE, rc, r_in) & M_valid
            if int(in_m.sum()) < 50:
                break
            in_vals = chm_m[in_m]
            in_mean = float(np.mean(in_vals))
            in_std = float(np.std(in_vals))

            frac_in_gt_open = float(np.mean(in_vals > T_open))


            ring_means = []
            ring_fracs = []
            for r_out in R_set:
                rm = ring_mask(CHM_SIZE, CHM_SIZE, rc, r_in, int(r_out)) & M_valid
                if int(rm.sum()) < 50:
                    continue
                rv = chm_m[rm]
                ring_means.append(float(np.mean(rv)))
                ring_fracs.append(float(np.mean(rv > T_shelter)))
            if not ring_means:
                break
            ring_mean = float(np.mean(ring_means))
            ring_frac_gt_shelter = float(np.mean(ring_fracs))

            metrics[k] = {
                "water_frac_in": float(wfrac[k]),
                "in_mean": in_mean,
                "in_std": in_std,
                "in_frac_gt_open": frac_in_gt_open,
                "ring_mean": ring_mean,
                "ring_frac_gt_shelter": ring_frac_gt_shelter,
            }
        if len(metrics) != 3:
            fail["metrics_invalid"] += 1
            continue


        invalid = {k: (metrics[k]["water_frac_in"] >= P_water_hard) for k in "ABC"}
        if all(invalid[k] for k in "ABC"):
            fail["all_invalid_by_water"] += 1
            continue


        # Normalize each structural feature across the three candidates.
        def norm_feature(name: str) -> Dict[str, float]:
            vals = [metrics[k][name] for k in "ABC"]
            mn, mx = min(vals), max(vals)
            if mx <= mn:
                return {k: 0.0 for k in "ABC"}
            return {k: (metrics[k][name] - mn) / (mx - mn) for k in "ABC"}

        n_in_mean = norm_feature("in_mean")
        n_in_std = norm_feature("in_std")
        n_in_frac = norm_feature("in_frac_gt_open")
        n_ring_mean = norm_feature("ring_mean")
        n_ring_frac = norm_feature("ring_frac_gt_shelter")

        camp_score: Dict[str, float] = {}
        for k in "ABC":
            if invalid[k]:
                camp_score[k] = -9999.0
                continue
            open_penalty = n_in_mean[k] + n_in_std[k] + n_in_frac[k]
            shelter_reward = n_ring_mean[k] + n_ring_frac[k]
            camp_score[k] = float(shelter_reward - open_penalty)

        best = max(camp_score.items(), key=lambda kv: kv[1])[0]

        if metrics[best]["water_frac_in"] > P_water_ok:
            fail["best_not_water_ok"] += 1
            continue
        # This legacy sampler ranks water-excluded candidates last for the trap check.
        open_penalties = {
            k: (n_in_mean[k] + n_in_std[k] + n_in_frac[k]) if not invalid[k] else 9999.0 for k in "ABC"
        }
        trap = max(metrics.items(), key=lambda kv: kv[1]["water_frac_in"])[0]
        if metrics[trap]["water_frac_in"] < P_water_trap:
            continue

        ranks = sorted(open_penalties.items(), key=lambda kv: kv[1])
        if trap not in [ranks[0][0], ranks[1][0]]:
            fail["trap_open_rank_fail"] += 1
            continue

        # Check the aggregate score margin. Excluded candidates have a sentinel score.
        sorted_scores = sorted(camp_score.items(), key=lambda kv: kv[1], reverse=True)
        if len(sorted_scores) < 2:
            continue
        margin = float(sorted_scores[0][1] - sorted_scores[1][1])
        if margin < delta_score:
            fail["margin_fail"] += 1
            continue
        win_rate_best = 1.0  # Legacy constant, not a measured win frequency across radii.
        if win_rate_best < P_win:
            continue

        # Use the current sample's height range.
        vmin, vmax = _chm_display_bounds(chm_m)

        evidence = {
            "roi": {
                "r_in": r_in,
                "r_out_range": [R_out_min, R_out_max],
                # Despite its name, centers_rc stores [column, row].
                "centers_rc": {k: [int(v[1]), int(v[0])] for k, v in centers.items()},
            },
            "metrics": {
                k: {
                    **{kk: round(float(vv), 6) for kk, vv in metrics[k].items()},
                    "invalid_by_water": bool(invalid[k]),
                    "camp_score": round(float(camp_score[k]), 6),
                }
                for k in "ABC"
            },
            "stability": {"best": best, "win_rate_best": round(float(win_rate_best), 6), "mean_margin": round(float(margin), 6)},
            "gt": best,
        }

        rec = {
            "chm_path": _rel_to_data_root(data_root, chip.chm_path),
            "naip_path": _rel_to_data_root(data_root, chip.naip_path),
            "evidence_gt": evidence,
            "options": [{"key": "A", "text": "A"}, {"key": "B", "text": "B"}, {"key": "C", "text": "C"}],
            "gt": best,
        }
        by_gt[best].append(
            {
                "rec": rec,
                "rgb": rgb,
                "chm": chm_m,
                "centers": centers,
                "vmin": vmin,
                "vmax": vmax,
            }
        )

        if n is not None and n > 0:
            target_per = max(1, n // 3)
            if min(len(by_gt[k]) for k in "ABC") >= target_per:
                print(f"[L5-3] Reached the minimum per group ({target_per}), stopping sampling", flush=True)
                break

    # Balance the answer positions.
    target_per = max(1, (n or 999999) // 3)
    chosen: List[Dict[str, Any]] = []
    for k in "ABC":
        rng.shuffle(by_gt[k])
        chosen.extend(by_gt[k][:target_per])
    rng.shuffle(chosen)
    if n is not None and n > 0:
        chosen = chosen[:n]

    with gt_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(chosen):
            if idx == 0 or (idx + 1) % 10 == 0 or idx == len(chosen) - 1:
                print(f"[L5-3] writing {idx+1}/{len(chosen)} -> {gt_path.name}", flush=True)
            base = dict(item["rec"])
            ev = dict(base["evidence_gt"])
            ev.pop("gt", None)
            rec = {
                "id": f"l5_3_{idx}",
                "chm_path": base["chm_path"],
                "naip_path": base["naip_path"],

                "image_size": [int(item["chm"].shape[0]), int(item["chm"].shape[1])],
                "evidence_gt": ev,
                "options": base["options"],
                "gt": base["gt"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            preview_ticks = render_preview_l5_3(
                item["rgb"],
                item["chm"],
                item["centers"],
                r_in,
                item["vmin"],
                item["vmax"],
                preview_dir / f"{rec['id']}.png",
                show_colorbar=True,
                no_title=no_title,
                cmap=cmap,
                chm_preview_roi=chm_preview_roi,
                multi_rgb_path=multi_rgb_dir / f"{rec['id']}.png",
                multi_chm_path=multi_chm_dir / f"{rec['id']}.png",
            )
            if ablation and legend_dirs is not None:
                sample_png = f"{rec['id']}.png"
                render_preview_l5_3(
                    item["rgb"],
                    item["chm"],
                    item["centers"],
                    r_in,
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend2"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="blank",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_3(
                    item["rgb"],
                    item["chm"],
                    item["centers"],
                    r_in,
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_1"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_shift_plus2",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_3(
                    item["rgb"],
                    item["chm"],
                    item["centers"],
                    r_in,
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_2"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x1_5",
                    fixed_ticks=preview_ticks,
                )
                render_preview_l5_3(
                    item["rgb"],
                    item["chm"],
                    item["centers"],
                    r_in,
                    item["vmin"],
                    item["vmax"],
                    legend_dirs["legend3_3"] / sample_png,
                    show_colorbar=True,
                    no_title=no_title,
                    cmap=cmap,
                    chm_preview_roi=chm_preview_roi,
                    colorbar_mode="tick_scale_x2",
                    fixed_ticks=preview_ticks,
                )
                for folder_name, cmap_name in ABLATION_CMAP_DIR_TO_NAME.items():
                    render_preview_l5_3(
                        item["rgb"],
                        item["chm"],
                        item["centers"],
                        r_in,
                        item["vmin"],
                        item["vmax"],
                        ablation_cmap_dirs[folder_name] / sample_png,
                        show_colorbar=True,
                        no_title=no_title,
                        cmap=cmap_name,
                        chm_preview_roi=chm_preview_roi,
                    )

            rgb_only_out = rgb_dir / f"{rec['id']}.png"
            rgb_panel = np.clip(item["rgb"], 0.0, 1.0)
            rgb_panel = rgb_panel[:CHM_SIZE, :CHM_SIZE, :]
            border = max(8, CHM_SIZE // 32)
            pad_rgb_title = L5_RGB_FIG_TITLE_PAD_PX
            rgb_b = np.pad(
                rgb_panel,
                ((border, border), (border, border), (0, 0)),
                mode="constant",
                constant_values=1.0,
            )
            hb, wb = rgb_b.shape[:2]
            canvas_h = pad_rgb_title + hb
            canvas_w = wb
            canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.float32)
            canvas[pad_rgb_title:, :, :] = rgb_b
            fig_rgb = plt.figure(figsize=(canvas_w / 100.0, canvas_h / 100.0), dpi=160)
            ax_rgb = fig_rgb.add_axes([0.0, 0.0, 1.0, 1.0])
            ax_rgb.imshow(canvas)
            ax_rgb.axis("off")
            ax_rgb.text(
                canvas_w * 0.5,
                pad_rgb_title * 0.8,
                "RGB",
                **L5_RGB_FIG_TITLE_TEXT_KW,
            )
            off_r = pad_rgb_title + border
            off_c = border
            for k, (r0, c0) in item["centers"].items():
                circ = mpatches.Circle(
                    (c0 + off_c, r0 + off_r),
                    radius=r_in,
                    fill=False,
                    edgecolor="red",
                    linewidth=1.0,
                )
                ax_rgb.add_patch(circ)
                label_x = min(c0 + off_c + r_in + 3, canvas_w - 5)
                ax_rgb.text(
                    label_x,
                    r0 + off_r,
                    k,
                    color="red",
                    fontsize=8,
                    weight="bold",
                    va="center",
                )
            fig_rgb.savefig(rgb_only_out, dpi=160)
            plt.close(fig_rgb)
    print(
        f"[L5-3] done: {len(chosen)} samples -> {gt_path}; previews -> {preview_dir}; rgb -> {rgb_dir}",
        flush=True,
    )
    if len(chosen) == 0:
        print(f"[L5-3] NOTE: 0 samples collected. fail_reasons={fail}", flush=True)


# CLI


def _abs_path(p: str) -> Path:
    return Path(p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    default_data = script_dir.parent / "data"
    default_files_csv = script_dir.parent / "docs/metadata/files.csv"
    default_cfg = script_dir.parent / "configs/l5_config.jsonl"
    default_out = default_data / "gt_l5_output"

    parser.add_argument("--data", type=_abs_path, default=default_data, help="Directory containing the source CHM and NAIP chips.")
    parser.add_argument("--files_csv", type=_abs_path, default=default_files_csv, help="CSV catalogue of source pairs.")
    parser.add_argument("--config", type=_abs_path, default=default_cfg, help="Path to the L5 parameter file.")
    parser.add_argument("--out_root", type=_abs_path, default=default_out, help="Destination for reference files and rendered images.")
    parser.add_argument("--n", type=int, default=None, help="Maximum number of examples per task.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_title", action="store_true", help="Omit titles from the rendered previews.")
    parser.add_argument("--cmap", type=str, default=DEFAULT_CMAP, choices=CMAP_CHOICES, help="Colormap for the rendered height layer.")
    parser.add_argument("--ablation", action="store_true", help="Render presentation variants using existing reference records.")
    parser.add_argument(
        "--chm_preview_roi",
        action="store_true",
        help="Select the CHM region shown in the preview.",
    )

    parser.add_argument(
        "--l5_1_disable_rgb_ambiguity",
        action="store_true",
        help="Disable the SGF visual similarity filter.",
    )
    parser.add_argument(
        "--l5_1_S_rgb",
        type=float,
        default=None,
        help="Override the SGF similarity threshold.",
    )

    sub = parser.add_subparsers(dest="task", required=True)
    for t in ["L5-1", "L5-2", "L5-3"]:
        sp = sub.add_parser(t.replace("-", "_").lower(), help=f"Generate Task {t}")
        sp.set_defaults(task=t)
    all_sp = sub.add_parser("all", help="One-time generation L5-1 to L5-3")
    all_sp.set_defaults(task="all")

    args = parser.parse_args()
    data_root: Path = args.data
    files_csv: Path = args.files_csv
    cfg_path: Path = args.config
    out_root: Path = args.out_root

    if not data_root.exists():
        raise SystemExit(f"Data Directory does not exist: {data_root}")
    if not files_csv.exists():
        raise SystemExit(f"files.csv Cannot initialise Evolution’s mail component.: {files_csv}")
    if not cfg_path.exists():
        raise SystemExit(f"configs/l5_config.jsonl Cannot initialise Evolution’s mail component.: {cfg_path}")

    cfg = load_l5_config(cfg_path)
    chips = load_chip_rows(files_csv, data_root, zone=10)
    if not chips:
        raise SystemExit("Could not get from files.csv Parsing any available samples (please check) data_root And Path Resolution Rules).")

    n = args.n
    seed = args.seed
    no_title = args.no_title
    cmap = getattr(args, "cmap", DEFAULT_CMAP) or DEFAULT_CMAP
    ablation = bool(getattr(args, "ablation", False))
    chm_preview_roi = bool(getattr(args, "chm_preview_roi", False))

    if args.task == "L5-1":
        build_l5_1(
            chips,
            data_root,
            out_root / "L5-1",
            cfg,
            n,
            seed,
            no_title,
            cmap=cmap,
            disable_rgb_ambiguity=bool(args.l5_1_disable_rgb_ambiguity),
            S_rgb_override=args.l5_1_S_rgb,
            chm_preview_roi=chm_preview_roi,
            ablation=ablation,
        )
    elif args.task == "L5-2":
        build_l5_2(chips, data_root, out_root / "L5-2", cfg, n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "L5-3":
        build_l5_3(chips, data_root, out_root / "L5-3", cfg, n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    elif args.task == "all":
        build_l5_1(
            chips,
            data_root,
            out_root / "L5-1",
            cfg,
            n,
            seed,
            no_title,
            cmap=cmap,
            disable_rgb_ambiguity=bool(args.l5_1_disable_rgb_ambiguity),
            S_rgb_override=args.l5_1_S_rgb,
            chm_preview_roi=chm_preview_roi,
            ablation=ablation,
        )
        build_l5_2(chips, data_root, out_root / "L5-2", cfg, n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
        build_l5_3(chips, data_root, out_root / "L5-3", cfg, n, seed, no_title, cmap=cmap, chm_preview_roi=chm_preview_roi, ablation=ablation)
    else:
        raise SystemExit(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()
