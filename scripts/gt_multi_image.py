#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare separate RGB and CHM views for the image-layout comparison."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


MULTI_IMAGE_SAVE_DPI = 160


_SUM_3COL = 1.0 + 1.0 + 0.06
_SUM_MAIN_CBAR = 1.0 + 0.06
FIG_W_SCALE_2COL_FROM_3COL = _SUM_MAIN_CBAR / _SUM_3COL

_SUM_4COL = 1.0 + 1.0 + 1.0 + 0.06
FIG_W_SCALE_RGB_FROM_4COL = _SUM_MAIN_CBAR / _SUM_4COL
FIG_W_SCALE_CHM_3MID_FROM_4COL = (1.0 + 1.0 + 0.06) / _SUM_4COL


MULTI_SUBPLOT_LEFT = 0.006
MULTI_SUBPLOT_RIGHT = 0.90
MULTI_SUBPLOT_TOP = 0.92
MULTI_SUBPLOT_BOTTOM = 0.05

MULTI_SUBPLOT_RIGHT_TALL = 0.91

MULTI_SUBPLOT_TOP_TALL = 0.97
MULTI_SUBPLOT_BOTTOM_TALL = 0.03

MULTI_SUBPLOT_LEFT_L52 = 0.1

L5_2_FIG_HEIGHT_IN = 9.0

MULTI_SUBPLOT_L43_LEFT = 0.045
MULTI_SUBPLOT_L43_RIGHT = 0.90
MULTI_SUBPLOT_L43_TOP = 0.97
MULTI_SUBPLOT_L43_BOTTOM = 0.03


def _save_multi_figure(fig: plt.Figure, path: Path) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=MULTI_IMAGE_SAVE_DPI,
        bbox_inches=None,
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )


def _pad_rgba_image_right_bottom(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:

    h, w = img.shape[:2]
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    if pad_h == 0 and pad_w == 0:
        return img
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    fill = 1.0 if np.issubdtype(img.dtype, np.floating) else 255
    return np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=fill)


def blank_colorbar_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def render_colorbar_axis(
    fig: plt.Figure,
    ax_cbar: plt.Axes,
    im,
    show: bool,
) -> None:
    if show:
        cb = fig.colorbar(im, cax=ax_cbar)
        cb.set_label("Height (m)")
        ax_cbar.yaxis.set_ticks_position("right")
        ax_cbar.yaxis.set_label_position("right")
    else:
        blank_colorbar_axis(ax_cbar)


def save_multi_rgb_chm_3col(
    rgb_aligned: np.ndarray,
    chm_m: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str,
    no_title: bool,
    out_rgb: Path,
    out_chm: Path,
    title_fs: int = 12,
    draw_rgb_extra: Optional[Callable[[plt.Axes], None]] = None,
    draw_chm_extra: Optional[Callable[[plt.Axes], None]] = None,
) -> None:

    out_rgb.parent.mkdir(parents=True, exist_ok=True)
    out_chm.parent.mkdir(parents=True, exist_ok=True)

    w2 = 11.0 * FIG_W_SCALE_2COL_FROM_3COL
    kw2 = dict(
        figsize=(w2, 5),
        dpi=MULTI_IMAGE_SAVE_DPI,
        gridspec_kw={"width_ratios": [1.0, 0.06], "wspace": 0.05},
    )


    fig1, axs1 = plt.subplots(1, 2, **kw2)
    ax_r, ax_cb = axs1
    ax_r.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_r.set_title("RGB", fontsize=title_fs)
    ax_r.axis("off")
    blank_colorbar_axis(ax_cb)
    if draw_rgb_extra is not None:
        draw_rgb_extra(ax_r)
    fig1.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig1, out_rgb)
    plt.close(fig1)


    fig2, axs2 = plt.subplots(1, 2, **kw2)
    ax_c, ax_cb2 = axs2
    im = ax_c.imshow(chm_m, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_c.set_title("CHM", fontsize=title_fs)
    ax_c.axis("off")
    if draw_chm_extra is not None:
        draw_chm_extra(ax_c)
    render_colorbar_axis(fig2, ax_cb2, im, show=True)
    fig2.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig2, out_chm)
    plt.close(fig2)


def save_multi_l4_3_rgb_chm(
    rgb: np.ndarray,
    chm_left: np.ndarray,
    chm_right: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str,
    no_title: bool,
    out_rgb: Path,
    out_chm: Path,
    title_fs: int = 12,
) -> None:

    out_rgb.parent.mkdir(parents=True, exist_ok=True)
    out_chm.parent.mkdir(parents=True, exist_ok=True)
    w_rgb = 13.0 * FIG_W_SCALE_RGB_FROM_4COL
    w_chm = 13.0 * FIG_W_SCALE_CHM_3MID_FROM_4COL
    kw_rgb = dict(
        figsize=(w_rgb, 5),
        dpi=MULTI_IMAGE_SAVE_DPI,
        gridspec_kw={"width_ratios": [1.0, 0.06], "wspace": 0.05},
    )
    kw_chm = dict(
        figsize=(w_chm, 5),
        dpi=MULTI_IMAGE_SAVE_DPI,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.06], "wspace": 0.05},
    )

    fig1, axs1 = plt.subplots(1, 2, **kw_rgb)
    ax_r, ax_cb = axs1
    ax_r.imshow(np.clip(rgb, 0, 1))
    if not no_title:
        ax_r.set_title("RGB", fontsize=title_fs)
    ax_r.axis("off")
    blank_colorbar_axis(ax_cb)
    fig1.subplots_adjust(
        left=MULTI_SUBPLOT_L43_LEFT,
        right=MULTI_SUBPLOT_L43_RIGHT,
        top=MULTI_SUBPLOT_L43_TOP,
        bottom=MULTI_SUBPLOT_L43_BOTTOM,
        wspace=0.05,
    )
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_rgb = Path(tf.name)
    try:
        _save_multi_figure(fig1, tmp_rgb)
    finally:
        plt.close(fig1)

    fig2, axs2 = plt.subplots(1, 3, **kw_chm)
    ax_l, ax_rr, ax_cb2 = axs2
    iml = ax_l.imshow(chm_left, vmin=vmin, vmax=vmax, cmap=cmap)
    ax_l.axis("off")
    imr = ax_rr.imshow(chm_right, vmin=vmin, vmax=vmax, cmap=cmap)
    ax_rr.axis("off")
    ax_l.text(
        0.5,
        -0.03,
        "left",
        ha="center",
        va="top",
        fontsize=title_fs,
        transform=ax_l.transAxes,
    )
    ax_rr.text(
        0.5,
        -0.03,
        "right",
        ha="center",
        va="top",
        fontsize=title_fs,
        transform=ax_rr.transAxes,
    )
    render_colorbar_axis(fig2, ax_cb2, imr, show=True)
    fig2.subplots_adjust(
        left=MULTI_SUBPLOT_L43_LEFT,
        right=MULTI_SUBPLOT_L43_RIGHT,
        top=MULTI_SUBPLOT_L43_TOP,
        bottom=MULTI_SUBPLOT_L43_BOTTOM,
        wspace=0.05,
    )
    if not no_title:
        fig2.canvas.draw()
        bbox_ll = ax_l.get_position()
        bbox_rr = ax_rr.get_position()
        x = (bbox_ll.x0 + bbox_rr.x1) * 0.5
        y = max(bbox_ll.y1, bbox_rr.y1) + 0.01
        fig2.text(x, y, "CHM", ha="center", va="bottom", fontsize=title_fs, transform=fig2.transFigure)
    _save_multi_figure(fig2, out_chm)
    plt.close(fig2)

    # Match the dimensions of the RGB and CHM outputs.
    rgb_arr = mpimg.imread(str(tmp_rgb))
    chm_arr = mpimg.imread(str(out_chm))
    th, tw = chm_arr.shape[:2]
    rgb_padded = _pad_rgba_image_right_bottom(rgb_arr, th, tw)
    plt.imsave(out_rgb, rgb_padded)
    try:
        tmp_rgb.unlink(missing_ok=True)
    except OSError:
        pass


def save_multi_l5_2_rgb_chm(
    rgb_up: np.ndarray,
    chm_up: np.ndarray,
    rgb_down: np.ndarray,
    chm_down: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str,
    no_title: bool,
    out_rgb: Path,
    out_chm: Path,
    show_colorbar: bool,
    title_fs: int = 12,
) -> None:

    out_rgb.parent.mkdir(parents=True, exist_ok=True)
    out_chm.parent.mkdir(parents=True, exist_ok=True)

    w_fig = 11.0 * FIG_W_SCALE_2COL_FROM_3COL
    fig1 = plt.figure(figsize=(w_fig, L5_2_FIG_HEIGHT_IN), dpi=MULTI_IMAGE_SAVE_DPI)
    gs1 = fig1.add_gridspec(2, 2, width_ratios=[1.0, 0.06], wspace=0.05, hspace=0.03)
    ax_ru = fig1.add_subplot(gs1[0, 0])
    ax_rd = fig1.add_subplot(gs1[1, 0])
    ax_cb = fig1.add_subplot(gs1[:, 1])
    for ax in (ax_ru, ax_rd):
        ax.axis("off")
    ax_ru.imshow(np.clip(rgb_up, 0, 1))
    ax_rd.imshow(np.clip(rgb_down, 0, 1))
    blank_colorbar_axis(ax_cb)
    if not no_title:
        ax_ru.set_title("RGB", fontsize=title_fs)
    text_kwargs = dict(color="black", fontsize=title_fs, ha="right", va="center", clip_on=False)
    ax_ru.text(-0.03, 0.5, "up", transform=ax_ru.transAxes, **text_kwargs)
    ax_rd.text(-0.03, 0.5, "low", transform=ax_rd.transAxes, **text_kwargs)
    fig1.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT_L52,
        right=MULTI_SUBPLOT_RIGHT_TALL,
        top=MULTI_SUBPLOT_TOP_TALL,
        bottom=MULTI_SUBPLOT_BOTTOM_TALL,
    )
    _save_multi_figure(fig1, out_rgb)
    plt.close(fig1)

    fig2 = plt.figure(figsize=(w_fig, L5_2_FIG_HEIGHT_IN), dpi=MULTI_IMAGE_SAVE_DPI)
    gs2 = fig2.add_gridspec(2, 2, width_ratios=[1.0, 0.06], wspace=0.05, hspace=0.03)
    ax_cu = fig2.add_subplot(gs2[0, 0])
    ax_cd = fig2.add_subplot(gs2[1, 0])
    ax_cb2 = fig2.add_subplot(gs2[:, 1])
    ax_cu.axis("off")
    ax_cd.axis("off")
    imu = ax_cu.imshow(chm_up, vmin=vmin, vmax=vmax, cmap=cmap)
    ax_cd.imshow(chm_down, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_cu.set_title("CHM", fontsize=title_fs)
    text_side = dict(color="black", fontsize=title_fs, ha="right", va="center", clip_on=False)
    ax_cu.text(-0.03, 0.5, "up", transform=ax_cu.transAxes, **text_side)
    ax_cd.text(-0.03, 0.5, "low", transform=ax_cd.transAxes, **text_side)
    render_colorbar_axis(fig2, ax_cb2, imu, show=show_colorbar)
    fig2.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT_L52,
        right=MULTI_SUBPLOT_RIGHT_TALL,
        top=MULTI_SUBPLOT_TOP_TALL,
        bottom=MULTI_SUBPLOT_BOTTOM_TALL,
    )
    _save_multi_figure(fig2, out_chm)
    plt.close(fig2)


def save_multi_l4_1_rgb_chm(
    rgb_aligned: np.ndarray,
    chm_canvas: np.ndarray,
    roi_boxes: Dict[str, List[int]],
    vmin: float,
    vmax: float,
    cmap: str,
    no_title: bool,
    out_rgb: Path,
    out_chm: Path,
    title_fs: int = 12,
) -> None:

    out_rgb.parent.mkdir(parents=True, exist_ok=True)
    out_chm.parent.mkdir(parents=True, exist_ok=True)
    w2 = 11.0 * FIG_W_SCALE_2COL_FROM_3COL
    kw = dict(
        figsize=(w2, 5),
        dpi=MULTI_IMAGE_SAVE_DPI,
        gridspec_kw={"width_ratios": [1.0, 0.06], "wspace": 0.05},
    )
    roi_lw = 2.0

    fig1, axs1 = plt.subplots(1, 2, **kw)
    ax_r, ax_cb = axs1
    ax_r.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_r.set_title("RGB", fontsize=title_fs)
    ax_r.axis("off")
    for label, box in roi_boxes.items():
        c0, r0, c1, r1 = box
        rect = mpatches.Rectangle(
            (c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="red", linewidth=roi_lw
        )
        ax_r.add_patch(rect)
        ax_r.text(
            c0, r0 - 4, label, color="red", fontsize=12, weight="bold", ha="left", va="bottom"
        )
    blank_colorbar_axis(ax_cb)
    fig1.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig1, out_rgb)
    plt.close(fig1)

    fig2, axs2 = plt.subplots(1, 2, **kw)
    ax_p, ax_cb2 = axs2
    im = ax_p.imshow(chm_canvas, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_p.set_title("CHM", fontsize=title_fs)
    ax_p.axis("off")
    render_colorbar_axis(fig2, ax_cb2, im, show=True)
    fig2.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig2, out_chm)
    plt.close(fig2)


def save_multi_l4_2_rgb_chm(
    rgb_aligned: np.ndarray,
    canvas: np.ndarray,
    roi_a_box: List[int],
    roi_size: int,
    gap: int,
    vmin: float,
    vmax: float,
    cmap: str,
    no_title: bool,
    out_rgb: Path,
    out_chm: Path,
    title_fs: int = 12,
) -> None:

    out_rgb.parent.mkdir(parents=True, exist_ok=True)
    out_chm.parent.mkdir(parents=True, exist_ok=True)
    w2 = 11.0 * FIG_W_SCALE_2COL_FROM_3COL
    kw = dict(
        figsize=(w2, 5),
        dpi=MULTI_IMAGE_SAVE_DPI,
        gridspec_kw={"width_ratios": [1.0, 0.06], "wspace": 0.05},
    )
    mosaic_h = 2 * roi_size + gap
    mosaic_w = 2 * roi_size + gap
    rgb_h, rgb_w = rgb_aligned.shape[:2]
    top = max(0, (rgb_h - mosaic_h) // 2)
    left = max(0, (rgb_w - mosaic_w) // 2)

    fig1, axs1 = plt.subplots(1, 2, **kw)
    ax_r, ax_cb = axs1
    ax_r.imshow(np.clip(rgb_aligned, 0, 1))
    if not no_title:
        ax_r.set_title("RGB", fontsize=title_fs)
    ax_r.axis("off")
    c0, r0, c1, r1 = roi_a_box
    ax_r.add_patch(
        mpatches.Rectangle(
            (c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="red", linewidth=2.0
        )
    )
    blank_colorbar_axis(ax_cb)
    fig1.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig1, out_rgb)
    plt.close(fig1)

    fig2, axs2 = plt.subplots(1, 2, **kw)
    ax_mid, ax_cb2 = axs2
    if not no_title:
        ax_mid.set_title("CHM", fontsize=title_fs)
    ax_mid.axis("off")
    im = ax_mid.imshow(canvas, vmin=vmin, vmax=vmax, cmap=cmap)
    text_kwargs = dict(color="black", fontsize=title_fs, ha="center", va="top")
    ax_mid.text(left + roi_size * 0.5, top + roi_size + 2, "A", **text_kwargs)
    ax_mid.text(left + roi_size + gap + roi_size * 0.5, top + roi_size + 2, "B", **text_kwargs)
    ax_mid.text(left + roi_size * 0.5, top + roi_size + gap + roi_size + 2, "C", **text_kwargs)
    ax_mid.text(
        left + roi_size + gap + roi_size * 0.5,
        top + roi_size + gap + roi_size + 2,
        "D",
        **text_kwargs,
    )
    render_colorbar_axis(fig2, ax_cb2, im, show=True)
    fig2.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig2, out_chm)
    plt.close(fig2)


def save_multi_l5_1_rgb_chm(
    rgb_mos: np.ndarray,
    chm_mos: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str,
    no_title: bool,
    out_rgb: Path,
    out_chm: Path,
    gap: int,
    tile: int,
    title_fs: int = 12,
    show_colorbar: bool = True,
) -> None:

    out_rgb.parent.mkdir(parents=True, exist_ok=True)
    out_chm.parent.mkdir(parents=True, exist_ok=True)
    w2 = 11.0 * FIG_W_SCALE_2COL_FROM_3COL
    kw = dict(
        figsize=(w2, 5),
        dpi=MULTI_IMAGE_SAVE_DPI,
        gridspec_kw={"width_ratios": [1.0, 0.06], "wspace": 0.05},
    )

    text_kwargs = dict(color="black", fontsize=title_fs, ha="center", va="top")

    fig1, axs1 = plt.subplots(1, 2, **kw)
    ax_r, ax_cb = axs1
    ax_r.imshow(np.clip(rgb_mos, 0, 1))
    if not no_title:
        ax_r.set_title("RGB", fontsize=title_fs)
    ax_r.axis("off")
    ax_r.text(tile * 0.5, tile + 2, "A", **text_kwargs)
    ax_r.text(tile + gap + tile * 0.5, tile + 2, "B", **text_kwargs)
    ax_r.text(tile * 0.5, tile + gap + tile + 2, "C", **text_kwargs)
    ax_r.text(tile + gap + tile * 0.5, tile + gap + tile + 2, "D", **text_kwargs)
    blank_colorbar_axis(ax_cb)
    fig1.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig1, out_rgb)
    plt.close(fig1)

    fig2, axs2 = plt.subplots(1, 2, **kw)
    ax_c, ax_cb2 = axs2
    im = ax_c.imshow(chm_mos, vmin=vmin, vmax=vmax, cmap=cmap)
    if not no_title:
        ax_c.set_title("CHM", fontsize=title_fs)
    ax_c.axis("off")
    ax_c.text(tile * 0.5, tile + 2, "A", **text_kwargs)
    ax_c.text(tile + gap + tile * 0.5, tile + 2, "B", **text_kwargs)
    ax_c.text(tile * 0.5, tile + gap + tile + 2, "C", **text_kwargs)
    ax_c.text(tile + gap + tile * 0.5, tile + gap + tile + 2, "D", **text_kwargs)
    render_colorbar_axis(fig2, ax_cb2, im, show=show_colorbar)
    fig2.subplots_adjust(
        left=MULTI_SUBPLOT_LEFT,
        right=MULTI_SUBPLOT_RIGHT,
        top=MULTI_SUBPLOT_TOP,
        bottom=MULTI_SUBPLOT_BOTTOM,
        wspace=0.05,
    )
    _save_multi_figure(fig2, out_chm)
    plt.close(fig2)
