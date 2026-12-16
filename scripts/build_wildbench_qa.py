#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build VertiCue-Bench questions and reference answers from task records.

The published evaluation uses English templates. The template file and
this script retain their historical filenames for path compatibility.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


def emit_path(path: Path, *, style: str, relative_to: Path) -> str:

    rp = path.resolve()
    if style == "absolute":
        return str(rp)
    base = relative_to.resolve()
    try:
        return rp.relative_to(base).as_posix()
    except ValueError:
        return str(rp)


ALL_TASKS: List[str] = [
    "L1-1",
    "L1-2",
    "L1-3",
    "L1-4",
    "L2-1",
    "L2-2",
    "L2-3",
    "L2-4",
    "L3-1",
    "L3-2",
    "L3-3",
    "L4-1",
    "L4-2",
    "L4-3",
    "L5-1",
    "L5-2",
    "L5-3",
]


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_templates(templates_path: Path) -> Dict[str, Dict[str, List[str]]]:
    """Load question templates indexed by task and language."""
    obj = json.loads(templates_path.read_text(encoding="utf-8"))
    tasks = obj.get("L1-1") is None and obj.get("tasks") or obj  # Compatibility of two structures
    # Standard file is {"L1-1": {"zh": [...], "en": [...]}, ...}
    if not isinstance(tasks, Mapping):
        raise ValueError("templates json The top level should be: task -> lang -> templates Map")
    return tasks  # type: ignore[return-value]


# Template placeholders for the task definitions in docs/tasks.md.


REGION_STAT_ZH: Dict[str, str] = {
    "mean": "Average height",
    "median": "Medium Height",
    "variance": "High height of ups and downs (variety)）",
    "fraction_above": "above {fraction_above_threshold_T} m The image share",
}

STRUCTURE_TYPE_L3_1_ZH: Dict[str, str] = {
    "largest_high_value_patch": "Maximum high value spline (highest)10%Maximum connection area at altitude）",
    "largest_low_value_gap": "Maximum Low Space (Minimum)10%Maximum connection area at altitude）",
    "dominant_peak_cluster": "Main Peak（5x5 The highest number of local peaks）",
    "largest_high_variability_region": "Maximum height up and down range（5x5 Highest 10%The biggest connection area in the up and down.）",
    "largest_flat_low_relief_region": "Maximum flat low-voltage area (lowest)10%Height and Lowest 10%The biggest connection area in the up and down.）",
}

STRUCTURE_TYPE_L3_3_ZH: Dict[str, str] = {
    "high_value_pixels": "High (highest) pixel 10%Height Pixels）",
    "low_value_pixels": "Low Pixels (lowest)10%Height Pixels）",
    "peak_points": "Local Peaks（5x5 Local maximum point）",
    "high_variability_pixels": "Up-up-up-up-up-up-up-up-pixel（5x5 Highest 10%Volveptoms）",
    "flat_low_relief_pixels": "Flat low-rise volptomides (lowest)10%Height and Lowest 10%Volveptoms）",
}

COMPARE_TYPE_ZH: Dict[str, str] = {
    "larger": "bigger",
    "smaller": "Smaller",
}

TREND_DIRECTION_ZH: Dict[str, str] = {
    "left_to_right": "Left to Right",
    "top_to_bottom": "Top to Bottom",
}

L5_1_TARGET_ZH: Dict[str, str] = {
    "forest": "forest",
    "shrubland": "shrubland",
    "water": "water",
}

L5_3_TARGET_ZH: Dict[str, str] = {
    "mature high-canopy forest": "mature high-canopy forest",
    "low-stature shrubland": "low-stature shrubland",
    "young forest": "young forest",
}

# English placeholders used by the released question templates.
REGION_STAT_EN: Dict[str, str] = {
    "mean": "average height",
    "median": "median height",
    "variance": "height variability (variance)",
    "fraction_above": "share of pixels above {fraction_above_threshold_T} m",
}

STRUCTURE_TYPE_L3_1_EN: Dict[str, str] = {
    "largest_high_value_patch": "largest high-height patch (largest connected top-10% height region)",
    "largest_low_value_gap": "largest low-height gap (largest connected bottom-10% height region)",
    "dominant_peak_cluster": "dominant peak cluster (cluster with most 5x5 local peaks)",
    "largest_high_variability_region": "largest high-variability area (largest connected top-10% 5x5 variability region)",
    "largest_flat_low_relief_region": "largest flat low-relief area (largest connected bottom-10% height and variability region)",
}

STRUCTURE_TYPE_L3_3_EN: Dict[str, str] = {
    "high_value_pixels": "high-height pixels (top-10% height pixels)",
    "low_value_pixels": "low-height pixels (bottom-10% height pixels)",
    "peak_points": "local peak points (5x5 local maxima)",
    "high_variability_pixels": "high-variability pixels (top-10% 5x5 variability pixels)",
    "flat_low_relief_pixels": "flat low-relief pixels (bottom-10% height and variability pixels)",
}

COMPARE_TYPE_EN: Dict[str, str] = {
    "larger": "larger",
    "smaller": "smaller",
}

TREND_DIRECTION_EN: Dict[str, str] = {
    "left_to_right": "left to right",
    "top_to_bottom": "top to bottom",
}

L5_1_TARGET_EN: Dict[str, str] = {
    "forest": "forest",
    "shrubland": "shrubland",
    "water": "water",
}

L5_3_TARGET_EN: Dict[str, str] = {
    "mature high-canopy forest": "Mature high-canopy forest",
    "low-stature shrubland": "Low-stature shrubland",
    "young forest": "Young-growth forest",
}

# Map option text and binary answers into English.
OPTION_TEXT_ZH_TO_EN: Dict[str, str] = {
    "upper left": "upper left",
    "upper right": "upper right",
    "lower left": "lower left",
    "lower right": "lower right",
    "increasing": "rising",
    "decreasing": "declining",
    "no clear change": "no clear change",
    "region A": "Region A",
    "region B": "Region B",
    "ROI-A": "Region A",
    "ROI-B": "Region B",
    "Up": "up",
    "Bottom": "low",
    "left CHM": "left CHM",
    "right CHM": "right CHM",
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
}

GT_YES_NO_TO_TF: Dict[str, str] = {"Yes": "T", "No": "F"}


def round_to_nearest_half(x: float) -> float:
    """Round a display value to a half-meter increment."""
    return round(x * 2.0) / 2.0


def build_placeholder_dict(task: str, row: Dict[str, Any], lang: str) -> Dict[str, Any]:
    """Derive the template fields from one spatial reference record."""
    ph: Dict[str, Any] = {}
    is_en = lang == "en"

    if task == "L1-2":
        if "threshold_T" in row:
            ph["threshold_T"] = row["threshold_T"]

    elif task == "L2-1":
        rs = row.get("region_stat")
        if isinstance(rs, str):
            reg_zh, reg_en = REGION_STAT_ZH, REGION_STAT_EN
            if rs == "fraction_above":
                t = row.get("fraction_above_threshold_T")
                phrase = (reg_en if is_en else reg_zh)["fraction_above"].format(
                    fraction_above_threshold_T=t
                )
            else:
                phrase = (reg_en if is_en else reg_zh).get(rs, rs)
            ph["region_stat"] = phrase

    elif task == "L2-2":
        if "threshold_T" in row:
            ph["threshold_T"] = row["threshold_T"]

    elif task == "L2-4":
        rs = row.get("region_stat")
        if isinstance(rs, str):
            reg_zh, reg_en = REGION_STAT_ZH, REGION_STAT_EN
            if rs == "fraction_above":
                t = row.get("fraction_above_threshold_T")
                phrase = (reg_en if is_en else reg_zh)["fraction_above"].format(
                    fraction_above_threshold_T=t
                )
            else:
                phrase = (reg_en if is_en else reg_zh).get(rs, rs)
            ph["region_stat"] = phrase
        ct = row.get("compare_type")
        if isinstance(ct, str):
            ph["compare_type"] = (COMPARE_TYPE_EN if is_en else COMPARE_TYPE_ZH).get(ct, ct)

    elif task == "L3-1":
        st = row.get("structure_type")
        if isinstance(st, str):
            m = STRUCTURE_TYPE_L3_1_EN if is_en else STRUCTURE_TYPE_L3_1_ZH
            ph["structure_type"] = m.get(st, st)

    elif task == "L3-2":
        td = row.get("trend_direction")
        if isinstance(td, str):
            ph["trend_direction"] = (TREND_DIRECTION_EN if is_en else TREND_DIRECTION_ZH).get(td, td)

    elif task == "L3-3":
        st = row.get("structure_type")
        if isinstance(st, str):
            m = STRUCTURE_TYPE_L3_3_EN if is_en else STRUCTURE_TYPE_L3_3_ZH
            ph["structure_type"] = m.get(st, st)

    elif task == "L5-1":
        evidence = row.get("evidence_gt") or {}
        target = (evidence.get("target") or {}).get("x")
        if isinstance(target, str):
            ph["target"] = (L5_1_TARGET_EN if is_en else L5_1_TARGET_ZH).get(target, target)
        tr = (evidence.get("target") or {}).get("T_range_m")
        if isinstance(tr, (list, tuple)) and len(tr) == 2:
            lo, hi = float(tr[0]), float(tr[1])
            lo_r = round_to_nearest_half(lo)
            hi_r = round_to_nearest_half(hi)
            ph["T_range_m"] = f"{lo_r:.1f}–{hi_r:.1f}"

    elif task == "L5-2":
        evidence = row.get("evidence_gt") or {}
        target = evidence.get("target")
        if isinstance(target, str):
            ph["target"] = (L5_3_TARGET_EN if is_en else L5_3_TARGET_ZH).get(target, target)

    return ph


def format_question(
    task: str,
    row: Dict[str, Any],
    templates_for_task: Dict[str, List[str]],
    lang: str,
    rng: random.Random,
) -> str:

    templates = templates_for_task.get(lang)
    if not templates:
        raise ValueError(f"No {lang} templates for {task}.")
    tmpl = rng.choice(templates)
    ph = build_placeholder_dict(task, row, lang)
    try:
        return tmpl.format(**ph)
    except KeyError as e:
        raise KeyError(f"Missing template field {e} in {task}. Check the reference record and template.") from e


def translate_options(options: List[Dict[str, Any]], lang: str) -> List[Dict[str, Any]]:

    if lang != "en" or not options:
        return options
    out = []
    for opt in options:
        o = dict(opt)
        text = o.get("text", "")
        if isinstance(text, str) and text:
            o["text"] = OPTION_TEXT_ZH_TO_EN.get(text.strip(), text)
        out.append(o)
    return out


def translate_gt_for_judgment(gt: Any, task: str, lang: str) -> Any:
    """Map binary judgment labels to the requested output format."""
    if lang != "en" or task != "L1-2":
        return gt
    if isinstance(gt, str) and gt in GT_YES_NO_TO_TF:
        return GT_YES_NO_TO_TF[gt]
    return gt


# Resolve evaluation views.


def build_naip_png_path(
    naip_rel: str,
    data_root: Path,
    *,
    path_style: str,
    path_relative_to: Path,
) -> str:

    # Source paths include the UTM zone and archive group.
    png_rel = naip_rel.replace("naip/", "naip_png/").replace(".tif", ".png")
    return emit_path(data_root / png_rel, style=path_style, relative_to=path_relative_to)


def build_images_for_sample(
    task: str,
    row: Dict[str, Any],
    gt_root: Path,
    data_root: Path,
    include_chm_naip: bool = True,
    *,
    path_style: str,
    path_relative_to: Path,
) -> Dict[str, Any]:
    """Locate the rendered views associated with one question."""
    img_id = row["id"]
    task_dir = resolve_task_dir(gt_root, task)

    chm_rel = row["chm_path"]
    naip_rel = row["naip_path"]

    images: Dict[str, Any] = {}
    if task_dir.exists():
        subdirs = sorted(
            p for p in task_dir.iterdir() if p.is_dir() and p.name not in {"multi_image", "debug"}
        )
        for d in subdirs:
            img_p = d / f"{img_id}.png"
            if img_p.exists():
                images[d.name] = emit_path(
                    img_p,
                    style=path_style,
                    relative_to=path_relative_to,
                )

    if include_chm_naip:

        if isinstance(chm_rel, dict):
            # L4-3: chm_path = {"left": ..., "right": ...}

            if task == "L4-3":
                swap_src = (row.get("evidence_gt") or {}).get("swap_source") or {}
                real_chm = swap_src.get("real_chm_path")
                if isinstance(real_chm, str):
                    images["chm"] = emit_path(
                        data_root / real_chm, style=path_style, relative_to=path_relative_to
                    )
                else:

                    any_key = next(iter(chm_rel.keys()))
                    images["chm"] = emit_path(
                        data_root / chm_rel[any_key],
                        style=path_style,
                        relative_to=path_relative_to,
                    )
            else:

                any_key = next(iter(chm_rel.keys()))
                images["chm"] = emit_path(
                    data_root / chm_rel[any_key],
                    style=path_style,
                    relative_to=path_relative_to,
                )
        else:
            images["chm"] = emit_path(
                data_root / chm_rel, style=path_style, relative_to=path_relative_to
            )

        images["naip_png"] = build_naip_png_path(
            naip_rel,
            data_root,
            path_style=path_style,
            path_relative_to=path_relative_to,
        )

    return images


def final_task_dir(final_root: Path, task: str) -> Path:

    level = task[1]
    return final_root / f"gt_l{level}" / task


def task_dir_has_multi_image(task_dir: Path) -> bool:

    mi = task_dir / "multi_image"
    return (mi / "rgb").is_dir() and (mi / "chm").is_dir()


def resolve_multi_image_task_dir(
    gt_root: Path,
    task: str,
    final_root: Path,
    *,
    fallback_final: bool = False,
) -> Path | None:

    td_gt = resolve_task_dir(gt_root, task)
    if task_dir_has_multi_image(td_gt):
        return td_gt
    if fallback_final:
        td_final = final_task_dir(final_root, task)
        if task_dir_has_multi_image(td_final):
            return td_final
    return None


def build_multi_image_for_sample(
    img_id: str,
    task_base: Path,
    *,
    path_style: str,
    path_relative_to: Path,
) -> Dict[str, str]:

    rgb_p = task_base / "multi_image" / "rgb" / f"{img_id}.png"
    chm_p = task_base / "multi_image" / "chm" / f"{img_id}.png"
    return {
        "rgb": emit_path(rgb_p, style=path_style, relative_to=path_relative_to),
        "chm": emit_path(chm_p, style=path_style, relative_to=path_relative_to),
    }


def make_gt_path_for_task(gt_root: Path, task: str) -> Path:

    level = task[1]
    sub = task.split("-")[1]
    task_dir = resolve_task_dir(gt_root, task)
    return task_dir / f"gt_l{level}_{sub}.jsonl"


def resolve_task_dir(root: Path, task: str) -> Path:

    level = task[1]
    p_std = root / f"gt_l{level}" / task
    if p_std.exists():
        return p_std
    p_flat = root / task
    if p_flat.exists():
        return p_flat

    return p_std


def task_to_qa_filename(task: str) -> str:
    """L1-1 -> QA_L1_1.jsonl"""
    slug = task.replace("-", "_")
    return f"QA_{slug}.jsonl"


def resolve_out_root(out_arg: Path | None, repo_root: Path) -> Path:

    if out_arg is None:
        return repo_root / "eval" / "eval_data"
    p = out_arg.resolve()
    if p.suffix.lower() == ".jsonl":
        return p.parent
    return p


def resolve_single_out_file(out_arg: Path | None, repo_root: Path) -> Path:

    if out_arg is None:
        return (repo_root / "eval" / "eval_data") / "QA.jsonl"
    p = out_arg.resolve()
    if p.suffix.lower() == ".jsonl":
        return p
    return p / "QA.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help="Base directory for source imagery and annotations.",
    )
    parser.add_argument(
        "--gt_root",
        type=Path,
        default=None,
        help="Root of the per-level spatial reference directories.",
    )
    parser.add_argument(
        "--scripts_root",
        type=Path,
        default=None,
        help="Root containing the task builders.",
    )
    parser.add_argument(
        "--final_root",
        type=Path,
        default=None,
        help="Root containing the generated task assets.",
    )
    parser.add_argument(
        "--multi_image_fallback_final",
        action="store_true",
        help="Look for missing separate views under the final task directory.",
    )
    parser.add_argument(
        "--templates",
        type=Path,
        default=None,
        help="Path to the question templates.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output file or directory.",
    )
    parser.add_argument(
        "--output_mode",
        type=str,
        default="multiple",
        choices=["single", "multiple"],
        help="Write a combined file or separate task files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for sampling.",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        choices=["zh", "en"],
        help="Template key. The released benchmark uses en.",
    )
    parser.add_argument(
        "--no_images_chm_naip",
        action="store_true",
        help="Omit the source CHM and NAIP image fields.",
    )
    parser.add_argument(
        "--path_style",
        type=str,
        default="relative",
        choices=["absolute", "relative"],
        help="Emit absolute or relative paths.",
    )
    parser.add_argument(
        "--path_relative_to",
        type=Path,
        default=None,
        help="Base directory for relative paths.",
    )

    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[1]

    data_root = args.data_root or (repo_root / "data")
    gt_root = (args.gt_root or args.scripts_root or (repo_root / "data" / "VertiCueBench")).resolve()
    final_root = args.final_root or (repo_root / "data" / "VertiCueBench")
    path_relative_to = (args.path_relative_to or repo_root).resolve()
    templates_path = args.templates or (repo_root / "configs/wildbench_qa_templates.json")
    out_root = resolve_out_root(args.out, repo_root)

    if not data_root.exists():
        raise SystemExit(f"data_root Cannot initialise Evolution’s mail component.: {data_root}")
    if not gt_root.exists():
        raise SystemExit(f"gt_root Cannot initialise Evolution’s mail component.: {gt_root}")
    if not templates_path.exists():
        raise SystemExit(f"Template file does not exist: {templates_path}")

    print(f"[info] data_root    = {data_root}")
    print(f"[info] gt_root      = {gt_root}")
    print(
        f"[info] multi_image: Default only gt_root _Other Organiser | "
        f"--multi_image_fallback_final={args.multi_image_fallback_final} | final_root={final_root}"
    )
    print(f"[info] path_style   = {args.path_style} (relative_to={path_relative_to})")
    print(f"[info] templates    = {templates_path}")
    print(f"[info] out_root     = {out_root}")
    print(f"[info] output_mode  = {args.output_mode}")
    print(f"[info] lang         = {args.lang}")
    print(f"[info] images chm+naip_png = {not args.no_images_chm_naip}")

    templates = load_templates(templates_path)
    rng = random.Random(args.seed)

    out_root.mkdir(parents=True, exist_ok=True)
    written = 0
    written_by_task: Dict[str, int] = {}
    single_fout = None
    single_out_file = None

    if args.output_mode == "single":
        single_out_file = resolve_single_out_file(args.out, repo_root)
        single_out_file.parent.mkdir(parents=True, exist_ok=True)
        single_fout = single_out_file.open("w", encoding="utf-8")
        print(f"[info] Single File Output Mode -> {single_out_file}")

    try:
        for task in ALL_TASKS:
            gt_path = make_gt_path_for_task(gt_root, task)
            if not gt_path.exists():
                print(f"[warn] task={task} Skipping missing reference file: {gt_path}")
                continue
            if task not in templates:
                raise SystemExit(f"Missing question template for {task}.")
            task_templates = templates[task]

            qa_file = out_root / task_to_qa_filename(task)
            target_file = single_out_file if args.output_mode == "single" else qa_file

            print(f"[info] Building {task} from {gt_path} into {target_file}")
            multi_base = resolve_multi_image_task_dir(
                gt_root,
                task,
                final_root,
                fallback_final=bool(args.multi_image_fallback_final),
            )
            if multi_base is not None:
                print(f"[info] task={task} multi_image Source: {multi_base}")
            else:
                hint = (
                    "Use --multi_image_fallback_final to search --final_root."
                    if not args.multi_image_fallback_final
                    else "Already searched --final_root."
                )
                print(
                    f"[info] task={task} Omitting multi_image because the separate views were unavailable. {hint}",
                    flush=True,
                )
            n_task = 0

            if args.output_mode == "multiple":
                fout_cm = qa_file.open("w", encoding="utf-8")
            else:
                fout_cm = None

            if fout_cm is not None:
                fout_ctx = fout_cm
            else:
                assert single_fout is not None
                fout_ctx = single_fout

            if args.output_mode == "multiple":
                with fout_ctx as fout:
                    for row in read_jsonl(gt_path):
                        if "id" not in row or "gt" not in row:
                            raise ValueError(f"GT Row Missing id or gt Fields: {row}")

                        question = format_question(task, row, task_templates, args.lang, rng)
                        images = build_images_for_sample(
                            task,
                            row,
                            gt_root,
                            data_root,
                            include_chm_naip=not args.no_images_chm_naip,
                            path_style=args.path_style,
                            path_relative_to=path_relative_to,
                        )
                        multi_image = None
                        if multi_base is not None:
                            multi_image = build_multi_image_for_sample(
                                row["id"],
                                multi_base,
                                path_style=args.path_style,
                                path_relative_to=path_relative_to,
                            )


                        raw_options = list(row.get("options", []))
                        if task in ("L4-2", "L5-1") and raw_options:
                            norm_opts = []
                            for opt in raw_options:
                                o = dict(opt)
                                k = str(o.get("key", "")).strip()
                                if k in ("A", "B", "C", "D"):
                                    o["text"] = k
                                norm_opts.append(o)
                            raw_options = norm_opts


                        options = translate_options(raw_options, args.lang)
                        if options:
                            option_lines = []
                            for opt in options:
                                k = str(opt.get("key", "")).strip()
                                t = str(opt.get("text", "")).strip()
                                if not k:
                                    continue

                                line = f"{k}. {t}" if t else k
                                option_lines.append(line)
                            if option_lines:

                                question_with_options = question.rstrip() + " " + " ".join(option_lines)
                            else:
                                question_with_options = question
                        else:
                            question_with_options = question

                        gt = translate_gt_for_judgment(row["gt"], task, args.lang)

                        qa_row = {
                            "question_id": row["id"],
                            "task": task,
                            "images": images,
                            "question": question_with_options,
                            "gt": gt,
                        }
                        if multi_image is not None:
                            qa_row["multi_image"] = multi_image
                        fout.write(json.dumps(qa_row, ensure_ascii=False) + "\n")
                        n_task += 1
                        written += 1
            else:
                assert single_fout is not None
                for row in read_jsonl(gt_path):
                    if "id" not in row or "gt" not in row:
                        raise ValueError(f"GT Row Missing id or gt Fields: {row}")

                    question = format_question(task, row, task_templates, args.lang, rng)
                    images = build_images_for_sample(
                        task,
                        row,
                        gt_root,
                        data_root,
                        include_chm_naip=not args.no_images_chm_naip,
                        path_style=args.path_style,
                        path_relative_to=path_relative_to,
                    )
                    multi_image = None
                    if multi_base is not None:
                        multi_image = build_multi_image_for_sample(
                            row["id"],
                            multi_base,
                            path_style=args.path_style,
                            path_relative_to=path_relative_to,
                        )


                    raw_options = list(row.get("options", []))
                    if task in ("L4-2", "L5-1") and raw_options:
                        norm_opts = []
                        for opt in raw_options:
                            o = dict(opt)
                            k = str(o.get("key", "")).strip()
                            if k in ("A", "B", "C", "D"):
                                o["text"] = k
                            norm_opts.append(o)
                        raw_options = norm_opts


                    options = translate_options(raw_options, args.lang)
                    if options:
                        option_lines = []
                        for opt in options:
                            k = str(opt.get("key", "")).strip()
                            t = str(opt.get("text", "")).strip()
                            if not k:
                                continue

                            line = f"{k}. {t}" if t else k
                            option_lines.append(line)
                        if option_lines:

                            question_with_options = question.rstrip() + " " + " ".join(option_lines)
                        else:
                            question_with_options = question
                    else:
                        question_with_options = question

                    gt = translate_gt_for_judgment(row["gt"], task, args.lang)

                    qa_row = {
                        "question_id": row["id"],
                        "task": task,
                        "images": images,
                        "question": question_with_options,
                        "gt": gt,
                    }
                    if multi_image is not None:
                        qa_row["multi_image"] = multi_image
                    single_fout.write(json.dumps(qa_row, ensure_ascii=False) + "\n")
                    n_task += 1
                    written += 1

            written_by_task[task] = n_task
            print(f"[ok] task={task} Wrote {n_task} records -> {target_file}")
    finally:
        if single_fout is not None:
            single_fout.close()

    if args.output_mode == "single":
        print(f"[ok] Write Together {written} Sample strip, output file {single_out_file}")
    else:
        print(f"[ok] Wrote {written} questions to {len(written_by_task)} QA files in {out_root}.")


if __name__ == "__main__":
    main()
