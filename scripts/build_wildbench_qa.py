#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_wildbench_qa.py

Use (script thought brief)）
- Read Levels（L1–L5）It’s... GT jsonl（Default in `<gt_root>/gt_l*/L*-*/gt_l*.jsonl`，`--gt_root` defaults to `data/VertiCueBench`）。
- For each sample task From `configs/wildbench_qa_templates.json` Randomly extract a question template，
  and by placeholder with GT Fields (e.g., threshold_T、region_stat、structure_type、target、T_range_m Wait.）
  Replace string to generate complete natural language problems。
- According to task Generate unified `images` Fields：
  - default L1–L4（Ham L4-3）：`previews`、`chm`、`naip_png`；L5 Alternative `rgb`（And the original logic.）。
  - If specified `--no_images_chm_naip`，then `images` Medium**_Other Organiser** `chm` and `naip_png`（Keep `previews`，L5 Still have. `rgb`）。
- optional `multi_image` Field: Default**Just...**Yes. `--gt_root` Cannot initialise Evolution’s mail component. `multi_image/rgb/` and
  `multi_image/chm/` . You will not default on it. `data/VertiCueBench` Find maps; if you need to return from elsewhere, add
  `--multi_image_fallback_final`（and available `--final_root` Specify Root Retrieval Directory）。
- And eventually it all goes on. `--out` Under Directory (none) task Subdirectories），Support two output modes：
  - single：Write to Single jsonl；If `--out` Point to specific `*.jsonl` use this path as the output filename, otherwise default `QA.jsonl`
  - multiple：Split Multiple by Task jsonl：`QA_L1_1.jsonl`、`QA_L2_4.jsonl` Wait.（task Medium `-` Replace `_`）
  At least in each row：`question_id`, `task`, `images`, `question`, `gt`；If there is multi The figure is different. `multi_image`。

- Support --lang zh/en：Use English templates, option text translated into English for English, judgment issues（L1-2）It’s... gt Output As T/F。

Example of recommended command line use
- Run in root directory in repository：
  python scripts/build_wildbench_qa.py --out eval/eval_data
  python scripts/build_wildbench_qa.py --lang en --out eval/eval_data_en
  python scripts/build_wildbench_qa.py --no_images_chm_naip --out eval/eval_data  # images Not included chm/naip_png
  （When `--output_mode=multiple` And still in. `.../QA.jsonl` , use its parent directory as the output root directory; when `--output_mode=single` then output according to the file path。）
  Or through. --data_root / --gt_root / --scripts_root / --templates / --path_style Modify Default。

  python scripts/build_wildbench_qa.py --gt_root data/Variant_Robustness --no_images_chm_naip --out eval/eval_data/Variant_Robustness
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


def emit_path(path: Path, *, style: str, relative_to: Path) -> str:
    """
    Write Path jsonl：absolute Yes. resolve String after；relative Relative relative_to It’s... POSIX Path。
    If not relatable (no path) relative_to Down），returns absolute path string。
    """
    rp = path.resolve()
    if style == "absolute":
        return str(rp)
    base = relative_to.resolve()
    try:
        return rp.relative_to(base).as_posix()
    except ValueError:
        return str(rp)


# _Other Organiser configs/wildbench_qa_templates.json / scripts/gt_l* Alignment）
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
    """Read configs/wildbench_qa_templates.json，And back tasks -> lang -> [templates]。"""
    obj = json.loads(templates_path.read_text(encoding="utf-8"))
    tasks = obj.get("L1-1") is None and obj.get("tasks") or obj  # Compatibility of two structures
    # Standard file is {"L1-1": {"zh": [...], "en": [...]}, ...}
    if not isinstance(tasks, Mapping):
        raise ValueError("templates json The top level should be: task -> lang -> templates Map")
    return tasks  # type: ignore[return-value]


# -----------------------------
# Text placeholder map (based on) docs/tasks_mini.md）
# -----------------------------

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

# English placeholder（docs/tasks_mini.md）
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

# Option text and judgment answer Medium->English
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
# Digital inter-segment is the same as Chinese and does not translate; the original text is retained if missed
GT_YES_NO_TO_TF: Dict[str, str] = {"Yes": "T", "No": "F"}


def round_to_nearest_half(x: float) -> float:
    """Rounded to nearest 0.5m。"""
    return round(x * 2.0) / 2.0


def build_placeholder_dict(task: str, row: Dict[str, Any], lang: str) -> Dict[str, Any]:
    """According to task、GT Lines and sum lang Construct for Templates format Placeholder Dictionary for。"""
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
    """Press lang Select a template randomly and replace placeholder to generate full questions。"""
    templates = templates_for_task.get(lang)
    if not templates:
        raise ValueError(f"Missing in Template task={task} It’s... {lang} Templates")
    tmpl = rng.choice(templates)
    ph = build_placeholder_dict(task, row, lang)
    try:
        return tmpl.format(**ph)
    except KeyError as e:
        raise KeyError(f"task={task} There are unfilled placeholders {e}，Check it out. docs/tasks_mini.md and GT Fields") from e


def translate_options(options: List[Dict[str, Any]], lang: str) -> List[Dict[str, Any]]:
    """When lang Yes. en , the option text Translating to English; otherwise the original returns。"""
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
    """The question of judgment.（L1-2）In English, will Yes/No Convert to T/F。"""
    if lang != "en" or task != "L1-2":
        return gt
    if isinstance(gt, str) and gt in GT_YES_NO_TO_TF:
        return GT_YES_NO_TO_TF[gt]
    return gt


# -----------------------------
# images Field Construct
# -----------------------------

def build_naip_png_path(
    naip_rel: str,
    data_root: Path,
    *,
    path_style: str,
    path_relative_to: Path,
) -> str:
    """Will GT Medium naip_path Map data/naip_png/*.png。"""
    # naip_rel Like shape "naip/10-381/381/xxx.tif"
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
    """
    Based on mandate and GT Line Structure images Fields。

    - Based on --gt_root _Other Organiser（task_dir）Active subfolder extraction in active：
      If task_dir/<folder>/{id}.png Exists, writes images[folder]。
    - If include_chm_naip Add chm and naip_png。
    """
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
        # chm_path Most tasks are string, few tasks (e.g., L4-3）Yes dict，Need special treatment
        if isinstance(chm_rel, dict):
            # L4-3: chm_path = {"left": ..., "right": ...}
            # Here. QA Single chm Preview, preferred evidence_gt.swap_source.real_chm_path As“Real CHM”Path
            if task == "L4-3":
                swap_src = (row.get("evidence_gt") or {}).get("swap_source") or {}
                real_chm = swap_src.get("real_chm_path")
                if isinstance(real_chm, str):
                    images["chm"] = emit_path(
                        data_root / real_chm, style=path_style, relative_to=path_relative_to
                    )
                else:
                    # Back: if missing real_chm_path，, choose one key (e. g. left）To make sure it doesn’t break.
                    any_key = next(iter(chm_rel.keys()))
                    images["chm"] = emit_path(
                        data_root / chm_rel[any_key],
                        style=path_style,
                        relative_to=path_relative_to,
                    )
            else:
                # Other tasks if used in the future dict chm_path，Here, conservatively, take the first key.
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
    """data/VertiCueBench _Other Organiser：gt_l{level}/{task}。"""
    level = task[1]
    return final_root / f"gt_l{level}" / task


def task_dir_has_multi_image(task_dir: Path) -> bool:
    """Existing under Task Directory multi_image/rgb and multi_image/chm（and gt_l1_build Output is consistent）。"""
    mi = task_dir / "multi_image"
    return (mi / "rgb").is_dir() and (mi / "chm").is_dir()


def resolve_multi_image_task_dir(
    gt_root: Path,
    task: str,
    final_root: Path,
    *,
    fallback_final: bool = False,
) -> Path | None:
    """
    For generating multi_image _Other Organiser。
    - Default: Only when gt_root _Other Organiser multi_image returns the directory。
    - fallback_final=True：gt None multi_image Try again. final_root Down gt_l*/L*-* Layout (old behavior)）。
    """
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
    """
    task_base as including multi_image/rgb、multi_image/chm _Other Organiser {id}.png。
    """
    rgb_p = task_base / "multi_image" / "rgb" / f"{img_id}.png"
    chm_p = task_base / "multi_image" / "chm" / f"{img_id}.png"
    return {
        "rgb": emit_path(rgb_p, style=path_style, relative_to=path_relative_to),
        "chm": emit_path(chm_p, style=path_style, relative_to=path_relative_to),
    }


# -----------------------------
# Main Process
# -----------------------------

def make_gt_path_for_task(gt_root: Path, task: str) -> Path:
    """
    Compatible two directory layouts, return to task GT jsonl Path：
    1) <gt_root>/gt_l{level}/{task}/gt_l{level}_{sub}.jsonl
    2) <gt_root>/{task}/gt_l{level}_{sub}.jsonl
    """
    level = task[1]
    sub = task.split("-")[1]
    task_dir = resolve_task_dir(gt_root, task)
    return task_dir / f"gt_l{level}_{sub}.jsonl"


def resolve_task_dir(root: Path, task: str) -> Path:
    """
    Compatible Task Directory Layout：
    - Standards：root/gt_l{level}/{task}
    - Variant_Robustness：root/{task}
    """
    level = task[1]
    p_std = root / f"gt_l{level}" / task
    if p_std.exists():
        return p_std
    p_flat = root / task
    if p_flat.exists():
        return p_flat
    # Back to standard path to facilitate upstream harmonization of error reporting
    return p_std


def task_to_qa_filename(task: str) -> str:
    """L1-1 -> QA_L1_1.jsonl"""
    slug = task.replace("-", "_")
    return f"QA_{slug}.jsonl"


def resolve_out_root(out_arg: Path | None, repo_root: Path) -> Path:
    """
    --out output root directory; default eval/eval_data。
    If you enter by .jsonl Path at the end (old usage)），Take it. parent As Root Directory。
    """
    if out_arg is None:
        return repo_root / "eval" / "eval_data"
    p = out_arg.resolve()
    if p.suffix.lower() == ".jsonl":
        return p.parent
    return p


def resolve_single_out_file(out_arg: Path | None, repo_root: Path) -> Path:
    """
    The target path for resolving the output of a single file (only) output_mode=single Use）。

    - If out_arg Yes. *.jsonl，Use the file path directly as the output filename
    - Otherwise, it is considered a directory and the output is defaulted under the directory QA.jsonl
    """
    if out_arg is None:
        return (repo_root / "eval" / "eval_data") / "QA.jsonl"
    p = out_arg.resolve()
    if p.suffix.lower() == ".jsonl":
        return p
    return p / "QA.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="According to GT jsonl and configs/wildbench_qa_templates.json Generate QA Data, support single files or press task Multiple File Output。"
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help="Data Root Directory (incl. chm/ and naip/），Default to the directory where the script is ../data。",
    )
    parser.add_argument(
        "--gt_root",
        type=Path,
        default=None,
        help="Read GT jsonl , supporting two catalogue structures：1) gt_l*/L*-*/gt_l*.jsonl（Like <repo>/data/VertiCueBench），2) L*-*/gt_l*.jsonl（Like Variant_Robustness）；Aligns with the task image directory。",
    )
    parser.add_argument(
        "--scripts_root",
        type=Path,
        default=None,
        help="Compatibility with old parameters: Not specified --gt_root for GT and the mission resource root directory; and --gt_root And when it exists, --gt_root Subject。",
    )
    parser.add_argument(
        "--final_root",
        type=Path,
        default=None,
        help="and --multi_image_fallback_final Associated: Backward Search multi_image Root Directory（gt_l*/L*-*）；default <repo>/data/VertiCueBench。",
    )
    parser.add_argument(
        "--multi_image_fallback_final",
        action="store_true",
        help="When --gt_root _Other Organiser multi_image , try again from --final_root Find (default close, avoid misuse) data/VertiCueBench）。",
    )
    parser.add_argument(
        "--templates",
        type=Path,
        default=None,
        help="QA template file (default: configs/wildbench_qa_templates.json).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output Directory (Default) eval/eval_data）。When --output_mode=single And pass in. *.jsonl , press this path to write a single file; when --output_mode=multiple , if passed in *.jsonl Use its parent directory。",
    )
    parser.add_argument(
        "--output_mode",
        type=str,
        default="multiple",
        choices=["single", "multiple"],
        help="Output Mode：single=Single QA.jsonl；multiple=Press task Split QA_Lx_y.jsonl。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random torrent for template random selection。",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        choices=["zh", "en"],
        help="Chinese (zh) or English (en) templates;English-time option text translated into English, judgment issues gt Output As T/F。",
    )
    parser.add_argument(
        "--no_images_chm_naip",
        action="store_true",
        help="If specified, output images Does Not Contain chm and naip_png（Keep previews；L5 Still may include rgb）。",
    )
    parser.add_argument(
        "--path_style",
        type=str,
        default="relative",
        choices=["absolute", "relative"],
        help="jsonl Medium images / multi_image Inner path is absolute or relative（relative Time relative --path_relative_to）。",
    )
    parser.add_argument(
        "--path_relative_to",
        type=Path,
        default=None,
        help="path_style=relative base directory at;default repository root directory。",
    )

    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[1]  # .../WildBench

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
                print(f"[warn] task={task} It’s... GT File does not exist, skip: {gt_path}")
                continue
            if task not in templates:
                raise SystemExit(f"Missing Tasks in Template {task} entry in the configs/wildbench_qa_templates.json。")
            task_templates = templates[task]

            qa_file = out_root / task_to_qa_filename(task)
            target_file = single_out_file if args.output_mode == "single" else qa_file

            print(f"[info] Handle tasks {task} -> {gt_path}，Output {target_file}")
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
                    "（Can you add --multi_image_fallback_final From --final_root Back）"
                    if not args.multi_image_fallback_final
                    else "（Attempted final_root）"
                )
                print(
                    f"[info] task={task} Not found multi_image/rgb+chm，JSONL Will exclude multi_image Fields {hint}",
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

                        # Options Text Regularization：
                        # - L4-2 / L5-1：The text of the option is displayed uniformly in either Chinese or English as A/B/C/D（and docs/tasks_mini.md Unanimously.）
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

                        # Translation of the text of the option (only) en），And then... key.text Form Pickup question After that, no more output alone options Fields
                        options = translate_options(raw_options, args.lang)
                        if options:
                            option_lines = []
                            for opt in options:
                                k = str(opt.get("key", "")).strip()
                                t = str(opt.get("text", "")).strip()
                                if not k:
                                    continue
                                # key.text（Example:：A. upper left / A. up）
                                line = f"{k}. {t}" if t else k
                                option_lines.append(line)
                            if option_lines:
                                # option to be separated by space after the problem (avoids a break in line)）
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

                    # Options Text Regularization：
                    # - L4-2 / L5-1：The text of the option is displayed uniformly in either Chinese or English as A/B/C/D（and docs/tasks_mini.md Unanimously.）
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

                    # Translation of the text of the option (only) en），And then... key.text Form Pickup question After that, no more output alone options Fields
                    options = translate_options(raw_options, args.lang)
                    if options:
                        option_lines = []
                        for opt in options:
                            k = str(opt.get("key", "")).strip()
                            t = str(opt.get("text", "")).strip()
                            if not k:
                                continue
                            # key.text（Example:：A. upper left / A. up）
                            line = f"{k}. {t}" if t else k
                            option_lines.append(line)
                        if option_lines:
                            # option to be separated by space after the problem (avoids a break in line)）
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
            print(f"[ok] task={task} Write {n_task} Article -> {target_file}")
    finally:
        if single_fout is not None:
            single_fout.close()

    if args.output_mode == "single":
        print(f"[ok] Write Together {written} Sample strip, output file {single_out_file}")
    else:
        print(f"[ok] Write Together {written} Sample，{len(written_by_task)} One. QA_*.jsonl Documentation (dirs) {out_root}）")


if __name__ == "__main__":
    main()

