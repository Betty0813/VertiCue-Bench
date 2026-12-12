#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Common Results Merge Script: Will <result_root>/<task>/*.json Merge One ALL.jsonl，And attach ASCII Statistical tables。

and run_remoteclip_wildbench_parallel.py / run_remotereasoner_wildbench_parallel.py It’s... merge-only Logical Compatibility，
But remove model exclusive fields to facilitate cross-modeling/Cross- script harmonization of statistics。

Example:：
  python merge_eval_results.py --result_root eval_result_remoteclip/RN50 \
    --input_dir eval_data/VertiCueBench/raw \
    --image_field previews

  python merge_eval_results.py \
    --result_root eval_results_remotereasoner \
    --input_dir eval_data/VertiCueBench/raw \
    --image_field rgb_only \
    --output_jsonl eval_results_remotereasoner/remotereasoner_rgb_only_ALL.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional


def _wildbench_repo_root() -> str:
    return str(Path(__file__).resolve().parent.parent.resolve())


def _qa_resolve_eval_path(path: str) -> str:
    if not path or not isinstance(path, str):
        return path
    p = path.strip()
    if os.path.isabs(p):
        return p
    return os.path.join(_wildbench_repo_root(), p)


def _qa_relative_image_paths(
    record: Dict[str, Any], image_field: str
) -> Optional[list[tuple[str, str]]]:
    if image_field == "rgb_only":
        mi = record.get("multi_image")
        if not isinstance(mi, dict):
            return None
        rgb_p = mi.get("rgb")
        if not rgb_p:
            return None
        return [("rgb", str(rgb_p))]
    if image_field == "multi_image":
        mi = record.get("multi_image")
        if not isinstance(mi, dict):
            return None
        rgb_p, chm_p = mi.get("rgb"), mi.get("chm")
        if not rgb_p or not chm_p:
            return None
        return [("rgb", str(rgb_p)), ("chm", str(chm_p))]
    images = record.get("images")
    if not isinstance(images, dict):
        return None
    img_p = images.get(image_field)
    if not img_p:
        return None
    return [(image_field, str(img_p))]


def _load_qa_index(
    input_dir: Path,
    pattern: str,
    image_field: str,
) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for p in sorted(input_dir.glob(pattern)):
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                qid = str(rec.get("question_id") or "")
                if not qid:
                    continue
                pairs = _qa_relative_image_paths(rec, image_field)
                img_paths: list[str] = []
                if pairs:
                    for _, rel in pairs:
                        img_paths.append(_qa_resolve_eval_path(rel))
                image_path = "|".join(img_paths) if img_paths else None
                index[qid] = {
                    "question": rec.get("question"),
                    "image_path": image_path,
                }
    return index


def build_ascii_report(
    task_stats: Dict[str, Dict[str, int]],
    item_count: int,
    out_jsonl: str,
) -> str:
    if item_count <= 0:
        return ""

    def pct(n: float, d: int) -> float:
        return (n / d * 100) if d else 0.0

    report_lines: list[str] = []
    report_lines.append("\n" + "=" * 110)
    report_lines.append(
        f"{'Task':<10} | {'Total':<6} | {'Answer':<8} | {'Grounding':<9} | "
        f"{'Evidence':<8} | {'Reasoning':<9} | {'MCOT':<8} | {'Overall':<8}"
    )
    report_lines.append("-" * 110)

    global_sum: Dict[str, int] = defaultdict(int)
    for t_name in sorted(task_stats.keys()):
        s = task_stats[t_name]
        total = s["total"]
        for k in s:
            global_sum[k] += s[k]
        corr = s["correct"]
        report_lines.append(
            f"{t_name:<10} | "
            f"{total:<6} | "
            f"{pct(corr, total):>7.2f}% | "
            f"{'n/a':>8} | "
            f"{'n/a':>7} | "
            f"{'n/a':>8} | "
            f"{'n/a':>7} | "
            f"{pct(corr, total):>7.2f}%"
        )

    g_total = global_sum["total"]
    g_corr = global_sum["correct"]
    report_lines.append("-" * 110)
    report_lines.append(
        f"{'ALL':<10} | "
        f"{g_total:<6} | "
        f"{pct(g_corr, g_total):>7.2f}% | "
        f"{'n/a':>8} | "
        f"{'n/a':>7} | "
        f"{'n/a':>8} | "
        f"{'n/a':>7} | "
        f"{pct(g_corr, g_total):>7.2f}%"
    )
    report_lines.append("=" * 110)
    report_lines.append(
        "\n(Annotations) Answer/Overall As evaluate_answer Outcome (usually) correct=True Counting it as a hit.）；"
        "Grounding/Evidence/Reasoning/MCOT Specialized judge，This script reads n/a。"
    )
    report_lines.append(f"\nResults saved to: {out_jsonl}")
    return "\n".join(report_lines)


def _safe_yes(value: Any) -> bool:
    return str(value).strip().lower() == "yes"


def _compact_answer(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip().lower()).replace(".", "")


def answer_matches_gt(prediction: str, gt: str) -> bool:
    g = _compact_answer(str(gt))
    p = _compact_answer(str(prediction))
    if not g:
        return p == ""
    if p == g:
        return True
    if len(g) == 1 and g in "abcd":
        letters = re.findall(r"[abcd]", p)
        if letters and (letters[-1] == g or letters[0] == g):
            return True
    if len(g) == 1 and g in "tf":
        if g == "t" and re.search(r"\bt\b", prediction, re.I):
            return True
        if g == "f" and re.search(r"\bf\b", prediction, re.I):
            return True
    return False


def _empty_stat() -> Dict[str, int]:
    return {
        "total": 0,
        "correct": 0,
        "grounding": 0,
        "evidence": 0,
        "reasoning": 0,
        "mcot": 0,
        "overall": 0,
    }


def _pct(n: int, d: int) -> float:
    return (n / d * 100.0) if d else 0.0


def _merge_stat(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for k in dst.keys():
        dst[k] += src.get(k, 0)


def _group_for_task(task: str) -> Optional[str]:
    if task.startswith("L1-"):
        return "L1"
    if task.startswith("L2-"):
        return "L2"
    if task.startswith("L3-"):
        return "L3"
    if task.startswith("L4-"):
        return "L4"
    if task in {"L5-1", "L5-2", "L5-3"}:
        return task
    return None


def build_level_grouped_summary_block(rows: list[Dict[str, Any]]) -> str:
    """
    and rewrite_level_grouped_summary.py Alignment：
    - If there is judge.correct（yes/no）Press mcot judge Calculator
    - Otherwise, press correct Boolean fields;if missing answer_matches_gt(prediction, gt)
    """
    use_mcot = any(isinstance(r.get("judge"), dict) and str(r.get("judge", {}).get("correct", "")).strip() for r in rows)
    grouped: Dict[str, Dict[str, int]] = defaultdict(_empty_stat)

    for r in rows:
        task = str(r.get("task", "")).strip()
        group = _group_for_task(task)
        if group is None:
            continue
        s = grouped[group]
        if use_mcot:
            judge = r.get("judge", {}) or {}
            if not isinstance(judge, dict):
                judge = {}
            s["total"] += 1
            if _safe_yes(judge.get("correct")):
                s["correct"] += 1
            if _safe_yes(judge.get("grounding_ok")):
                s["grounding"] += 1
            if _safe_yes(judge.get("evidence_ok")):
                s["evidence"] += 1
            if _safe_yes(judge.get("reasoning_ok")):
                s["reasoning"] += 1
            if _safe_yes(judge.get("mcot_reasonable")):
                s["mcot"] += 1
            if _safe_yes(judge.get("overall")):
                s["overall"] += 1
        else:
            gt = str(r.get("gt") or "").strip()
            if not gt:
                continue
            s["total"] += 1
            cval = r.get("correct")
            if cval is not None:
                ok = cval is True
            else:
                ok = answer_matches_gt(str(r.get("prediction") or ""), gt)
            if ok:
                s["correct"] += 1
                s["overall"] += 1

    l1_3_sum = _empty_stat()
    for key in ("L1", "L2", "L3"):
        if key in grouped:
            _merge_stat(l1_3_sum, grouped[key])
    grouped["L1-L3"] = l1_3_sum

    l1_4_sum = _empty_stat()
    for key in ("L1", "L2", "L3", "L4"):
        if key in grouped:
            _merge_stat(l1_4_sum, grouped[key])
    grouped["L1-L4"] = l1_4_sum

    l5_sum = _empty_stat()
    for key in ("L5-1", "L5-2", "L5-3"):
        if key in grouped:
            _merge_stat(l5_sum, grouped[key])
    grouped["L5"] = l5_sum

    all_sum = _empty_stat()
    for g in ("L1", "L2", "L3", "L4", "L5-1", "L5-2", "L5-3"):
        if g in grouped:
            _merge_stat(all_sum, grouped[g])
    grouped["ALL"] = all_sum

    table_order = [
        "L1",
        "L2",
        "L3",
        "L1-L3",
        "L4",
        "L1-L4",
        "L5-1",
        "L5-2",
        "L5-3",
        "L5",
    ]
    header = "=" * 110
    sep = "-" * 110
    na_g, na_e, na_r, na_m = f"{'n/a':>9}", f"{'n/a':>8}", f"{'n/a':>9}", f"{'n/a':>8}"
    lines: list[str] = []
    lines.append("")
    lines.append(header)
    sub = "mcot judge" if use_mcot else "correct field or answer_matches_gt(pred,gt); judge cols n/a"
    lines.append(
        "[Level-Grouped Summary] "
        f"({sub}; L1-L3/L1-L4 aggregates; L5-1/2/3 + L5 aggregate)"
    )
    lines.append(
        f"{'Task':<10} | {'Total':<6} | {'Answer':<8} | {'Grounding':<9} | "
        f"{'Evidence':<8} | {'Reasoning':<9} | {'MCOT':<8} | {'Overall':<8}"
    )
    lines.append(sep)

    def fmt_row(name: str, st: Dict[str, int]) -> str:
        tot = st["total"]
        ans = f"{_pct(st['correct'], tot):>7.2f}%"
        ovl = f"{_pct(st['overall'], tot):>7.2f}%"
        if use_mcot:
            return (
                f"{name:<10} | "
                f"{tot:<6} | "
                f"{ans} | "
                f"{_pct(st['grounding'], tot):>8.2f}% | "
                f"{_pct(st['evidence'], tot):>7.2f}% | "
                f"{_pct(st['reasoning'], tot):>8.2f}% | "
                f"{_pct(st['mcot'], tot):>7.2f}% | "
                f"{ovl}"
            )
        ovl_rule = f"{_pct(st['correct'], tot):>7.2f}%"
        return (
            f"{name:<10} | "
            f"{tot:<6} | "
            f"{ans} | "
            f"{na_g} | "
            f"{na_e} | "
            f"{na_r} | "
            f"{na_m} | "
            f"{ovl_rule}"
        )

    for g in table_order:
        lines.append(fmt_row(g, grouped.get(g, _empty_stat())))
    lines.append(sep)
    lines.append(fmt_row("ALL", grouped["ALL"]))
    lines.append(header)
    return "\n".join(lines)


def build_strict_level_grouped_summary_block(rows: list[Dict[str, Any]]) -> str:
    """
    Keep the grouping hierarchy of build_level_grouped_summary_block, but use
    the same scoring rule as build_ascii_report: only correct is True counts.
    """
    grouped: Dict[str, Dict[str, int]] = defaultdict(_empty_stat)

    for r in rows:
        task = str(r.get("task", "")).strip()
        group = _group_for_task(task)
        if group is None:
            continue
        s = grouped[group]
        s["total"] += 1
        if r.get("correct") is True:
            s["correct"] += 1
            s["overall"] += 1

    aggregate_members = {
        "L1-L3": ("L1", "L2", "L3"),
        "L1-L4": ("L1", "L2", "L3", "L4"),
        "L5": ("L5-1", "L5-2", "L5-3"),
        "ALL": ("L1", "L2", "L3", "L4", "L5-1", "L5-2", "L5-3"),
    }
    for aggregate, members in aggregate_members.items():
        total = _empty_stat()
        for member in members:
            if member in grouped:
                _merge_stat(total, grouped[member])
        grouped[aggregate] = total

    table_order = [
        "L1",
        "L2",
        "L3",
        "L1-L3",
        "L4",
        "L1-L4",
        "L5-1",
        "L5-2",
        "L5-3",
        "L5",
    ]
    header = "=" * 110
    sep = "-" * 110
    na_g = f"{'n/a':>9}"
    na_e = f"{'n/a':>8}"
    na_r = f"{'n/a':>9}"
    na_m = f"{'n/a':>8}"
    lines: list[str] = [
        "",
        header,
        (
            "[Strict Level-Grouped Summary] "
            "(correct is True only; same scoring as the first summary; "
            "L1-L3/L1-L4 aggregates; L5-1/2/3 + L5 aggregate)"
        ),
        (
            f"{'Task':<10} | {'Total':<6} | {'Answer':<8} | {'Grounding':<9} | "
            f"{'Evidence':<8} | {'Reasoning':<9} | {'MCOT':<8} | {'Overall':<8}"
        ),
        sep,
    ]

    def fmt_row(name: str, st: Dict[str, int]) -> str:
        total = st["total"]
        accuracy = f"{_pct(st['correct'], total):>7.2f}%"
        return (
            f"{name:<10} | "
            f"{total:<6} | "
            f"{accuracy} | "
            f"{na_g} | "
            f"{na_e} | "
            f"{na_r} | "
            f"{na_m} | "
            f"{accuracy}"
        )

    for group in table_order:
        lines.append(fmt_row(group, grouped.get(group, _empty_stat())))
    lines.append(sep)
    lines.append(fmt_row("ALL", grouped["ALL"]))
    lines.append(header)
    return "\n".join(lines)


def merge_results(
    result_root: Path,
    image_field: str,
    output_jsonl: Path,
    qa_index: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Path:
    if not result_root.is_dir():
        raise FileNotFoundError(f"The result directory does not exist: {result_root}")
    qa_index = qa_index or {}

    rows: list[Dict[str, Any]] = []
    for task_dir in sorted(p for p in result_root.iterdir() if p.is_dir()):
        for jf in sorted(task_dir.glob("*.json")):
            try:
                raw = jf.read_text(encoding="utf-8")
            except OSError as exc:
                print(f"[warn] Could not read, skip: {jf} ({exc})")
                continue
            if not raw.strip():
                print(f"[warn] Empty file, skip: {jf}")
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"[warn] JSON Invalid, Skip: {jf} ({exc})")
                continue
            if not isinstance(obj, dict):
                print(f"[warn] JSON Root is not object, skip: {jf}")
                continue
            qid = str(obj.get("question_id") or "")
            meta = qa_index.get(qid, {})
            sc = obj.get("score") or {}
            rows.append(
                {
                    "question_id": obj.get("question_id"),
                    "task": obj.get("task"),
                    "question": meta.get("question"),
                    "gt": obj.get("gt"),
                    "prediction": obj.get("raw"),
                    "parsed_answer": sc.get("parsed_answer"),
                    "correct": sc.get("correct"),
                    "eval_method": sc.get("method"),
                    "image_field": image_field,
                    "image_path": meta.get("image_path"),
                    "judge": obj.get("judge"),
                }
            )

    rows.sort(key=lambda r: (str(r.get("task") or ""), str(r.get("question_id") or "")))

    task_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in rows:
        t_name = str(r.get("task") or "Unknown")
        task_stats[t_name]["total"] += 1
        if r.get("correct") is True:
            task_stats[t_name]["correct"] += 1

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    report = build_ascii_report(dict(task_stats), len(rows), str(output_jsonl))
    grouped_report = build_level_grouped_summary_block(rows)
    strict_grouped_report = build_strict_level_grouped_summary_block(rows)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if rows and report:
            f.write(report + "\n")
        if rows and grouped_report:
            f.write(grouped_report + "\n")
        if rows and strict_grouped_report:
            f.write(strict_grouped_report + "\n")
    return output_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Universal merge-only：Combined evaluation is ALL.jsonl（None model Fields）")
    parser.add_argument(
        "--result_root",
        type=Path,
        required=True,
        help="Results Directory (directly contains sub-directional directories for tasks, e.g. L1-1/L1-2/...）",
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=None,
        help="original QA Contents (optional, for completion) question/image_path）",
    )
    parser.add_argument(
        "--input_pattern",
        type=str,
        default="QA_*.jsonl",
        help="input_dir Down QA File Matching Mode",
    )
    parser.add_argument(
        "--image_field",
        type=str,
        default="previews",
        help="Image Fields：previews/rgb/chm/multi_image/rgb_only Wait.",
    )
    parser.add_argument(
        "--output_jsonl",
        type=Path,
        default=None,
        help="Output ALL.jsonl paths; default to result_root Contents",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="When not specified output_jsonl file name, default merged_{image_field}_ALL.jsonl",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_root = args.result_root.resolve()
    if args.output_jsonl is not None:
        out_path = args.output_jsonl.resolve()
    else:
        out_name = args.output_name or f"merged_{args.image_field}_ALL.jsonl"
        out_path = result_root / out_name

    qa_index: Optional[Dict[str, Dict[str, Any]]] = None
    if args.input_dir is not None and args.input_dir.is_dir():
        qa_index = _load_qa_index(args.input_dir.resolve(), args.input_pattern, args.image_field)
    elif args.input_dir is not None:
        print(f"[warn] input_dir Directory does not exist or is not：{args.input_dir}（Not completed question/image_path）")

    merged = merge_results(
        result_root=result_root,
        image_field=args.image_field,
        output_jsonl=out_path,
        qa_index=qa_index,
    )
    print(f"[ok] merged -> {merged}")


if __name__ == "__main__":
    main()
