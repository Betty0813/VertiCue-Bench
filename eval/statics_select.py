"""
Usage (Selection)）：

1）The results catalogue itself is a subset (only selected topics) json）——Don’t pass it. --selected：
   python statics_select.py -r eval_results/gemini-3-flash-preview_orcale

2）The results are full. Press again. eval_data/selected Queue Filter：
   python statics_select.py -r eval_results/gemini-3-flash-preview -s eval_data/selected
"""

import argparse
import json
import os
import re
from collections import defaultdict

_EVAL_ROOT = os.path.dirname(__file__)
# Default Path, Available -r / -s Overwrite
DEFAULT_RESULTS_DIR = os.path.join(_EVAL_ROOT, "eval_results", "gemini-3-flash-preview")
DEFAULT_SELECTED_DIR = os.path.join(_EVAL_ROOT, "eval_data", "selected")

TASK_PATTERN = re.compile(r"^L\d+-\d+$")


def load_selected_question_ids(selected_dir):
    """From selected_L*.jsonl Collect All question_id（Lower case is regularized）。"""
    ids = set()
    if not os.path.isdir(selected_dir):
        return ids
    for fname in sorted(os.listdir(selected_dir)):
        if not fname.startswith("selected_") or not fname.endswith(".jsonl"):
            continue
        path = os.path.join(selected_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                qid = obj.get("question_id")
                if qid:
                    ids.add(str(qid).lower())
    return ids


def load_selected_ids_by_level(selected_dir):
    """
    From File Name selected_L1.jsonl -> 'L1' Parsing level, return { 'L1': set(qid), ... }。
    """
    by_level = {}
    if not os.path.isdir(selected_dir):
        return by_level
    for fname in sorted(os.listdir(selected_dir)):
        if not fname.startswith("selected_") or not fname.endswith(".jsonl"):
            continue
        # selected_L3.jsonl -> L3
        mid = fname[len("selected_") : -len(".jsonl")]
        if not (mid.startswith("L") and len(mid) == 2 and mid[1].isdigit()):
            continue
        level = mid
        path = os.path.join(selected_dir, fname)
        s = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                qid = obj.get("question_id")
                if qid:
                    s.add(str(qid).lower())
        by_level[level] = s
    return by_level


def compute_accuracy(model_dir, selected_ids=None):
    """
    Results of statistical assessments。
    selected_ids Yes. None：There’s a list of people in the directory. question_id It’s... json All Scores（「And the results are a subset.」Mode）。
    Otherwise: only score question_id Samples falling in the collection.（「Full set + Organisation」Mode）。
    Back (level_stats, overall, seen_ids)；No filter seen_ids Gather for this score number。
    """
    level_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    overall = {"correct": 0, "total": 0}
    seen_ids = set()

    for task_name in sorted(os.listdir(model_dir)):
        if not TASK_PATTERN.match(task_name):
            continue
        task_path = os.path.join(model_dir, task_name)
        if not os.path.isdir(task_path):
            continue

        for fname in os.listdir(task_path):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(task_path, fname)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            qid = data.get("question_id")
            if not qid:
                continue
            qid_norm = str(qid).lower()
            if selected_ids is not None and qid_norm not in selected_ids:
                continue

            seen_ids.add(qid_norm)
            task = data.get("task") or task_name
            level = task.split("-")[0]
            ok = bool(data.get("score", {}).get("correct", False))
            level_stats[level]["total"] += 1
            if ok:
                level_stats[level]["correct"] += 1
            overall["total"] += 1
            if ok:
                overall["correct"] += 1

    return level_stats, overall, seen_ids


def print_report_compact(model_name, level_stats, overall, selected_by_level=None):
    """
    Output Levels L1–L5 And total accuracy。
    If provided selected_by_level，and display extra「Number of selected questions / And there was a result.」To detect the unrun levels。
    """
    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"{'='*55}")
    if selected_by_level:
        print(
            f"{'Level':<8} {'correct':<8} {'Score Queries':<10} {'Accuracy':<10} "
            f"{'Number of selected questions':<8} {'And there was a result.':<8}"
        )
        print("-" * 55)
        for level in ["L1", "L2", "L3", "L4", "L5"]:
            sel_n = len(selected_by_level.get(level, ()))
            s = level_stats.get(level, {"correct": 0, "total": 0})
            if s["total"] > 0:
                acc_s = f"{s['correct'] / s['total'] * 100:.1f}%"
            else:
                acc_s = "—"
            print(
                f"{level:<8} {s['correct']:<8} {s['total']:<10} {acc_s:<10} "
                f"{sel_n:<8} {s['total']:<8}"
            )
    else:
        print(f"{'Level':<10} {'correct':<8} {'Total':<8} {'Accuracy'}")
        print("-" * 45)
        for level in ["L1", "L2", "L3", "L4", "L5"]:
            if level not in level_stats:
                continue
            s = level_stats[level]
            acc = s["correct"] / s["total"] * 100 if s["total"] > 0 else 0
            print(f"{level:<10} {s['correct']:<8} {s['total']:<8} {acc:.1f}%")
    acc_all = overall["correct"] / overall["total"] * 100 if overall["total"] > 0 else 0
    print("-" * (55 if selected_by_level else 45))
    print(f"{'Overall':<8} {overall['correct']:<8} {overall['total']:<10} {acc_all:.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Press L1–L5 / Overall statistics WildBench Assessment json。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-r",
        "--results",
        default=DEFAULT_RESULTS_DIR,
        help=f"Table of the underlying results of the assessment (under Lx-y Subdirectories）。default: {DEFAULT_RESULTS_DIR}",
    )
    parser.add_argument(
        "-s",
        "--selected",
        default=None,
        metavar="DIR",
        help="Ham selected_L*.jsonl directory; if omitted, yes --results Score all topics in (outcome directory is subset)）。"
        f" Default (only with -s Reference when using together）: {DEFAULT_SELECTED_DIR}",
    )
    args = parser.parse_args()
    results_dir = os.path.abspath(args.results)

    if not os.path.isdir(results_dir):
        print(f"The result directory does not exist: {results_dir}")
        return

    filter_mode = args.selected is not None
    if filter_mode:
        selected_dir = os.path.abspath(args.selected)
        if not os.path.isdir(selected_dir):
            print(f"Can not get folder: %s: %s: {selected_dir}")
            return
        selected_ids = load_selected_question_ids(selected_dir)
        selected_by_level = load_selected_ids_by_level(selected_dir)
        if not selected_ids:
            print(f"Not received {selected_dir} Read any question_id")
            return
        level_stats, overall, seen_ids = compute_accuracy(results_dir, selected_ids)
    else:
        selected_by_level = None
        level_stats, overall, seen_ids = compute_accuracy(results_dir, None)

    name = os.path.basename(os.path.normpath(results_dir))
    print_report_compact(name, level_stats, overall, selected_by_level=selected_by_level)

    if filter_mode:
        n_sel = len(selected_ids)
        n_hit = len(seen_ids)
        n_miss = n_sel - n_hit
        print(f"\n Total selection {n_sel} Question, result directory hit {n_hit} Title", end="")
        if n_miss:
            print(f"，There’s another one. {n_miss} No match. json（Do not participate in score）。")
        else:
            print("。")
    else:
        print(f"\n Score Queries {overall['total']}（It’s all in the results directory. question_id Samples of the）。")


if __name__ == "__main__":
    main()
