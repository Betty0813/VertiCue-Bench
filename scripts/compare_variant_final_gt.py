#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple


def canonical_record(record: dict) -> str:
    """
    Build a canonical string for exact-content matching.
    By default we remove `id` because ids are often index-based.
    """
    payload = {k: v for k, v in record.items() if k != "id"}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} Rule {line_no} It’s not legal. JSON: {e}") from e
    return rows


def collect_variant_files(variant_root: Path) -> Dict[str, Path]:
    result: Dict[str, Path] = {}
    for p in sorted(variant_root.glob("**/gt*.jsonl")):
        task_name = p.parent.name
        result[task_name] = p
    return result


def collect_final_files(final_root: Path) -> Dict[str, Path]:
    result: Dict[str, Path] = {}
    for p in sorted(final_root.glob("**/gt*.jsonl")):
        task_name = p.parent.name
        result[task_name] = p
    return result


def match_indices(variant_rows: List[dict], final_rows: List[dict]) -> Tuple[List[Tuple[int, int]], List[int]]:
    final_bucket: Dict[str, deque] = defaultdict(deque)
    for idx, row in enumerate(final_rows):
        key = canonical_record(row)
        final_bucket[key].append(idx)

    matched: List[Tuple[int, int]] = []
    unmatched_variant: List[int] = []
    for v_idx, row in enumerate(variant_rows):
        key = canonical_record(row)
        if final_bucket[key]:
            f_idx = final_bucket[key].popleft()
            matched.append((v_idx, f_idx))
        else:
            unmatched_variant.append(v_idx)
    return matched, unmatched_variant


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(
        description="Comparison Variant_Robustness and final Reciprocal tasks gt jsonl，Output serial number map and unmatched serial number。"
    )
    parser.add_argument(
        "--variant-root",
        type=Path,
        default=data_dir / "Variant_Robustness",
        help="Variant_Robustness Root Directory",
    )
    parser.add_argument(
        "--final-root",
        type=Path,
        default=data_dir / "VertiCueBench",
        help="final Root Directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=data_dir / "Variant_Robustness" / "variant_final_match_report_1.json",
        help="Output Report JSON Path",
    )
    args = parser.parse_args()

    variant_files = collect_variant_files(args.variant_root)
    final_files = collect_final_files(args.final_root)
    common_tasks = sorted(set(variant_files) & set(final_files))

    missing_in_final = sorted(set(variant_files) - set(final_files))
    missing_in_variant = sorted(set(final_files) - set(variant_files))

    report = {
        "variant_root": str(args.variant_root),
        "final_root": str(args.final_root),
        "task_count_variant": len(variant_files),
        "task_count_final": len(final_files),
        "common_task_count": len(common_tasks),
        "missing_in_final": missing_in_final,
        "missing_in_variant": missing_in_variant,
        "tasks": {},
        "unmatched_variant_summary": {},
    }

    for task in common_tasks:
        variant_path = variant_files[task]
        final_path = final_files[task]
        variant_rows = read_jsonl(variant_path)
        final_rows = read_jsonl(final_path)

        matched, unmatched_variant = match_indices(variant_rows, final_rows)
        report["tasks"][task] = {
            "variant_file": str(variant_path),
            "final_file": str(final_path),
            "variant_count": len(variant_rows),
            "final_count": len(final_rows),
            "matched_count": len(matched),
            "mapping_variant_to_final": [
                {"variant_index": v_idx, "final_index": f_idx} for v_idx, f_idx in matched
            ],
            "unmatched_variant_indices": unmatched_variant,
        }
        report["unmatched_variant_summary"][task] = unmatched_variant

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Generated report: {args.output}")
    print(f"Number of public missions: {len(common_tasks)}")
    if missing_in_final:
        print(f"final Missing Tasks: {missing_in_final}")
    if missing_in_variant:
        print(f"Variant_Robustness Missing Tasks: {missing_in_variant}")
    print("Unmatched task Variant Serial number summary:")
    for task in common_tasks:
        unmatched = report["unmatched_variant_summary"][task]
        print(f"- {task}: {unmatched if unmatched else 'Match All'}")


if __name__ == "__main__":
    main()
