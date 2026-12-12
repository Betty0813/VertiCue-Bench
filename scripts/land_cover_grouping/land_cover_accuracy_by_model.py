#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Press land_cover ♪ Every model is counted ♪ ALL.jsonl Accuracy on。

Input:
- data/VertiCueBench/gt_*/L*/gt_*.jsonl (For question_id -> chm/naip Path)
- docs/metadata/files.csv (For chm/naip Path -> land_cover Value Category)
- outputs/evaluation/<model>/*ALL.jsonl (Results of each model sample, Ham question_id/correct)

Output:
- JSON: Every model, every model. land_cover Number of samples with accuracy
- CSV: flatten tables to make pictures

Command Line：
cd /path/to/Verticue_bench
python scripts/land_cover_grouping/land_cover_accuracy_by_model.py
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


LAND_COVER_ID_TO_NAME = {
    "11": "water",
    "21": "developed",
    "31": "barren",
    "41": "forest",
    "52": "shrubland",
    "71": "grassland",
    "81": "pasture",
    "82": "cultivated crop",
    "90": "wetland",
}


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # ALL.jsonl Possible addition at end ASCII Report, Skip
                continue
            if isinstance(obj, dict):
                yield obj


def normalize_data_path(p: str) -> str:
    """
    Unified path format, compatible:
    - data/VertiCueBench: chm/10-381/381/...
    - files.csv:     chm/10/381/...
    """
    p = (p or "").strip().replace("\\", "/")
    if not p:
        return p
    parts = p.split("/")
    if len(parts) >= 3 and parts[0] in {"chm", "naip"} and "-" in parts[1]:
        zone = parts[1].split("-")[0]
        return "/".join([parts[0], zone] + parts[2:])
    return p


def load_path_to_land_cover(files_csv: Path) -> Dict[str, str]:
    path_to_lc: Dict[str, str] = {}
    with files_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lc_id = str(row.get("land_cover", "")).strip()
            if not lc_id:
                continue
            for key in ("chm", "naip"):
                p = str(row.get(key, "")).strip()
                if p:
                    path_to_lc[normalize_data_path(p)] = lc_id
    return path_to_lc


def build_qid_to_land_cover(final_root: Path, path_to_lc: Dict[str, str]) -> Tuple[Dict[str, str], int]:
    qid_to_lc: Dict[str, str] = {}
    unmapped = 0
    gt_files = sorted(final_root.glob("gt_*/L*/gt_*.jsonl"))
    for gt_file in gt_files:
        for rec in iter_jsonl(gt_file):
            qid = str(rec.get("id") or "").strip()
            if not qid:
                continue
            chm_path = normalize_data_path(str(rec.get("chm_path", "")).strip())
            naip_path = normalize_data_path(str(rec.get("naip_path", "")).strip())
            lc_id = path_to_lc.get(chm_path) or path_to_lc.get(naip_path)
            if not lc_id:
                unmapped += 1
                continue
            qid_to_lc[qid] = lc_id
    return qid_to_lc, unmapped


def find_all_jsonl(model_dir: Path) -> Optional[Path]:
    matches = sorted(model_dir.glob("*ALL.jsonl"))
    return matches[0] if matches else None


def compute_for_model(all_jsonl: Path, qid_to_lc: Dict[str, str]) -> Tuple[Dict[str, Dict[str, float]], int]:
    """
    Back:
    - stats[land_cover_name] = {"n_samples": int, "n_correct": int, "accuracy": float}
    - n_missing_qid: The outcome document cannot be mapped land_cover Number of samples
    """
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n_samples": 0, "n_correct": 0})
    missing = 0
    for rec in iter_jsonl(all_jsonl):
        qid = str(rec.get("question_id") or "").strip()
        if not qid:
            continue
        lc_id = qid_to_lc.get(qid)
        if lc_id is None:
            missing += 1
            continue
        lc_name = LAND_COVER_ID_TO_NAME.get(lc_id, lc_id)
        counts[lc_name]["n_samples"] += 1
        if rec.get("correct") is True:
            counts[lc_name]["n_correct"] += 1

    out: Dict[str, Dict[str, float]] = {}
    for lc_name, c in sorted(counts.items(), key=lambda x: x[0]):
        n = c["n_samples"]
        k = c["n_correct"]
        out[lc_name] = {
            "n_samples": n,
            "n_correct": k,
            "accuracy": (k / n) if n > 0 else 0.0,
        }
    return out, missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Press land_cover Statistics per model accuracy")
    parser.add_argument(
        "--eval_results_root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "evaluation",
        help="Model result root directory (one model for each sub-directorate, including *ALL.jsonl）",
    )
    parser.add_argument(
        "--final_root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "VertiCueBench",
        help="data/VertiCueBench Root Directory",
    )
    parser.add_argument(
        "--files_csv",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs" / "metadata" / "files.csv",
        help="docs/metadata/files.csv Path",
    )
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "land_cover_grouping" / "land_cover_accuracy_by_model.json",
        help="Output JSON Path",
    )
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "land_cover_grouping" / "land_cover_accuracy_by_model.csv",
        help="Output CSV Path",
    )
    args = parser.parse_args()

    if not args.eval_results_root.is_dir():
        raise FileNotFoundError(f"eval_results_root Cannot initialise Evolution’s mail component.: {args.eval_results_root}")
    if not args.final_root.is_dir():
        raise FileNotFoundError(f"final_root Cannot initialise Evolution’s mail component.: {args.final_root}")
    if not args.files_csv.is_file():
        raise FileNotFoundError(f"files_csv Cannot initialise Evolution’s mail component.: {args.files_csv}")

    path_to_lc = load_path_to_land_cover(args.files_csv)
    qid_to_lc, qid_unmapped = build_qid_to_land_cover(args.final_root, path_to_lc)

    models: Dict[str, Dict[str, object]] = {}
    for model_dir in sorted(p for p in args.eval_results_root.iterdir() if p.is_dir()):
        all_jsonl = find_all_jsonl(model_dir)
        if all_jsonl is None:
            continue
        stats, missing = compute_for_model(all_jsonl, qid_to_lc)
        models[model_dir.name] = {
            "all_jsonl": str(all_jsonl),
            "n_missing_question_id_land_cover": missing,
            "by_land_cover": stats,
        }

    result = {
        "meta": {
            "eval_results_root": str(args.eval_results_root),
            "final_root": str(args.final_root),
            "files_csv": str(args.files_csv),
            "land_cover_id_to_name": LAND_COVER_ID_TO_NAME,
            "n_question_ids_mapped": len(qid_to_lc),
            "n_question_ids_unmapped_in_final": qid_unmapped,
        },
        "models": models,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "land_cover", "n_samples", "n_correct", "accuracy"])
        for model_name, m in sorted(models.items(), key=lambda x: x[0]):
            by_lc = m["by_land_cover"]  # type: ignore[index]
            for lc_name, s in sorted(by_lc.items(), key=lambda x: x[0]):  # type: ignore[union-attr]
                writer.writerow([model_name, lc_name, s["n_samples"], s["n_correct"], f"{s['accuracy']:.6f}"])

    print(f"[OK] JSON written to: {args.out_json}")
    print(f"[OK] CSV written to: {args.out_csv}")
    print(f"[INFO] mapped question_ids: {len(qid_to_lc)}, unmapped_in_final: {qid_unmapped}")
    print(f"[INFO] models processed: {len(models)}")


if __name__ == "__main__":
    main()

