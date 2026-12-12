"""Build Oracle QA from measurements at the benchmark's reference geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

import chm_tool


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def reference_queries(task, record):
    """Yield a descriptive label, the evaluation tool, and its arguments."""
    roi = record.get("roi")
    width, height = record.get("image_size") or (256, 256)
    box_tool = chm_tool.get_chm_box_depth

    def box(label, bounds, key="only"):
        return label, box_tool, {
            "subimage_key": key, **dict(zip(("c0", "r0", "c1", "r1"), bounds))
        }

    def quadrants(bounds):
        x0, y0, x1, y1 = bounds
        mx, my = (x0 + x1) // 2, (y0 + y1) // 2
        yield box("Upper-left quadrant", (x0, y0, mx, my))
        yield box("Upper-right quadrant", (mx, y0, x1, my))
        yield box("Lower-left quadrant", (x0, my, mx, y1))
        yield box("Lower-right quadrant", (mx, my, x1, y1))

    if task.startswith("L1-"):
        for key, (col, row) in sorted(roi.items()):
            yield f"Point {key}", chm_tool.get_chm_point_depth, {
                "subimage_key": "only", "col": col, "row": row
            }
    elif task in {"L2-1", "L2-2", "L2-4"}:
        for key, bounds in sorted(roi.items()):
            yield box(f"Region {key}", bounds)
    elif task == "L2-3":
        yield from quadrants(roi["A"])
    elif task in {"L3-1", "L3-3"}:
        yield from quadrants((0, 0, width, height))
    elif task == "L3-2":
        direction = record["trend_direction"]
        length = width if direction == "left_to_right" else height
        for index in range(4):
            start = index * length // 4
            end = (index + 1) * length // 4
            if direction == "left_to_right":
                yield box(f"Strip {index + 1} from the left", (start, 0, end, height))
            elif direction == "top_to_bottom":
                yield box(f"Strip {index + 1} from the top", (0, start, width, end))
            else:
                raise ValueError(f"Unsupported trend direction: {direction}")
    elif task == "L4-1":
        for key, bounds in sorted(roi.items()):
            yield box(f"Region {key}", bounds, key)
        if record.get("query_box"):
            yield box("Target region", record["query_box"])
    elif task == "L4-2":
        w, h = record["roi_size"]
        for key in sorted(record["chm_boxes"]):
            yield box(f"Candidate {key}", (0, 0, w, h), key)
    elif task == "L4-3":
        for key in ("left", "right"):
            yield box(f"{key.title()} image", (0, 0, width, height), key)
    elif task in {"L5-1", "L5-2"}:
        paths = record["evidence_gt"]["per_option_paths"]
        w, h = paths["image_size"]
        keys = dict(zip("ABCD", "ABCD")) if task == "L5-1" else {"up": "A", "low": "B"}
        for key, label in keys.items():
            yield box(f"Candidate {label}", (0, 0, w, h), key)
    elif task == "L5-3":
        geometry = record["evidence_gt"]["roi"]
        radii = list(dict.fromkeys([geometry["r_in"], *geometry["r_out_range"]]))
        for key, (col, row) in sorted(geometry["centers_rc"].items()):
            for radius in radii:
                yield f"Candidate {key}, disk of radius {radius} px", chm_tool.get_chm_circle_depth, {
                    "subimage_key": "only", "col": col, "row": row, "radius": radius
                }
    else:
        raise ValueError(f"Unsupported task: {task}")


def measure(question, spatial):
    """Attach physical evidence without including the reference answer in the prompt."""
    qid = question["question_id"]
    measurements = []
    metadata = {"question_id", "subimage_key", "chm_path_used", "debug"}
    with patch.object(chm_tool, "_get_record", return_value=("reference geometry", spatial)):
        for label, tool, args in reference_queries(question["task"], spatial):
            result = tool(question_id=qid, **args)
            if not result["success"]:
                raise ValueError(f"{qid}, {label}, {args}: {result.get('error', 'measurement failed')}")
            measurements.append({
                "label": label, "tool": tool.__name__, "arguments": args,
                "result": {key: val for key, val in result.items() if key not in metadata}
            })
    if not measurements:
        raise ValueError(f"No reference queries for {qid}")
    evidence = ["[CHM TOOL OUTPUT AT REFERENCE LOCATION]"]
    for measurement in measurements:
        evidence.append(f"{measurement['label']}: {json.dumps(measurement['result'], allow_nan=False)}")
    return dict(question, oracle_chm=measurements, oracle_prompt="\n".join(evidence))


def generate(input_dir, output_dir, gt_index=None):
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if input_dir == output_dir:
        raise ValueError("Use a separate directory for the generated Oracle QA.")
    files = sorted(input_dir.glob("QA_*.jsonl"))
    if not files:
        raise ValueError(f"No QA JSONL files under {input_dir}")
    spatial = None
    if gt_index is not None:
        items = records(gt_index)
        spatial = {row["id"]: row for row in items}
        if len(spatial) != len(items):
            raise ValueError(f"Duplicate question IDs in {gt_index}")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for file in files:
        result = []
        for row in records(file):
            qid = row["question_id"]
            gt = spatial[qid] if spatial is not None else chm_tool._get_record(qid)[1]
            if str(row["gt"]) != str(gt["gt"]):
                raise ValueError(f"QA/GT mismatch for {qid}")
            result.append(measure(row, gt))
        with (output_dir / file.name).open("w", encoding="utf-8") as stream:
            for row in result:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        counts[file.name] = len(result)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "eval/eval_data/VertiCueBench/raw")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gt-index", type=Path, help="Reference records for an external or counterfactual subset")
    args = parser.parse_args()
    print(json.dumps(generate(args.input_dir, args.output_dir, args.gt_index), indent=2))


if __name__ == "__main__":
    main()
