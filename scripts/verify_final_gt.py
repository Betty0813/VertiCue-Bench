"""Recompute L5 references from reviewed attributes and released spatial measurements.

This verifies the final decision rules, not the pixel annotations. Only the final
comparison reads reference answers. Historical scores and winning labels are
never used to infer a new answer.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cmd_type(cover, height, params):
    if cover not in params["T_range"] or height is None:
        return None
    limits = params["T_range"][cover]
    lo, hi = limits["T_low"], limits["T_high"]
    n = params["K_T"]
    cuts = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    cuts[-1] = hi
    score = sum(height > x for x in cuts) / n
    if cover == "forest" and score >= params["P_HIGH"]:
        return "mature high-canopy forest"
    if score <= params["P_LOW"]:
        return {"forest": "young forest", "shrubland": "low-stature shrubland"}.get(cover)
    return None


def osp(metrics, candidates, params):
    # Normalize over all three sites, including water-ineligible distractors.
    weights = params["score_weights"]
    terms = {"in_mean": -weights["a"], "in_std": -weights["b"],
             "in_frac_gt_open": -weights["c"], "ring_mean": weights["d"],
             "ring_frac_gt_shelter": weights["e"]}
    score = dict.fromkeys(candidates, 0.0)
    for field, weight in terms.items():
        values = {k: float(metrics[k][field]) for k in candidates}
        if not all(map(math.isfinite, values.values())):
            raise ValueError(f"Invalid spatial measurement: {field}")
        low, high = min(values.values()), max(values.values())
        if high != low:
            for k, value in values.items():
                score[k] += weight * (value - low) / (high - low)
    water = {k: float(v["audited_water_fraction"]) for k, v in candidates.items()}
    if not all(0 <= v <= 1 for v in water.values()):
        raise ValueError("Invalid reviewed water fraction")
    eligible = sorted((k for k in score if water[k] < params["water"]["P_water_hard"]),
                      key=score.get, reverse=True)
    if not eligible or water[eligible[0]] > params["water"]["P_water_ok"]:
        raise ValueError("No eligible OSP winner")
    margin = None
    if len(eligible) > 1:
        margin = score[eligible[0]] - score[eligible[1]]
        if margin < params["stability"]["delta_score"]:
            raise ValueError("OSP margin below the required minimum")
    return eligible[0], len(eligible), margin


def decide(task, evidence, candidates, config):
    if task == "L5-3":
        return osp(evidence["metrics"], candidates, config["L5_4"])
    winners = []
    for key, item in candidates.items():
        cover = item["audited_candidate_land_cover"]
        value = item["audited_mean_height_m"]
        if not value:
            continue  # The reviewed mask does not support a valid mean.
        height = float(value)
        if not math.isfinite(height):
            raise ValueError("Invalid height")
        if task == "L5-1":
            target = evidence["target"]
            lo, hi = target["T_range_m"]
            match = cover == target["x"] and lo <= height <= hi
        else:
            match = cmd_type(cover, height, config["L5_3"]) == evidence["target"]
        if match:
            winners.append(key)
    if len(winners) != 1:
        raise ValueError(f"Expected one matching option, got {winners}")
    return winners[0], 1, None


def keyed(path, field):
    result = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            if item[field] in result:
                raise ValueError(f"Duplicate {field} in {path}")
            result[item[field]] = item
    return result


def verify(data_root, attributes):
    config = json.loads((ROOT / "configs/l5_config.jsonl").read_text(encoding="utf-8-sig"))
    candidates = defaultdict(dict)
    with attributes.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            qid, k = row["question_id"], row["candidate_id"]
            if k in candidates[qid]:
                raise ValueError(f"Duplicate candidate {qid}/{k}")
            candidates[qid][k] = row
    details = []
    for number, expected in enumerate((100, 95, 76), 1):
        task = f"L5-{number}"
        qa = keyed(ROOT / f"eval/eval_data/VertiCueBench/raw/QA_L5_{number}.jsonl", "question_id")
        gt = keyed(data_root / f"VertiCueBench/gt_l5/{task}/gt_l5_{number}.jsonl", "id")
        if set(qa) != set(gt) or len(gt) != expected:
            raise ValueError(f"ID or count mismatch in {task}")
        for qid, item in gt.items():
            opts = candidates[qid]
            if set(opts) != {o["key"] for o in item["options"]} or any(
                    c["task"] != task for c in opts.values()) or qa[qid]["task"] != task:
                raise ValueError(f"Candidate or task mismatch for {qid}")
            try:
                winner, count, margin = decide(task, item["evidence_gt"], opts, config)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{qid}: {error}") from error
            refs = {qa[qid]["gt"], item["gt"], *(v["final_gt"] for v in opts.values())}
            if refs != {winner}:
                raise ValueError(f"{qid}: computed {winner}, reference fields {refs}")
            details.append(dict(task=task, question_id=qid, computed=winner, reference=item["gt"],
                                eligible_options=count, osp_margin=margin))
    if set(candidates) != {x["question_id"] for x in details} or sum(map(len, candidates.values())) != 818:
        raise ValueError("Unexpected candidate inventory")
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--candidates", type=Path, default=ROOT / "docs/metadata/reviewed_l5_candidates.csv")
    parser.add_argument("--output", type=Path, help="Optional CSV of per-question decisions")
    args = parser.parse_args()
    results = verify(args.data_root, args.candidates)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print("Verified", len(results), "L5 references", dict(Counter(x["task"] for x in results)))
