"""Freeze the original inputs and create balanced option permutations for AE-3."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/statistical_analysis"))
from core import canon_gt, question, sha, write_csv, write_json  # noqa: E402
sys.path.pop(0)

EVAL = ROOT / "eval"
BASE_INPUT = EVAL / "eval_data/VertiCueBench/raw"
WEIGHTS = ROOT / "Open_model/Qwen3.5-9B"
HISTORICAL = Path(__import__("os").getenv("VERTICUE_REFERENCE_RESULTS", str(ROOT / "outputs/raw/merged_previews_ALL.jsonl")))
VERSION = ROOT / "outputs/repetition_and_option_order/v1_20261127"
RUNS = {"reference": "original", "run_repeat_1": "original", "run_repeat_2": "original",
        "run_shuffle_1": "shuffle_1", "run_shuffle_2": "shuffle_2"}
NEW_RUNS = tuple(name for name in RUNS if name != "reference")
REFERENCE_SNAPSHOT = "reference_raw.jsonl"
SEED = 20261127
LABELS = "ABCD"
MARK = re.compile(r"(?<!\S)([A-D])\.[ \t]+")
DEPENDENT = re.compile(
    r"\b(?:first|second|third|fourth|last|previous|next)\s+(?:listed\s+)?(?:option|choice|answer)\b"
    r"|\b(?:option|choice)\s+[ABCD]\b|\b(?:all|none|both) of the above\b", re.I
)
SYSTEM = re.compile(r'system_prompt = """(.*?)"""', re.S)


def rows(file):
    with Path(file).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.lstrip().startswith("{"):
                yield json.loads(line)


def dump_lines(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for q in records:
            print(json.dumps(q, ensure_ascii=False), file=stream)


def dataset(path):
    result = {}
    for file in sorted(path.glob("QA_*.jsonl")):
        for row in rows(file):
            key = row["question_id"]
            if key in result:
                raise ValueError(f"Duplicate question: {key}")
            result[key] = row
    return result


def split_options(text, keys):
    matches = list(MARK.finditer(text))[-len(keys):]
    if [m[1] for m in matches] != keys or DEPENDENT.search(text[:matches[0].start()]):
        raise ValueError("ambiguous option boundaries or stem depends on answer positions")
    end = [m.start() for m in matches[1:]] + [len(text)]
    chunks = [text[m.end():i] for m, i in zip(matches, end)]
    payload = [chunk.rstrip() for chunk in chunks]
    if not all(payload) or len(set(payload)) != len(keys) or any(DEPENDENT.search(p) for p in payload):
        raise ValueError("duplicate, empty, or order-dependent option content")
    prefixes = [m[0] for m in matches]
    spaces = [chunk[len(segment):] for chunk, segment in zip(chunks, payload)]
    stem = text[:matches[0].start()]
    assert stem + "".join(p + t + s for p, t, s in zip(prefixes, payload, spaces)) == text
    return stem, prefixes, payload, spaces


def shift_plan(by_task):
    rotations = {}
    for task, records in sorted(by_task.items()):
        ids = sorted(records)
        Random(f"{SEED}/{task}").shuffle(ids)
        k = records[ids[0]]
        assert all(v == k for v in records.values())
        cycle = {2: [(1, None)], 3: [(1, 2), (2, 1)],
                 4: [(1, 2), (2, 3), (3, 1), (1, 3), (2, 1), (3, 2)]}[k]
        rotations.update({qid: cycle[i % len(cycle)] for i, qid in enumerate(ids)})
    return rotations


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    original = dataset(BASE_INPUT)
    assert len(original) == 1517 and len({r["task"] for r in original.values()}) == 17
    sources = {}
    for p in sorted(BASE_INPUT.glob("QA_*.jsonl")):
        _, level, number = p.stem.split("_")
        task = f"{level}-{number}"
        path = ROOT / "data/VertiCueBench" / f"gt_{level.lower()}" / task / f"gt_{level.lower()}_{number}.jsonl"
        for record in rows(path):
            if record["id"] in sources:
                raise ValueError("Duplicate GT")
            sources[record["id"]] = (path, record)
    assert sources.keys() == original.keys()
    historic = list(rows(HISTORICAL))
    assert len(historic) == len(original) and {r["question_id"] for r in historic} == original.keys()
    hist_gt = sum(canon_gt(r["gt"]) == canon_gt(original[r["question_id"]]["gt"]) for r in historic)
    assert hist_gt == len(original)

    manifests, excluded, fields, by_task = [], [], {}, defaultdict(dict)
    totals = Counter()
    for qid, row in original.items():
        gt_path, record = sources[qid]
        q = question(row, record)
        task, kind, keys = q["task"], q["question_type"], q["answer_space"]
        image = ROOT / row["images"]["previews"]
        if not image.is_file():
            raise FileNotFoundError(image)
        entry = {"question_id": qid, "task": task, "kind": kind, "gt": q["gt"],
                 "answer_space": keys, "image": str(image), "image_sha256": sha(image),
                 "gt_source": str(gt_path), "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest()}
        manifests.append(entry)
        if kind != "unique_multiple_choice":
            excluded.append(dict(question_id=qid, task=task, reason=kind))
            continue
        assert keys == list(LABELS[:len(keys)])
        try:
            fields[qid] = split_options(row["question"], keys)
        except ValueError as err:
            excluded.append(dict(question_id=qid, task=task, reason=str(err)))
            continue
        by_task[task][qid] = len(keys)
        totals[len(keys)] += 1

    shifts = shift_plan(by_task)
    ids = {q["question_id"]: q for q in manifests}
    variants = defaultdict(lambda: defaultdict(list))
    mappings, shift_counts = [], Counter()
    for qid, row in original.items():
        if qid not in shifts:
            continue
        stem, prefixes, payload, spaces = fields[qid]
        keys = ids[qid]["answer_space"]
        original_ids = {key: f"{qid}:{key}" for key in keys}
        options = [{"label": k, "option_id": original_ids[k], "text": p} for k, p in zip(keys, payload)]
        entry = {"question_id": qid, "task": row["task"], "options": options,
                 "stem": stem, "original_label_to_option_id": original_ids,
                 "gt_option_id": original_ids[ids[qid]["gt"]], "variants": {}}
        for index, distance in enumerate(shifts[qid], 1):
            if distance is None:
                continue
            n = len(keys)
            name = f"shuffle_{index}"
            assignment = keys[distance:] + keys[:distance]
            assigned = dict(zip(keys, assignment))
            inverse = {value: label for label, value in assigned.items()}
            current = [payload[keys.index(assigned[k])] for k in keys]
            text = stem + "".join(a+b+c for a,b,c in zip(prefixes,current,spaces))
            shuffled_gt = inverse[ids[qid]["gt"]]
            assert text != row["question"] and current[keys.index(shuffled_gt)] == payload[keys.index(ids[qid]["gt"])]
            assert sorted(current) == sorted(payload)
            item = dict(row, question=text, gt=shuffled_gt)
            assert {k:v for k,v in item.items() if k not in ("question","gt")} == {k:v for k,v in row.items() if k not in ("question","gt")}
            variants[name][row["task"]].append(item)
            label_to_id = {key: original_ids[value] for key,value in assigned.items()}
            entry["variants"][name] = {
                "left_shift": distance, "gt": shuffled_gt,
                "label_to_option_id": label_to_id,
                "option_id_to_label": {value:key for key,value in label_to_id.items()},
                "question_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            shift_counts[row["task"], name, distance] += 1
        mappings.append(entry)

    out.mkdir(parents=True)
    inputs = out / "inputs"
    (inputs / "original").mkdir(parents=True)
    for p in sorted(BASE_INPUT.glob("QA_*.jsonl")):
        shutil.copyfile(p, inputs / "original" / p.name)
        assert sha(p) == sha(inputs / "original" / p.name)
    for name, by_group in variants.items():
        (inputs / name).mkdir()
        for task, data in by_group.items():
            dump_lines(inputs / name / ("QA_" + task.replace("-", "_") + ".jsonl"), data)

    counts = {run: len(dataset(inputs / group)) for run, group in RUNS.items()}
    assert counts["run_shuffle_1"] == sum(totals.values())
    assert counts["run_shuffle_2"] == totals[3] + totals[4]
    assert sum(shift_counts.values()) == totals[2] + 2 * (totals[3] + totals[4])
    for item in mappings:
        orders = item["variants"]
        assert ("shuffle_2" in orders) == (len(item["options"]) > 2)
        assert len({0, *(v["left_shift"] for v in orders.values())}) == 1 + len(orders)
    dump_lines(out / "input_manifest.jsonl", manifests)
    dump_lines(out / "option_mapping.jsonl", mappings)
    write_csv(out / "excluded_from_shuffles.csv", excluded)
    write_csv(out / "shift_distribution.csv", [
        dict(task=t, variant=v, left_shift=s, count=n) for (t,v,s),n in sorted(shift_counts.items())
    ])

    smoke_tasks = {"original": ["L1-2","L1-3","L2-4","L3-2","L4-1","L5-2","L5-3"],
                   "shuffle_1": ["L4-1","L5-2","L5-3"], "shuffle_2": ["L4-1","L5-3"]}
    smoke = out / "smoke_inputs"
    for name, tasks in smoke_tasks.items():
        (smoke / name).mkdir(parents=True)
        for task in tasks:
            f = "QA_" + task.replace("-", "_") + ".jsonl"
            dump_lines(smoke / name / f, [next(rows(inputs / name / f))])

    reference = out / REFERENCE_SNAPSHOT
    shutil.copyfile(HISTORICAL, reference)
    reference_record = {"kind": "historical_raw", "source": str(HISTORICAL),
                        "snapshot": REFERENCE_SNAPSHOT, "sha256": sha(reference),
                        "rows": len(historic), "selection": "author selected existing main-benchmark Raw"}
    write_json(out / "historical_reference_audit.json", {
        "path": str(HISTORICAL), "sha256": sha(HISTORICAL), "rows": len(historic),
        "exact_question_id_match": True, "matching_gt_count": hist_gt,
        "with_question": sum(bool(s.get("question")) for s in historic),
        "with_image_path": sum(bool(s.get("image_path")) for s in historic),
        "reuse_for_repeat_comparison": True, "selection": "author selected existing main-benchmark Raw",
        "snapshot": str(reference),
        "protocol_evidence": "Question IDs and GT match; archived per-request inputs and exact settings were not recorded.",
    })
    cfg = {"model": "Qwen/Qwen3.5-9B", "checkpoint": str(WEIGHTS), "condition": "Raw",
           "qa_source": str(BASE_INPUT), "image_field": "previews",
           "runs": RUNS, "run_counts": counts, "new_run_counts": {k: counts[k] for k in NEW_RUNS},
           "reference": reference_record, "shuffle_seed": SEED, "choice_counts": dict(totals),
           "excluded_counts": dict(Counter(r["task"] for r in excluded)),
           "protocol": {"system_prompt": SYSTEM.search((EVAL/"utils.py").read_text())[1],
                        "temperature": 0.0, "presence_penalty": 1.5, "max_tokens": None,
                        "explicit_inference_seed": None, "image_order": "text then previews",
                        "api": "localhost Chat Completions", "tool": False, "oracle": False,
                        "max_model_len": 262144, "tensor_parallel_size": 2, "reasoning_parser": "qwen3",
                        "gpu_memory_utilization": 0.31, "workers": 12},
           "runtime_source_hashes": {f:sha(EVAL/f) for f in ("utils.py", "utils.py", "evaluate.py")},
           "checkpoint_sidecars": {p.name:sha(p) for p in sorted(WEIGHTS.glob("*.json"))},
           "weight_shards": {p.name:{"bytes":p.stat().st_size, "mtime_ns":p.stat().st_mtime_ns}
                             for p in sorted(WEIGHTS.glob("*.safetensors"))},
           "input_hashes": {str(p.relative_to(out)):sha(p) for p in sorted(inputs.rglob("QA_*.jsonl"))},
           "scoring": "AE-3 offline final-answer rules with option IDs; same rules on all five runs"}
    assert cfg["weight_shards"], WEIGHTS
    write_json(out / "frozen_config.json", cfg)
    print("Frozen",out,counts,"choice counts",dict(totals), "exclusions",cfg["excluded_counts"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=VERSION)
    prepare(ap.parse_args().output.resolve())
