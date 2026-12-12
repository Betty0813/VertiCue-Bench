"""Reuse the local Raw evaluator and apply AE-3 option-aware offline scoring."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlparse
from unittest.mock import patch

from prepare import EVAL, VERSION, RUNS, NEW_RUNS, dataset, rows, sha, write_json
from core import ALIASES, FAIL, TAG, normalize

PREFIX = re.compile(r"^(?:(?:final\s+)?answer|\u7b54\u6848|\u9009\u9879)\s*[:：]\s*", re.I)
OPEN_TAG = re.compile(r"<\s*answer\b", re.I)
DIRECT = re.compile(r"(?:option\s+|\u9009\u9879\s*)?[\[(]?([A-D])[\])]?", re.I)
DESCRIBED = re.compile(r"([A-D])\s*[.):：、]\s*(.+)", re.I)
REGION = re.compile(r"(?:candidate|region|circle|roi|\u533a\u57df|\u5706\u5f62)[ -]?([A-D])", re.I)
IDENTITIES = {"L2-4", "L4-1", "L4-2", "L5-1", "L5-3"}


def text_key(s):
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    return re.sub(r"\s+", "", s.strip().rstrip(".。"))


def choice_value(fragment, question, options, table):
    s = PREFIX.sub("", str(fragment).strip().strip("*").strip(chr(96)).strip().rstrip(".。").strip())
    if direct := DIRECT.fullmatch(s):
        return table.get(direct[1].upper())
    names = {text_key(o["text"]): o["option_id"] for o in options}
    old = {o["label"]: o["option_id"] for o in options}
    for alias, label in ALIASES.get(question["task"], {}).items():
        if label in old:
            names.setdefault(text_key(alias), old[label])

    def semantic(text):
        match = REGION.fullmatch(text.strip())
        if match and question["task"] in IDENTITIES:
            return old.get(match[1].upper())
        return names.get(text_key(text))

    if mixed := DESCRIBED.fullmatch(s):
        value = table.get(mixed[1].upper())
        return value if value and value == semantic(mixed[2].strip("() ")) else None
    return semantic(s)


def score_result(record, question, meta, option_map, input_group):
    question = dict(question, answer_space=meta["answer_space"], question_type=meta["kind"])
    if option_map is None:
        status, value, _ = normalize(record, question)
        return status, value, value, meta["gt"]
    gt = option_map["gt_option_id"]
    if record is None:
        return "missing_record", None, None, gt
    method = (record.get("score") or {}).get("method")
    body = record.get("raw")
    if method in FAIL or record.get("error"):
        return "run_failure", None, None, gt
    if not isinstance(body, str) or not body.strip():
        return "empty_output", None, None, gt

    table = (option_map["original_label_to_option_id"] if input_group == "original"
             else option_map["variants"][input_group]["label_to_option_id"])
    tags = list(TAG.finditer(body))
    if tags:
        values = [choice_value(t[1], question, option_map["options"], table) for t in tags]
        value = values[-1] if len(set(values)) == 1 and not OPEN_TAG.search(body[tags[-1].end():]) else None
    elif OPEN_TAG.search(body):
        value = None
    else:
        final = re.split(r"</\s*think\s*>", body, flags=re.I)[-1]
        value = choice_value(final, question, option_map["options"], table)
    label = next((letter for letter, stable in table.items() if stable == value), None)
    status = "invalid_answer" if value is None else "correct" if value == gt else "wrong"
    return status, label, value, gt


def load_score_inputs(out):
    return ({r["question_id"]: r for r in rows(out / "input_manifest.jsonl")},
            {r["question_id"]: r for r in rows(out / "option_mapping.jsonl")})


def verify_frozen(out, verify_images=False):
    cfg = json.loads((out / "frozen_config.json").read_text())
    reference = cfg["reference"]
    assert reference["kind"] == "historical_raw"
    assert sha(out / reference["snapshot"]) == reference["sha256"]
    for f, expected in cfg["input_hashes"].items():
        assert sha(out/f) == expected, f
    for f, expected in cfg.get("manifest_hashes", {}).items():
        assert sha(out/f) == expected, f
    for f, expected in cfg.get("experiment_script_hashes", {}).items():
        assert sha(Path(__file__).parent/f) == expected, f
    for f, expected in cfg["runtime_source_hashes"].items():
        assert sha(EVAL/f) == expected, f
    for f, expected in cfg["checkpoint_sidecars"].items():
        assert sha(Path(cfg["checkpoint"])/f) == expected, f
    for f, saved in cfg["weight_shards"].items():
        stat = (Path(cfg["checkpoint"])/f).stat()
        assert (stat.st_size, stat.st_mtime_ns) == (saved["bytes"], saved["mtime_ns"]), f
    if verify_images:
        for row in rows(out / "input_manifest.jsonl"):
            assert sha(row["image"]) == row["image_sha256"], row["question_id"]
    return cfg


def evaluate(out, name):
    cfg = verify_frozen(out)
    port = os.environ.get("AE3_PORT", "23888")
    base_url = os.environ.setdefault("LOCAL_BASE_URL", f"http://127.0.0.1:{port}/v1")
    if urlparse(base_url).hostname != "127.0.0.1":
        raise ValueError("AE-3 Raw evaluation requires a loopback LOCAL_BASE_URL")
    sys.path.insert(0, str(EVAL))
    evaluator = importlib.import_module("evaluate")
    smoke = name.startswith("smoke_")
    group = name.removeprefix("smoke_") if smoke else RUNS[name]
    source = out / ("smoke_inputs" if smoke else "inputs") / group
    output = out / ("smoke_results" if smoke else "runs") / name
    output.mkdir(parents=True, exist_ok=True)
    qa = dataset(source)
    metadata, options = load_score_inputs(out)

    def offline_score(item, raw, _client, _judge_model):
        qid = item["question_id"]
        status, label, selected, gt = score_result({"raw": raw}, qa[qid], metadata[qid], options.get(qid), group)
        return {"method": "ae3_offline", "correct": status == "correct", "status": status,
                "parsed_answer": label, "answer_content_id": selected, "gt_content_id": gt}

    sys.argv = [evaluator.__file__, "--input", str(source), "--model", cfg["model"], "--image_field",
                cfg["image_field"], "--output", str(output), "--skip_existing",
                "--workers", str(cfg["protocol"]["workers"])]
    with patch.object(evaluator, "evaluate_answer", offline_score):
        evaluator.main()
    files = output / cfg["model"]
    saved = sum((files / q["task"] / (qid + ".json")).is_file() for qid, q in qa.items())
    write_json(output / "run_status.json", {"run_id": name, "expected": len(qa), "saved": saved,
                                           "finished_pass": True, "input_group": group,
                                           "frozen_config_sha256": sha(out / "frozen_config.json")})
    print(f"{name}: {saved}/{len(qa)} JSON records saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=VERSION)
    p.add_argument("run", choices=[*NEW_RUNS, "smoke_original", "smoke_shuffle_1", "smoke_shuffle_2"])
    a = p.parse_args()
    evaluate(a.output.resolve(), a.run)
