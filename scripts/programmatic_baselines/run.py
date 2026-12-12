"""Run one frozen AE-4 method in the selected split. Records are per question."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.request import ProxyHandler, build_opener

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("WILDBENCH_ROOT", HERE.parent.parent)).resolve()
OUT = PROJECT / "outputs/programmatic_baselines"
METHODS = ("sp_chm", "pgu_check")
TERMINAL = {"submitted", "submission_failure", "program_failure", "length_truncated"}
INFRA = {"infrastructure_error", "infra_error_pending"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(method):
    cfg = {**read_json(HERE / "configs/common.json"), **read_json(HERE / "configs" / (method + ".json"))}
    cfg["prompt_file"] = str(HERE / cfg["prompt_file"])
    port = int(os.getenv("AE4_PORT", "18124"))
    cfg["base_url"] = f"http://127.0.0.1:{port}/v1"
    return cfg


def public_inputs(cfg, scope):
    result = {}
    files = sorted((PROJECT / cfg["input_dir"]).glob("QA_*.jsonl"))
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            qid = raw["question_id"]
            if qid in result or not re.fullmatch(r"l[1-5]_\d+_\d+", qid):
                raise ValueError(f"Unexpected or repeated question id {qid}")
            result[qid] = (raw["task"], raw["question"], PROJECT / raw["images"][cfg["image_field"]])
    if len(result) != cfg["expected_samples"] or len({v[0] for v in result.values()}) != cfg["expected_tasks"]:
        raise ValueError("The input does not match the full 1517-question, 17-task benchmark")
    if scope == "smoke":
        return {qid: result[qid] for qid in cfg["smoke_ids"]}
    return result


@contextmanager
def exclusive_run(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute_item(directory, cfg, qid, task, question, preview, *, run_one_fn=None, broker_cls=None):
    from chm_bridge import Broker
    from framework import run_one

    target = directory / "records" / (qid + ".json")
    history = directory / "attempts" / qid
    attempts = sorted(history.glob("*.json"))
    previous = read_json(attempts[-1]) if attempts else (read_json(target) if target.exists() else None)
    if previous and previous["status"] in TERMINAL:
        if not target.exists() or read_json(target) != previous:
            write_json(target, previous)
        return previous
    if previous and previous["status"] not in INFRA:
        raise RuntimeError(f"Unrecognized previous status for {qid}: {previous['status']}")
    if previous and not attempts:
        write_json(history / "0000_legacy.json", previous)
    index = int(previous.get("attempt_index", 1)) + 1 if previous else 1
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    start = time.monotonic()
    outcome = {"final_answer": None, "trajectory": [], "steps": 0, "tool_trace": [],
               "tool_calls": 0, "model_requests": 0, "code_executions": 0,
               "chm_queries": 0, "input_tokens": None, "output_tokens": None}
    try:
        if not preview.is_file():
            raise FileNotFoundError(preview)
        with (broker_cls or Broker)(qid, budget=cfg["tool_budget"]) as broker:
            try:
                outcome.update((run_one_fn or run_one)(
                    question=question, image_paths=[str(preview)], config=cfg,
                    work_dir=str(directory / "sessions"), broker=broker, session_id=qid + "_" + attempt))
            finally:
                outcome["tool_trace"] = broker.trace
                outcome["tool_calls"] = outcome["chm_queries"] = len(broker.trace)
                outcome["executed_tool_calls"] = sum(bool(e["executed"]) for e in broker.trace)
                outcome["denied_over_budget"] = broker.denied_over_budget
                if broker.infrastructure_errors:
                    existing = outcome.get("error") or ""
                    reasons = dict.fromkeys(filter(None, [existing, *broker.infrastructure_errors]))
                    outcome.update(status="infrastructure_error", final_answer=None, error=" | ".join(reasons))
        if outcome.get("status") not in TERMINAL | INFRA:
            raise ValueError("Invalid framework status")
    except Exception as exc:
        outcome.update(status="infrastructure_error", final_answer=None, error=f"{type(exc).__name__}: {exc}")
    outcome.update(question_id=qid, task=task, method=cfg["method"], attempt_id=attempt, attempt_index=index,
                   elapsed_seconds=time.monotonic()-start)
    write_json(history / (f"{index:04d}_" + attempt + ".json"), outcome)
    write_json(target, outcome)
    print(f"{cfg['method']} {qid} attempt {index} {outcome['status']}", flush=True)
    return outcome


def run(method, scope, run_id):

    cfg = settings(method)
    data = public_inputs(cfg, scope)
    if run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Invalid run ID")
    directory = OUT / scope / run_id / method
    with exclusive_run(directory):
        files = [HERE / "configs/common.json", HERE / "configs" / (method + ".json"), Path(cfg["prompt_file"]),
                 *(HERE / name for name in ("run.py", "framework.py", "reply_parser.py", "kernel_isolation.py",
                                            "chm_bridge.py", "chm_kernel_client.py")),
                 *sorted((PROJECT / cfg["input_dir"]).glob("QA_*.jsonl")),
                 *(PROJECT / "eval" / name for name in ("chm_tool.py", "utils.py", "tool_schema.py"))]
        if scope == "full":
            files.extend([HERE / "report.py", *(PROJECT / "scripts/statistical_analysis" / name
                          for name in ("run.py", "core.py", "audits.py")),
                          PROJECT / "scripts/l5_error_analysis/audit.py"])
        stamp = {"settings": {k: v for k, v in cfg.items() if k != "base_url"}, "scope": scope, "run_id": run_id,
                 "files": {str(p): sha(p) for p in files},
                 "spatialclaw": read_json(HERE / "configs/spatialclaw_source.json")["commit"]}
        snapshot = directory / "config_snapshot.json"
        if snapshot.exists() and read_json(snapshot) != stamp:
            raise RuntimeError(f"Configuration changed since this run: {snapshot}")
        write_json(snapshot, stamp)
        # Local vLLM only. The model name must also match at the service.
        with build_opener(ProxyHandler({})).open(cfg["base_url"] + "/models", timeout=6) as resp:
            if cfg["model"] not in {m["id"] for m in json.load(resp)["data"]}:
                raise RuntimeError(f"Expected {cfg['model']} at {cfg['base_url']}")
        if scope == "full":
            from framework import verify_backend_budget
            receipt = verify_backend_budget(cfg)
            receipt["job_id"] = os.getenv("SLURM_JOB_ID")
            write_json(directory / ("backend_budget_" + (receipt["job_id"] or "local") + ".json"), receipt)
            print(f"{method}: vLLM effective sampling parameters {receipt['effective']}", flush=True)
        for qid, (task, question, preview) in data.items():
            outcome = execute_item(directory, cfg, qid, task, question, preview)
            if outcome["status"] in INFRA:
                raise RuntimeError(f"Infrastructure failure: {method}/{qid}. Restore the service and resume this run ID.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("smoke", "full"), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    run(args.method, args.scope, os.environ.get("AE4_RUN_ID", ""))
