"""Score all outputs against frozen truth and report AE-3 repeat and shuffle results."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from statistics import mean, stdev
from pathlib import Path

from prepare import VERSION, RUNS, canon_gt, dataset, rows, write_csv, write_json, sha
from infer import load_score_inputs, score_result, verify_frozen


def percent(num, den):
    return round(100 * num / den, 4) if den else None


def summarize(group, qids, runs, scored, complete):
    a = {"scope": group, "n": len(qids), "arrangements": len(runs)}
    for run in runs:
        rows = [scored[run][q] for q in qids]
        a[f"{run}_saved"] = sum(r["has_response"] for r in rows)
        a[f"{run}_valid"] = sum(r["answer_content_id"] is not None for r in rows)
        a[f"{run}_accuracy_pct"] = percent(sum(r["correct"] for r in rows), len(qids)) if complete[run] else None
    if not qids or not all(complete[r] for r in runs):
        return a
    accuracies = [100*sum(scored[run][q]["correct"] for q in qids)/len(qids) for run in runs]
    a["mean_accuracy_pct"] = round(mean(accuracies), 4)
    a["sample_sd_pp"] = round(stdev(accuracies), 4)
    tuples = [[scored[r][q]["answer_content_id"] for r in runs] for q in qids]
    a["all_valid_n"] = sum(None not in t for t in tuples)
    a["agree_all_pct"] = percent(sum(None not in t and len(set(t)) == 1 for t in tuples), len(qids))
    for i,run in enumerate(runs[1:],1):
        valid = sum(t[0] is not None and t[i] is not None for t in tuples)
        changes = sum(t[0] is not None and t[i] is not None and t[0] != t[i] for t in tuples)
        a[f"{run}_paired_valid_n"] = valid
        a[f"{run}_changed_pct_all"] = percent(changes,len(qids))
        a[f"{run}_changed_pct_valid_pairs"] = percent(changes,valid)
    return a


def score_runs(out, cfg, meta, choices):
    scored, complete = {}, {}
    archive = out / cfg["reference"]["snapshot"]
    historic = {r["question_id"]: r for r in rows(archive)}
    assert len(historic) == cfg["reference"]["rows"], archive
    for run,group in RUNS.items():
        qa = dataset(out/"inputs"/group)
        results = out/"runs"/run/cfg["model"]
        working = out/"runs"/run
        runsig = working/"run_status.json"
        status = json.loads(runsig.read_text(encoding="utf-8")) if runsig.exists() else {}
        from_archive = run == "reference"
        if from_archive:
            assert historic.keys() == qa.keys()
        complete[run] = from_archive or bool(status.get("finished_pass") and status.get("expected")==len(qa)
                             and status.get("frozen_config_sha256")==sha(out/"frozen_config.json"))
        failures = {}
        log = working/"eval.log"
        if log.is_file():
            for line in log.open(encoding="utf-8", errors="replace"):
                match = re.search(r"\[FAIL\]\s+(\S+):\s*(.*)", line)
                if match:
                    failures[match[1]] = match[2][:350]
        scored[run] = {}
        for qid,q in qa.items():
            file = results/q["task"]/(qid+".json")
            record = None
            failure = failures.get(qid,"")
            if from_archive:
                archived = historic[qid]
                if archived["task"] != q["task"] or canon_gt(archived["gt"]) != canon_gt(q["gt"]):
                    raise ValueError(f"Historical reference GT/task mismatch: {qid}")
                record = {"raw": archived.get("prediction"), "gt": q["gt"],
                          "question_id": qid, "task": q["task"]}
            elif file.is_file():
                try:
                    record = json.loads(file.read_text(encoding="utf-8"))
                    if (record.get("gt"), record.get("question_id"), record.get("task")) != (q["gt"], qid, q["task"]):
                        raise ValueError("saved IDs or GT differ from frozen run")
                except (OSError,ValueError) as err:
                    record, failure = None, str(err)
            answer_status,label,selected,gt = score_result(record, q, meta[qid], choices.get(qid), group)
            if record is None and failure:
                answer_status = "run_failure"
            scored[run][qid] = dict(run_id=run, question_id=qid, task=q["task"], status=answer_status,
                                    has_response=bool(record and str(record.get("raw") or "").strip()),
                                    displayed_gt=q["gt"], displayed_answer=label, answer_content_id=selected,
                                    gt_content_id=gt, correct=answer_status=="correct",
                                    source=str(archive) if from_archive else str(file) if file.is_file() else "",
                                    failure=failure if record is None else "")
    return scored,complete


def report(out):
    cfg=verify_frozen(out)
    meta, choices = load_score_inputs(out)
    scored, complete = score_runs(out,cfg,meta,choices)
    qa=scored["reference"]
    tasks=sorted({v["task"] for v in qa.values()})
    rpt=["reference","run_repeat_1","run_repeat_2"]
    repeat=[summarize("overall",list(qa),rpt,scored,complete)]
    for level in ("L1","L2","L3","L4","L5"):
        repeat.append(summarize(level,[k for k,v in qa.items() if v["task"].startswith(level+"-")],
                                rpt,scored,complete))
    shuffled=[]
    for t in tasks:
        ids=[q for q,m in qa.items() if m["task"]==t]
        repeat.append(summarize(t,ids,rpt,scored,complete))
        chosen=[q for q in ids if q in choices]
        if chosen:
            runs=["reference","run_shuffle_1"] + (["run_shuffle_2"] if len(choices[chosen[0]]["options"])>2 else [])
            shuffled.append(summarize(t,chosen,runs,scored,complete))
    for title,sizes in (("N2_common",(2,)),("N3_common",(3,)),("N4_common",(4,)),("N3_N4_common",(3,4))):
        found=[q for q,m in choices.items() if len(m["options"]) in sizes]
        runs=["reference","run_shuffle_1"] + (["run_shuffle_2"] if 2 not in sizes else [])
        shuffled.append(summarize(title,found,runs,scored,complete))

    observations=[d for val in scored.values() for d in val.values()]
    write_csv(out/"per_question_results.csv",observations)
    write_csv(out/"repeat_statistics.csv",repeat)
    write_csv(out/"shuffle_statistics.csv",shuffled)
    write_csv(out/"run_issues.csv",[r for r in observations if r["status"] not in ("correct","wrong")])
    counts={r:dict(Counter(x["status"] for x in val.values())) for r,val in scored.items()}
    write_json(out/"run_completion.json",{"finished_pass":complete,"counts":counts})
    choice_counts = Counter(len(record["options"]) for record in choices.values())
    lines = [
        "# Repeated inference and option-order robustness", "",
        f"The Raw reference and two repeat runs for {cfg['model']} use the same "
        f"{len(qa):,} questions across {len(tasks)} subtasks.",
        f"The option-order experiment covers {len(choices):,} single-choice questions "
        f"({choice_counts[2]:,} with two options, {choice_counts[3]:,} with three, "
        f"and {choice_counts[4]:,} with four). Two-option questions have one alternative "
        "order. The other single-choice questions have two. True/false judgments and "
        "full rankings appear in the repeat experiment.", "",
        "Answers are matched by content after each permutation. Accuracy and agreement "
        "use the full number of questions in each group. The CSV reports include "
        "answer changes across all questions and across valid pairs. Standard deviations "
        "are sample standard deviations in percentage points.", "",
        "| Run | Questions | Saved non-empty answers | Invalid answers | Missing or failed | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for run, n in cfg["run_counts"].items():
        saved = sum(row["has_response"] for row in scored[run].values())
        status = "Reference" if run == "reference" else "Complete" if complete[run] else "Pending"
        lines.append(f"| {run} | {n} | {saved} | {counts[run].get('invalid_answer', 0)} | "
                     f"{n - saved} | {status} |")

    lines.extend(["", "## Results", ""])
    if all(complete[run] for run in rpt):
        summary = repeat[0]
        lines.append(
            f"Raw accuracy was {summary['reference_accuracy_pct']:.2f}%, "
            f"{summary['run_repeat_1_accuracy_pct']:.2f}%, and "
            f"{summary['run_repeat_2_accuracy_pct']:.2f}% across the three runs. "
            f"The mean was {summary['mean_accuracy_pct']:.2f}% with sample SD "
            f"{summary['sample_sd_pp']:.2f} percentage points. Answer content agreed "
            f"across all three runs for {summary['agree_all_pct']:.2f}% of questions."
        )
    else:
        lines.append("Repeat-run comparisons are pending.")

    order_groups = {row["scope"]: row for row in shuffled}
    for key, label in (("N2_common", "Two-option questions"),
                       ("N3_N4_common", "Three- and four-option questions")):
        summary = order_groups[key]
        if "agree_all_pct" in summary:
            lines.append(
                f"{label} covered {summary['n']:,} questions. Mean accuracy was "
                f"{summary['mean_accuracy_pct']:.2f}% with sample SD "
                f"{summary['sample_sd_pp']:.2f} percentage points. Answer content "
                f"agreed across all evaluated orders for {summary['agree_all_pct']:.2f}%."
            )
        elif summary["n"]:
            lines.append(f"{label} have pending comparisons.")

    lines.extend([
        "", "## Output files", "",
        "- [Repeat statistics](repeat_statistics.csv)",
        "- [Option-order statistics](shuffle_statistics.csv)",
        "- [Per-question results](per_question_results.csv)",
        "- [Incomplete or invalid responses](run_issues.csv)",
        "- [Frozen inputs and settings](frozen_config.json)",
        "- [Option mapping](option_mapping.jsonl)",
    ])
    (out/"AE3_Rehearsal report on the same run and options.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("AE-3 report generated",complete,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=VERSION)
    report(p.parse_args().output.resolve())
