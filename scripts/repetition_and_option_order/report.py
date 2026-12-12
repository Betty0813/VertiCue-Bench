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
    if not all(complete[r] for r in runs):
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
        status = json.loads(runsig.read_text()) if runsig.exists() else {}
        from_archive = run == "reference"
        if from_archive:
            assert historic.keys() == qa.keys()
        complete[run] = from_archive or bool(status.get("finished_pass") and status.get("expected")==len(qa)
                             and status.get("frozen_config_sha256")==sha(out/"frozen_config.json"))
        failures = {}
        log = working/"eval.log"
        if log.is_file():
            for line in log.open(errors="replace"):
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
    lines=[
        "# AE-3 Duplicate as usual and maintain a robust sequence of options", "",
        "Qwen3.5-9B In the past VertiCue-Bench It’s... Raw Runs on condition. The same settings use the subject and a original preview map。"
        "The base reference is the same as the original base file. Qwen3.5-9B Raw Answer. The number of the question. GT Checked on a subject-by-question basis, original request details not left on file。"
        "Two backsliding and two recalculating this freeze settings。", "",
        "Two times, they’re all back together. 1,534 Title、17 . Recalculate the pre-freezing loop shift, the image and the subject remain unchanged。"
        "282 Do-di choose one for the other.，188 One for the three. 884 One for the four, two different shifts.。"
        "HT and RHR Each 90 You can press the word. T/F Answer the full sequence. Do not participate in the reordering.。", "",
        "Use uniform local rules for rating. The option letter maps the answer first ID，More correctness and consistency.。"
        "The accuracy rate is fully consistent with the distribution number. Missing, failing or invalid answers are not counted as correct or consistent。"
        "The rate of change is shown in both the full denominator and the effective matching denominator. The standard deviation is the standard deviation of the sample and the unit of points is the percentage point.。", "",
        "| Run | Distribution of questions | Saved non-empty answer | Invalid answer | Missing or Failed | Batch Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for run,n in cfg["run_counts"].items():
        c=counts[run]
        saved=sum(r["has_response"] for r in scored[run].values())
        lines.append(f"| {run} | {n} | {saved} | {c.get('invalid_answer',0)} | "
                     f"{n-saved} | {'loaded in history Raw' if run=='reference' else 'This cycle has been evaluated' if complete[run] else 'To be completed'} |")
    lines.extend(["","## Outcome",""])
    if all(complete.values()):
        r=repeat[0]
        lines.append(
            f"The overall accuracy of the original three rounds was the same. {r['reference_accuracy_pct']:.2f}%、"
            f"{r['run_repeat_1_accuracy_pct']:.2f}% and {r['run_repeat_2_accuracy_pct']:.2f}%。"
            f"Mean {r['mean_accuracy_pct']:.2f}%，Sample standard deviation {r['sample_sd_pp']:.2f} Percentage，"
            f"Three rounds of answers are exactly the same. {r['agree_all_pct']:.2f}%。"
        )
        order_summaries={d["scope"]:d for d in shuffled}
        for key,label in (("N2_common","Two-way."),("N3_N4_common","One and four.")):
            s=order_summaries[key]
            lines.append(f"{label}Common Set of Topics {s['n']} question, average accuracy per table {s['mean_accuracy_pct']:.2f}%，"
                         f"Standard deviation {s['sample_sd_pp']:.2f} The answer is exactly the same. {s['agree_all_pct']:.2f}%。")
        top=sorted((d for d in shuffled if d["scope"] in tasks),key=lambda x:x["agree_all_pct"])
        lines.extend(["", f"Sort by content consistency rate，{top[0]['scope']} Minimum（{top[0]['agree_all_pct']:.2f}%），"
                      f"{top[-1]['scope']} Highest（{top[-1]['agree_all_pct']:.2f}%）。"
                      "Recalculates the result to include running fluctuations.。", "",
                      "## Reply Paragraph", "",
                      f"We repeated Qwen3.5-9B under the Raw condition on all 1,534 questions across all 17 subtasks. "
                      f"Across the archived Raw reference and two independent repeat runs, the overall accuracy was "
                      f"{r['mean_accuracy_pct']:.2f}% on average (sample SD {r['sample_sd_pp']:.2f} percentage points), "
                      f"and {r['agree_all_pct']:.2f}% of questions had identical answer content in all three runs. "
                      "We also evaluated prespecified cyclic option permutations on applicable single-choice questions. "
                      f"Answer-content agreement across permutations was {order_summaries['N2_common']['agree_all_pct']:.2f}% "
                      f"for binary choices and {order_summaries['N3_N4_common']['agree_all_pct']:.2f}% for three- and four-option choices. "
                      "We retained the original form of true/false judgments and full rankings in the repeat experiment. "
                      "These results apply to this representative model under the Raw condition and complement our paired uncertainty analysis.",
                      "", "Chinese Contrast", "",
                      f"We’re all here. 1,534 Title and conclusion 17 The mission has been resumed. Qwen3.5-9B It’s... Raw Condition。"
                      f"History Raw Average accuracy of reference and two independent returns {r['mean_accuracy_pct']:.2f}%，"
                      f"Sample standard deviation is {r['sample_sd_pp']:.2f} Percentage, three rounds of complete consistency of responses {r['agree_all_pct']:.2f}%。"
                      f"The two-option consistency rate after the pre-freezing option is rotated {order_summaries['N2_common']['agree_all_pct']:.2f}%，"
                      f"One to four. One to one. {order_summaries['N3_N4_common']['agree_all_pct']:.2f}%。"
                      "The question of judgement and sorting is kept as the original for the recovery. The results apply to the representative model. Raw Conditions and addition of existing matching uncertainty analysis。"])
    else:
        lines.append("The required operation is not yet ready. The statistical table retains one-wheel field, and the cross-operational statistics and the Chinese-English-language number responses will be generated after the respective output is ready。")
    lines.extend(["","## Documentation","",
                  "- [Freezing Settings](frozen_config.json)、[Reference to verification](historical_reference_audit.json)、[History Raw](reference_raw.jsonl)、[Title and list of pictures](input_manifest.jsonl)",
                  "- [Option Double Map](option_mapping.jsonl)、[Migration distribution statistics](shift_distribution.csv)、[Not applicable](excluded_from_shuffles.csv)",
                  "- [Duplicate](repeat_statistics.csv)、[Goodness of the option](shuffle_statistics.csv)、[Harmonization of problem-by-issue results](per_question_results.csv)、[Anomalous records](run_issues.csv)",
                  "- [Run Description](README.md)"])
    (out/"AE3_Rehearsal report on the same run and options.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("AE-3 report generated",complete,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=VERSION)
    report(p.parse_args().output.resolve())
