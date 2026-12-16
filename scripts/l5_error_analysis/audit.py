"""Analyze L5 outcomes against the released reference answers and reviewed candidates."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
TASKS = ("L5-1", "L5-2", "L5-3")
KINDS = ("Correct", "Semantic Only", "Geometry Only", "Neither", "Geometry Unverified")
SEM, GEO = KINDS[1:3]
TAG = re.compile(r"<\s*answer\s*>(.*?)</\s*answer\s*>",re.I|re.S)
OPEN_TAG = re.compile(r"<\s*answer\b",re.I)
ALIASES = {"L5-1": {"upper left":"A","top left":"A","upper right":"B","top right":"B",
                         "lower left":"C","bottom left":"C","lower right":"D","bottom right":"D",
                         "upper left":"A","upper right":"B","lower left":"C","lower right":"D"},
            "L5-2": {"up":"A","upper":"A","top":"A","above":"A","low":"B","lower":"B","bottom":"B","below":"B",
                         "Go! Go!":"A","Up":"A","Down":"B","Bottom":"B"}, "L5-3":{}}


def csv_write(path,data):
    columns = list(dict.fromkeys(k for row in data for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,columns)
        writer.writeheader()
        for row in data:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def alias(value,task,choices):
    s = value.strip().strip("*").strip(chr(96)).strip().rstrip(".。").strip()
    s = re.sub(r"^(?:(?:final\s+)?answer|\u7b54\u6848|\u9009\u9879)\s*[:：]\s*","",s,flags=re.I)
    labels = ALIASES[task]
    label = re.sub(r"[-_\s]+"," ",s.lower())
    if label in labels:
        return labels[label],"spatial_alias"
    m = re.fullmatch(r"(?:option |candidate |region |circle |\u9009\u9879\s*)?[\[(]?([A-D])[\])]?",s,re.I)
    if m:
        letter=m[1].upper()
        return (letter,"letter") if letter in choices else (None,"out_of_task")
    m = re.fullmatch(r"([A-D])\s*[.):：、]\s*(.+)",s,re.I)
    if m:
        key,desc=m[1].upper(),re.sub(r"[-_\s]+"," ",m[2].lower().strip("() "))
        if key in choices and labels.get(desc,desc.upper())==key:
            return key,"letter_and_same_alias"
    return None,"unrecognized_final"

def parse(raw,task,choices):
    if not isinstance(raw,str) or not raw.strip():
        return None,"empty_output",""
    tags = list(TAG.finditer(raw))
    if tags:
        final = tags[-1].group(1).strip()
        if OPEN_TAG.search(raw[tags[-1].end():]):
            return None,"unfinished_final",final
        if len({alias(t.group(1),task,choices)[0] for t in tags})>1:
            return None,"conflicting_final_tags",final
        choice,status = alias(final,task,choices)
        return choice,"tag:"+status,final
    if OPEN_TAG.search(raw):
        return None,"unfinished_final",raw[-200:]
    final = re.split(r"</\s*think\s*>",raw,flags=re.I)[-1].strip()
    choice,status = alias(final,task,choices)
    return choice,"text:"+status,final[-220:]

def ci(values,clusters):
    by_cluster=defaultdict(list)
    for qid,value in values:
        by_cluster[clusters[qid]].append(value)
    if len(by_cluster)<2:
        return None,None,len(by_cluster)
    d=np.array([(sum(v),len(v)) for v in by_cluster.values()])
    ix=np.random.default_rng(20261121).integers(len(d),size=(2500,len(d)))
    sample=d[ix].sum(axis=1)
    a,b=np.quantile(sample[:,0]/sample[:,1],[.025,.975])
    return float(a),float(b),len(d)

def selection_metrics(results,composition,clusters):
    n=len(results)
    observed=Counter(r["outcome"] for r in results)
    expected=Counter()
    adjusted,paired=[],[]
    for r in results:
        qid=r["question_id"]
        c=composition[qid]
        k=c["candidate_n"]
        expected.update({v:c[v]/k for v in KINDS})
        s,g=int(r["outcome"]==SEM),int(r["outcome"]==GEO)
        adjusted.append((qid,s-g-(c[SEM]-c[GEO])/k))
        if c[SEM] and c[GEO]:
            paired.append((qid,s/c[SEM],g/c[GEO]))
    w_s=sum(r[1] for r in paired)/len(paired) if paired else None
    w_g=sum(r[2] for r in paired)/len(paired) if paired else None
    a,b,c=ci(adjusted,clusters)
    pa,pb,pc=ci([(qid,s-g) for qid,s,g in paired],clusters)
    return {"parsed_n":n,"sem_observed":observed[SEM],"geo_observed":observed[GEO],
            "sem_expected":expected[SEM],"geo_expected":expected[GEO],
            "sem_choice_rate":observed[SEM]/n if n else None,"geo_choice_rate":observed[GEO]/n if n else None,
            "sem_expected_rate":expected[SEM]/n if n else None,"geo_expected_rate":expected[GEO]/n if n else None,
            "sem_O_over_E":observed[SEM]/expected[SEM] if expected[SEM] else None,
            "geo_O_over_E":observed[GEO]/expected[GEO] if expected[GEO] else None,
            "raw_gap":(observed[SEM]-observed[GEO])/n if n else None,
            "expected_gap":(expected[SEM]-expected[GEO])/n if n else None,
            "adjusted_gap":sum(v for _,v in adjusted)/n if n else None,"adjusted_ci_low":a,"adjusted_ci_high":b,"scene_clusters":c,
            "paired_n":len(paired),"W_sem":w_s,"W_geo":w_g,"paired_gap":w_s-w_g if paired else None,
            "paired_ci_low":pa,"paired_ci_high":pb,"paired_scene_clusters":pc,
            "observed_by_class":dict(observed),"expected_by_class":dict(expected)}

def run_reviewed(output, candidate_file, run_manifest):
    """Analyze new model responses against the finalized L5 candidate records."""
    with candidate_file.open(encoding="utf-8-sig", newline="") as stream:
        by_question = defaultdict(dict)
        for row in csv.DictReader(stream):
            by_question[row["question_id"]][row["candidate_id"]] = row
    descriptions = {qid: next(iter(options.values())) for qid, options in by_question.items()}
    if len(descriptions) != 271:
        raise ValueError("Expected the finalized 271-question L5 cohort.")
    with (REPO / "docs/metadata/main_question_groups.csv").open(encoding="utf-8-sig") as stream:
        source_groups = {r["question_id"]: r["source_scene_group"] for r in csv.DictReader(stream)}
    groups = {qid: source_groups[qid] for qid in by_question}
    composition = {}
    for qid, options in by_question.items():
        count = Counter(r["class_after"] for r in options.values())
        composition[qid] = {k: count[k] for k in KINDS} | {"candidate_n": len(options)}

    analyses, selections, deviations = [], [], []
    by_task = defaultdict(list)
    for qid, options in by_question.items():
        for label, row in options.items():
            if label == row["final_gt"]:
                continue
            if row["geometry_after"].strip().lower() in {"false", "0", "failed"} and row["deviation_after"]:
                by_task[row["task"]].append((qid, label, float(row["deviation_after"])))
    splits = {}
    for task, rows in by_task.items():
        middle = float(np.median([r[2] for r in rows]))
        splits[task] = {
            side: {(qid, label) for qid, label, value in rows if (value < middle) == lower}
            for side, lower in (("lower", True), ("higher", False))
        }

    for run in json.loads(run_manifest.read_text(encoding="utf-8"))["runs"]:
        run_start = len(deviations)
        folder = Path(run["path"])
        submitted = {}
        for task in TASKS:
            for path in sorted((folder / task).glob("*.json")):
                row = json.loads(path.read_text(encoding="utf-8"))
                qid = row["question_id"]
                if qid in by_question:
                    if qid in submitted:
                        raise ValueError(f"Duplicate prediction: {qid}")
                    submitted[qid] = row
        if not submitted:
            raise ValueError(f"No matching L5 predictions under {folder}")
        model = run["model"]
        condition = run.get("condition", "Raw")
        outcomes = []
        for qid, description in descriptions.items():
            row = submitted.get(qid, {})
            if row and row["gt"] != description["final_gt"]:
                raise ValueError(f"Reference mismatch for {qid}")
            chosen, reason, _ = parse(row.get("raw"), description["task"], by_question[qid])
            original = by_question[qid][chosen]["class_after"] if chosen else "Missing"
            outcome = {"Correct": "Both Correct", SEM: SEM, GEO: GEO}.get(original, "Both Wrong")
            outcomes.append(dict(model=model,condition=condition,question_id=qid,task=description["task"],
                                 candidate_id=chosen,outcome=outcome,answer_status=reason,geometry_unverified=original=="Geometry Unverified"))
        for scope in (*TASKS,"L5"):
            subset = [row for row in outcomes if scope=="L5" or row["task"]==scope]
            counts = Counter(r["outcome"] for r in subset)
            analyses.append(dict(model=model,condition=condition,task=scope,n=len(subset),geometry_unverified=sum(r["geometry_unverified"] for r in subset),
                **{label:counts[label] for label in ("Both Correct",SEM,GEO,"Both Wrong")}))
            parsed = [row for row in subset if row["candidate_id"]]
            if parsed:
                selections.append(dict(model=model,condition=condition,task=scope,
                    **selection_metrics(parsed,composition,groups)))
            if scope != "L5":
                selected = {(r["question_id"],r["candidate_id"]) for r in parsed}
                for side, candidates in splits.get(scope, {}).items():
                    expected = sum(1/composition[qid]["candidate_n"] for qid, label in candidates
                                   if any(r["question_id"]==qid for r in parsed))
                    observed=len(candidates & selected)
                    deviations.append(dict(model=model,condition=condition,task=scope,deviation=side,
                        analyzed_questions=len(parsed),observed=observed,expected=expected,
                        observed_over_expected=observed/expected if expected else None))

        # Average subtask O/E ratios using the number of parsed answers as weights.
        task_rows = deviations[run_start:]
        for side in ("lower", "higher"):
            rows = [r for r in task_rows
                    if r["deviation"] == side and r["analyzed_questions"] > 0]
            total = sum(r["analyzed_questions"] for r in rows)
            ratio = None
            if total and all(r["expected"] > 0 for r in rows):
                ratio = sum(
                    r["observed_over_expected"] * r["analyzed_questions"]
                    for r in rows
                ) / total
            deviations.append(dict(
                model=model, condition=condition, task="L5", deviation=side,
                analyzed_questions=total, observed=None, expected=None,
                observed_over_expected=ratio,
            ))

    output.mkdir(parents=True,exist_ok=False)
    csv_write(output/"outcome_counts.csv",analyses)
    csv_write(output/"candidate_opportunity.csv",selections)
    csv_write(output/"geometric_deviation.csv",deviations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-config", type=Path, required=True,
                        help="Manifest of the model result directories to analyze")
    parser.add_argument("--reviewed-candidates", type=Path,
                        default=REPO / "docs/metadata/reviewed_l5_candidates.csv")
    args = parser.parse_args()
    run_reviewed(args.output, args.reviewed_candidates, args.runs_config)
