"""Summarize predictions against the released benchmark QA."""

import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/experiment_scoring/offline_scoring"
EVAL = ROOT / "eval"
QA = EVAL / "eval_data"
EXTERNAL = QA / "external"
CF = QA / "counterfactual"
ORACLE = CF / "oracle"


sys.path.insert(0,str(ROOT / "scripts/statistical_analysis"))
from core import canon_gt, mapping
from run import score


CHOICE = re.compile(r"(?<!\S)([A-D])\.\s+")
FINAL = re.compile(r"^(?:\s*\*{0,2})(?:final\s+answer|answer|\u7b54\u6848)(?:\*{0,2})\s*[:：]\s*(.*?)\s*$",re.M|re.I)
PARTIAL_TAG = re.compile(r"\s*(?:<answer>\s*([A-DTF]\.?)|([A-DTF]\.?)\s*</answer>)\s*",re.I)
VARIANTS = ("baseline","flip","placebo")


def read_jsonl(path):
    records = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip() and set(line.strip())=={"="} and path.name.endswith("ALL.jsonl"):
                break
            if line.strip():
                records.append(json.loads(line))
    return records


def questions(directory):
    result = {}
    for file in sorted(directory.glob("QA_*.jsonl")):
        for q in read_jsonl(file):
            task,gt,qid = q["task"],canon_gt(q["gt"]),q["question_id"]
            text = q["question"]
            markers = list(CHOICE.finditer(text))
            start = next((i for i,m in enumerate(markers)
                          if m[1]=="A" and "".join(x[1] for x in markers[i:]) in ("AB","ABC","ABCD")),len(markers))
            options = markers[start:]
            contents = {m[1]:text[m.end():options[i+1].start() if i+1<len(options) else len(text)].strip()
                        for i,m in enumerate(options)}
            if task=="L1-2":
                space,kind = ["T","F"],"binary_judgment"
            elif task=="L1-3":
                space,kind = ["A","B","C","D"],"exact_permutation"
            else:
                space,kind = list(contents),"unique_multiple_choice"
                assert len(space)==len(options) and "".join(space) in ("AB","ABC","ABCD") and gt in space,(qid,text)
            assert qid not in result,qid
            result[qid] = dict(q,gt=gt,answer_space=space,question_type=kind,contents=contents)
    assert result,directory
    return result


def clean(text):
    return re.sub(r"\s+"," ",str(text).strip(" .。\t\n*`")).casefold()


def assess(row, q):
    status,a,y,reason = score(row,q)
    if status!="invalid_answer":
        return status,a,y,reason
    body = row.get("raw",row.get("prediction","")).split("</think>")[-1].strip()
    partial = PARTIAL_TAG.fullmatch(body)
    if partial:
        a = mapping(partial[1] or partial[2],q)
        if a is not None:
            y = int(a==q["gt"])
            return "correct" if y else "wrong",a,y,"unambiguous_answer_with_partial_tag"
    if re.search(r"<\s*/?\s*answer\b",body,re.I):
        return status,a,y,reason
    marked = FINAL.findall(body)
    if not marked:
        marked = [body] if "\n" not in body else []
    answers = []
    for final in marked:
        direct = mapping(final,q)
        equal = [letter for letter,label in q["contents"].items() if clean(label)==clean(final)]
        answers.append(direct or (equal[0] if len(equal)==1 else None))
    if answers and len(set(answers))==1 and answers[0] is not None:
        a = answers[0]
        y = int(a==q["gt"])
        return "correct" if y else "wrong",a,y,"explicit_final_or_exact_option_text"
    return status,a,y,reason


def qa_directory(dataset, condition, level="", variant=""):
    if dataset == "external":
        if condition == "oracle":
            return EXTERNAL / "oracle"
        if condition == "rgb_only":
            return EXTERNAL / "conditions/RGB-only"
        if condition.startswith("variants/"):
            name = condition.split("/", 1)[1]
            if Path(name).name != name:
                raise ValueError(name)
            return EXTERNAL / "conditions" / name
        if condition in {"raw", "tool", "tool_once"}:
            return EXTERNAL / "qa"
    elif dataset == "counterfactual" and level in {"L1", "L5"} and variant in VARIANTS:
        if condition in {"raw", "oracle"}:
            root = ORACLE if condition == "oracle" else CF
            return root / level / variant
    elif dataset == "weak":
        return QA / "VertiCueBench/raw"
    raise ValueError(f"Unknown evaluation input for {dataset}/{condition}/{level}/{variant}")


def configured_runs(path):
    for entry in json.loads(path.read_text(encoding="utf-8"))["runs"]:
        dataset, model, condition = (entry[key] for key in ("dataset", "model", "condition"))
        level, variant = entry.get("level", ""), entry.get("variant", "")
        qa = qa_directory(dataset, condition, level, variant)
        inputs = tuple(ROOT / name for name in entry["predictions"])
        if not inputs:
            raise ValueError(f"No prediction files provided for {model}/{condition}")
        yield dataset, model, condition, level, variant, qa, inputs


def grade(run):
    dataset, model, condition, scope, variant, qa, inputs = run
    qs = questions(qa)
    paths = (inputs,) if isinstance(inputs, Path) else inputs
    records = {}
    for path in paths:
        for row in read_jsonl(path):
            qid = row["question_id"]
            if qid not in qs or qid in records:
                raise ValueError(f"Unexpected or repeated prediction ID {qid} in {path}")
            records[qid] = row
    sources = "; ".join(str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in paths)
    result = []
    for qid,q in qs.items():
        row = records.get(qid)
        if row:
            assert (row["task"],canon_gt(row["gt"]))==(q["task"],q["gt"]),(file,qid)
        status,answer,correct,reason = assess(row,q)
        result.append(dict(dataset=dataset,model=model,condition=condition,scope=scope,variant=variant,
                           task=q["task"],question_id=qid,gt=q["gt"],answer=answer,correct=int(correct==1),
                           status=status,reason=reason,source=sources))
    return result


def dump_csv(path, rows):
    if not rows:
        return
    work = path.with_suffix(".tmp")
    with work.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    work.replace(path)


def summarize(group):
    statuses = Counter(r["status"] for r in group)
    n,k = len(group),sum(r["correct"] for r in group)
    return dict(n=n,correct=k,accuracy=k/n,
        invalid=statuses["invalid_answer"],missing_or_failed=sum(statuses[k] for k in
                ("missing_record","run_failure","empty_output")))


def transitions(rows):
    indexed = defaultdict(dict)
    for r in rows:
        if r["dataset"]!="counterfactual":
            continue
        key = r["question_id"].removesuffix("_"+r["variant"])
        group = indexed[r["model"],r["condition"],r["scope"],r["task"],key]
        assert r["variant"] not in group,(r,key)
        group[r["variant"]]=r
    bins = defaultdict(Counter)
    for (model,condition,scope,task,_),group in indexed.items():
        if set(group)!=set(VARIANTS):
            continue
        b,f,p = (group[v] for v in VARIANTS)
        assert b["gt"]!=f["gt"] and b["gt"]==p["gt"],(b["question_id"],f["question_id"],p["question_id"])
        count = bins[model,condition,scope,task]
        count["triplets"]+=1
        count["baseline_correct"]+=b["correct"]
        count["flip_correct"]+=f["correct"]
        count["placebo_correct"]+=p["correct"]
        count["placebo_retained"]+=bool(b["answer"]) and b["answer"]==p["answer"]
        if b["correct"]:
            category = ("flip_new_correct" if f["correct"] else "flip_retained_old" if f["answer"]==b["answer"]
                        else "flip_other_wrong" if f["answer"] else "flip_invalid")
            count[category]+=1
        else:
            count["wrong_baseline_fixed"]+=f["correct"]
            if b["answer"]:
                count["baseline_wrong_valid"]+=1
                count["wrong_valid_to_correct"]+=f["correct"]
            elif b["status"]=="invalid_answer":
                count["baseline_invalid"]+=1
                count["invalid_to_correct"]+=f["correct"]
            else:
                count["baseline_unavailable"]+=1
                count["unavailable_to_correct"]+=f["correct"]
            category = ("wrong_baseline_invalid" if not f["answer"] else "wrong_baseline_retained"
                        if f["answer"]==b["answer"] else "wrong_baseline_changed_wrong")
            if not f["correct"]:
                count[category]+=1
    fields = ("triplets","baseline_correct","flip_correct","placebo_correct","placebo_retained",
              "flip_new_correct","flip_retained_old","flip_other_wrong","flip_invalid","wrong_baseline_fixed",
              "wrong_baseline_retained","wrong_baseline_changed_wrong","wrong_baseline_invalid",
              "baseline_wrong_valid","baseline_invalid","baseline_unavailable","wrong_valid_to_correct",
              "invalid_to_correct","unavailable_to_correct")
    return [dict(model=k[0],condition=k[1],scope=k[2],task=k[3],**{f:v[f] for f in fields})
            for k,v in sorted(bins.items())]


def external_results_report(rows, batches):
    labels = {"rgb_only":"RGB-only","raw":"Raw","tool_once":"Tool","oracle":"Oracle"}
    open_names = {"qwen35_9b":"Qwen3.5-9B","qwen35_27b":"Qwen3.5-27B",
                  "internvl35_8b":"InternVL3.5-8B","internvl35_14b":"InternVL3.5-14B",
                  "mistral_small_24b":"Mistral Small 24B","gemma3_12b":"Gemma 3 12B",
                  "remotereasoner":"RemoteReasoner","rsthinker":"RSThinker"}
    names = {"gemini-3-flash-preview":"Gemini-3-Flash","gpt-5-mini":"GPT-5-mini",
             **open_names}
    counts = {(r["model"],r["condition"]):r for r in batches}
    indexed = defaultdict(dict)
    for row in rows:
        indexed[row["model"],row["condition"]][row["question_id"]] = row

    pairs = []
    for (model,condition), current in indexed.items():
        if not condition.startswith("variants/") or (model,"raw") not in indexed:
            continue
        raw = indexed[model,"raw"]
        assert current.keys()==raw.keys()
        same = sum(bool(r["answer"]) and r["answer"]==raw[q]["answer"] for q,r in current.items())
        pairs.append(dict(model=model,variant=condition.split("/",1)[1],n=len(current),
                          same_as_raw=same,answer_agreement=same/len(current),
                          correct=sum(r["correct"] for r in current.values())))
    dump_csv(OUT/"external_variant_pairs.csv",pairs)

    score_rows = [f"| {names.get(r['model'],r['model'])} | {labels.get(r['condition'],r['condition'])} | "
                  f"{r['correct']}/{r['n']} | {r['accuracy']:.1%} | {r['missing_or_failed']} |" for r in batches]
    conclusions = []
    open_pairs = [(counts[m,"raw"]["accuracy"],counts[m,"oracle"]["accuracy"])
                  for m in open_names if (m,"raw") in counts and (m,"oracle") in counts]
    if open_pairs:
        n = len(open_pairs)
        gains = [oracle-raw for raw,oracle in open_pairs]
        conclusions.append(f"New perimeter measurements are in progress.，{sum(gain>0 for gain in gains)}/{n} It’s an open source model. Oracle above Raw，"
                           f"margin range is {100*min(gains):+.1f} to {100*max(gains):+.1f} Percentage。")
    tool_pairs = [(counts[m,"raw"]["accuracy"],counts[m,"tool_once"]["accuracy"],counts[m,"oracle"]["accuracy"])
                  for m in open_names if all((m,mode) in counts for mode in ("raw","tool_once","oracle"))]
    if tool_pairs:
        n = len(tool_pairs)
        conclusions.append(f"{n} Yes. Tool The result is in the open source model，{sum(tool>raw for raw,tool,_ in tool_pairs)}/{n} One. Tool above Raw，"
                           f"{sum(oracle>tool for _,tool,oracle in tool_pairs)}/{n} One. Oracle above Tool。")
    for model in ("gemini-3-flash-preview","gpt-5-mini"):
        if all((model,mode) in counts for mode in ("raw","tool_once","oracle")):
            raw,tool,oracle = (counts[model,mode]["accuracy"] for mode in ("raw","tool_once","oracle"))
            conclusions.append(f"{names[model]} In the new zone. Raw、Tool、Oracle The accuracy rate is the same. "
                               f"{raw:.1%}、{tool:.1%} and {oracle:.1%}。Oracle Better than Raw "
                               f"{'High' if oracle>=raw else 'Low'} {100*abs(oracle-raw):.1f} Percentage。")
    model = "gemini-3-flash-preview"
    rgb,raw = indexed.get((model,"rgb_only"),{}),indexed.get((model,"raw"),{})
    matched_rgb = None
    if rgb and raw and rgb.keys()==raw.keys():
        applicable = [q for q in rgb if not rgb[q]["task"].startswith("L4-")]
        matched_rgb = dict(n=len(applicable),rgb_correct=sum(rgb[q]["correct"] for q in applicable),
                           raw_correct=sum(raw[q]["correct"] for q in applicable))
        n,b,c = (matched_rgb[k] for k in ("n","rgb_correct","raw_correct"))
        conclusions.append(f"Gemini It’s... RGB-only Record as in actual operation 126 Question. Exclude need L4 After the topping，"
                           f"Same {n} On the subject.，RGB-only and Raw You’re right. {b} and {c} Title。")
    v = [p for p in pairs if p["model"]==model]
    if v:
        low,high = min(p["correct"]/p["n"] for p in v),max(p["correct"]/p["n"] for p in v)
        agree_lo,agree_hi = min(p["answer_agreement"] for p in v),max(p["answer_agreement"] for p in v)
        conclusions.append(f"Gemini It’s... {len(v)} Accuracy of the representational variant {low:.1%}–{high:.1%}，"
                           f"And Hara Raw Select the ratio of the same question to the same answer {agree_lo:.1%}–{agree_hi:.1%}。")
    variant_rows = [f"| {names.get(p['model'],p['model'])} | {p['variant']} | {p['same_as_raw']}/{p['n']} | "
                    f"{p['answer_agreement']:.1%} |" for p in pairs]
    (OUT/"Independent exterior_Phased results.md").write_text("\n".join([
        "# R1-6 Independent external observations", "",
        "Here are eight open source models and Gemini-3-Flash、GPT-5-mini Record of archiving arrangements made, use of freeze GT Offline Re-scoring。"
        "Distribution of operational conditions 126 Statistics。"
        "Gemma 3 12B、RemoteReasoner and RSThinker None Tool Achievements。", "",
        "## Possible conclusions", "", *["- "+c for c in conclusions],
        "", "## Accuracy by model and condition", "",
        "| model | Condition | Correct.／Allocation | Accuracy | Missing or Failed |", "|---|---|---:|---:|---:|", *score_rows,
        "", "## Show Variations with Raw The rate of consistency of answer to questions", "",
        "| model | Variable | Same answer.／Allocation | Consistency rate |", "|---|---|---:|---:|", *variant_rows,
        "", "Unable to pars or missing answers are kept in the total denominator and counted as unresponsive or unconsensual。", "",
        "[Batch accomplishments](batch_scores.csv) · [Achievements by mission](task_scores.csv) · [A comparison of variants by subject](external_variant_pairs.csv)", "",
    ]),encoding="utf-8")
    return dict(conclusions=conclusions,variant_pairs=pairs,matched_rgb=matched_rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-config", type=Path, required=True, help="JSON list of model conditions and prediction files")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows, batches, tasks = [], [], []
    runs = list(configured_runs(args.runs_config))
    if not runs:
        parser.error("The run manifest must supply at least one prediction file.")
    for run in runs:
        scored = grade(run)
        fields = {k:scored[0][k] for k in ("dataset","model","condition","scope","variant","source")}
        batches.append(dict(fields,**summarize(scored)))
        by_task = defaultdict(list)
        for row in scored:
            by_task[row["task"]].append(row)
        tasks.extend(dict(fields,task=task,**summarize(group)) for task,group in sorted(by_task.items()))
        rows.extend(scored)
    assert batches
    paired = transitions(rows)
    dump_csv(OUT/"per_question_scores.csv",rows)
    dump_csv(OUT/"batch_scores.csv",batches)
    dump_csv(OUT/"task_scores.csv",tasks)
    dump_csv(OUT/"counterfactual_transitions.csv",paired)
    ext_batches = [r for r in batches if r["dataset"]=="external"]
    ext_report = external_results_report([r for r in rows if r["dataset"]=="external"],ext_batches) if ext_batches else {}
    summary = dict(scoring="Explicit final-answer and choice-text matching against the released QA",
                   total=len(rows),batches=len(batches),invalid=sum(r["invalid"] for r in batches),
                   missing_or_failed=sum(r["missing_or_failed"] for r in batches),
                   external=ext_batches,external_report=ext_report,
                   counterfactual=[r for r in batches if r["dataset"]=="counterfactual"],
                   weak=[r for r in batches if r["dataset"]=="weak"],transitions=paired)
    tmp = OUT / "summary.tmp"
    tmp.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(OUT / "summary.json")
    (OUT / "Evaluation summary.md").write_text(f"""# Evaluation summary

The analysis covers {summary['total']:,} scored records across
{summary['batches']} model-condition runs. The scores use the released
question IDs, choices, and reference answers.

- [Condition accuracy](batch_scores.csv)
- [Accuracy by task](task_scores.csv)
- [Per-question scores](per_question_scores.csv)
- [Counterfactual transitions](counterfactual_transitions.csv)
""", encoding="utf-8")
    print({k:v for k,v in summary.items() if k not in ("external","external_report","counterfactual","weak","transitions")})


if __name__=="__main__":
    main()
