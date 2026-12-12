"""Match the released benchmark questions to spatial GT and source pairs."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(p):
    with p.open(encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]

def source_stem(filename):
    return '_'.join(Path(filename).stem.split('_')[:4])

def refs(record,path=()):
    if isinstance(record,dict):
        for k,v in record.items():
            if isinstance(v,str) and Path(v).suffix.lower() in ('.tif','.tiff'):
                yield '.'.join((*path,k)),Path(v).name
            elif isinstance(v,(dict,list)):
                yield from refs(v,(*path,k))
    elif isinstance(record,list):
        for idx,obj in enumerate(record):
            yield from refs(obj,(*path,str(idx)))

def read_benchmark():
    qa={}
    gt={}
    refs_table=[]
    for p in sorted((ROOT/'eval/eval_data/VertiCueBench/raw').glob('QA_L*_*.jsonl')):
        level,leaf=p.stem.lower().split('_')[1:]
        task=f'{level.upper()}-{leaf}'
        gp=ROOT/f'data/VertiCueBench/gt_{level}/{task}/gt_{level}_{leaf}.jsonl'
        keyed={r['id']:r for r in read_jsonl(gp)}
        records=read_jsonl(p)
        assert set(keyed)=={r['question_id'] for r in records}
        for j,r in enumerate(records,1):
            qid=r['question_id']
            assert r['task']==task and qid not in qa
            original=keyed[qid]
            assert {'Yes':'T','No':'F'}.get(original['gt'],original['gt'])==r['gt']
            qa[qid]=r
            gt[qid]=original
            for role,filename in refs(original):
                refs_table.append(dict(question_id=qid,task=task,role=role,filename=filename,source_id=source_stem(filename),
                                       qa_path=str(p),qa_line=j,gt_path=str(gp)))
    return qa,gt,refs_table


def check_qa(directory, reference_path):
    references = read_jsonl(reference_path)
    refs_by_id = {row["id"]: row["gt"] for row in references}
    if len(refs_by_id) != len(references):
        raise ValueError(f"Duplicate spatial reference: {reference_path}")
    observed = {}
    for path in sorted(directory.glob("QA_*.jsonl")):
        for row in read_jsonl(path):
            key = row["question_id"]
            if key in observed:
                raise ValueError(f"Duplicate question: {key}")
            observed[key] = row["gt"]
    canonical = {key: {"Yes": "T", "No": "F"}.get(gt, gt) for key, gt in refs_by_id.items()}
    if observed != canonical:
        raise ValueError(f"QA and reference answers differ: {directory}")
    return len(observed)


def check_release():
    qa, _, references = read_benchmark()
    qa_root = ROOT / "eval/eval_data"
    assets = ROOT / "data"
    external = assets / "external/tool_assets/gt_index.jsonl"
    counts = {
        "main_qa": len(qa),
        "main_source_pairs": len({row["source_id"] for row in references}),
        "independent_qa": check_qa(qa_root / "external/qa", external),
        "independent_oracle_qa": check_qa(qa_root / "external/oracle", external),
    }
    for level in ("L1", "L5"):
        for variant in ("baseline", "flip", "placebo"):
            subset = Path(level) / variant
            gt = assets / "counterfactual/tool_assets" / subset / "gt_index.jsonl"
            counts[f"{subset}/raw"] = check_qa(qa_root / "counterfactual" / subset, gt)
            counts[f"{subset}/oracle"] = check_qa(qa_root / "counterfactual/oracle" / subset, gt)
    return counts


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(check_release(), indent=2))
