"""Offline answer verification and paired benchmark statistics."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2

REPO = Path(__file__).resolve().parents[2]
OUTROOT = REPO / "outputs/statistical_analysis"
TAG = re.compile(r"<\s*answer\s*>(.*?)</\s*answer\s*>", re.I | re.S)
FAIL = {"api_error", "run_error", "inference_error", "exception", "timeout"}
KNOWN_CONFIG = {"Raw", "Oracle", "RGB-only", "Canonical", "Separate", "Baseline", "Flip", "Placebo", "Tool", "LegacyTool"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (tuple, list, dict)) else v
                             for k, v in row.items()})


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if line.lstrip().startswith("{"):
                yield i, json.loads(line)


def unique(records, key):
    data = {}
    for row in records:
        name = key(row)
        if not name or name in data:
            raise ValueError(f"Missing or duplicate identifier {name}")
        data[name] = row
    return data


def canon_gt(text):
    return {"Yes":"T", "No":"F", "yes":"T", "true":"T", "no":"F", "false":"F"}.get(str(text).lower(), str(text))


def scenes(record):
    """Return source chip identifiers, never the generated question ID."""
    result = set()
    def visit(obj):
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in ("chm_path", "naip_path", "real_chm_path", "swapped_chm_path"):
                    candidates = val.values() if isinstance(val, dict) else [val]
                    for p in candidates:
                        if isinstance(p, str):
                            result.add(Path(p).stem)
                else:
                    visit(val)
        elif isinstance(obj, list):
            for val in obj:
                visit(val)
    visit(record)
    chm = set()
    def only_chm(obj):
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key.endswith("chm_path"):
                    for p in val.values() if isinstance(val, dict) else [val]:
                        if isinstance(p, str):
                            chm.add(Path(p).stem)
                else:
                    only_chm(val)
    only_chm(record)
    return sorted(chm or result)


def question(row, gt):
    task, qid = row["task"], row["question_id"]
    a,b = canon_gt(row["gt"]),canon_gt(gt["gt"])
    if a!=b:
        raise ValueError(f"QA/GT mismatch: {qid}, {a}, {b}")
    if task=="L1-3":
        valid = sorted(a.split(","))
        assert len(valid)==len(set(valid)) and set(valid)==set(gt["roi"])
        kind, size = "exact_permutation", math.factorial(len(valid))
    elif task=="L1-2":
        valid, kind, size = ["T","F"],"binary_judgment",2
        assert a in valid
    else:
        valid = [o["key"] for o in gt["options"]]
        assert a in valid and len(set(valid))==len(valid)
        kind,size="unique_multiple_choice",len(valid)
    return {**row,"gt":a,"answer_space":valid,"answer_space_size":size,
            "question_type":kind,"chance":1/size,"source_scenes":scenes(gt)}


def groups(questions):
    """Keep transitive sharing of candidate CHMs across tasks in one cluster."""
    parent={k:k for k in questions}
    known={}
    def find(k):
        while k!=parent[k]:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    for qid,q in questions.items():
        for scene in q["source_scenes"]:
            if scene in known:
                parent[find(qid)]=find(known[scene])
            else:
                known[scene]=qid
    return {qid:find(qid) for qid in questions}


ALIASES={
    "L2-3":{"upper left":"A","top left":"A","upper right":"B","top right":"B",
            "lower left":"C","bottom left":"C","lower right":"D","bottom right":"D"},
    "L3-2":{"rising":"A","increasing":"A","declining":"B","decreasing":"B","no clear change":"C","no clear trend":"C"},
    "L4-3":{"left":"A","right":"B","left chm":"A","right chm":"B"},
    "L5-2":{"up":"A","upper":"A","top":"A","above":"A","low":"B","lower":"B","bottom":"B","below":"B",
            "Go! Go!":"A","Up":"A","Down":"B","Bottom":"B"},
}
for kind in ("L3-1","L3-3","L5-1"):
    ALIASES[kind]=ALIASES["L2-3"]


def mapping(text,q):
    s = str(text or "").strip().strip("*").strip(chr(96)).strip().rstrip(".。").strip()
    s = re.sub(r"^(?:final answer|answer|\u7b54\u6848)\s*[:：]\s*","",s,flags=re.I)
    valid,kind=q["answer_space"],q["question_type"]
    if kind=="binary_judgment":
        a=canon_gt(s)
        return a.upper() if a.upper() in valid else None
    if kind=="exact_permutation":
        s=s.strip("[]()").upper()
        if not re.fullmatch(r"[A-D](?:\s*(?:>|→|,|，|;|\s)\s*[A-D]){3}",s):
            return None
        letters=re.findall("[A-D]",s)
        return ",".join(letters) if sorted(letters)==sorted(valid) else None
    label=re.sub(r"[-_\s]+"," ",s.lower())
    aliases=ALIASES.get(q["task"],{})
    if label in aliases:
        return aliases[label]
    direct=re.fullmatch(r"(?:(?:option|candidate|region|circle|roi)[ -]?)?[\[(]?([A-D])[\])]?",s,re.I)
    if direct:
        a=direct[1].upper()
        return a if a in valid else None
    description=re.fullmatch(r"([A-D])\s*[.):：、]\s*(.+)",s,re.I)
    if description:
        a=description[1].upper()
        tail=description[2].strip("(). ").lower()
        label=re.sub(r"[-_\s]+"," ",tail)
        if a in valid and (aliases.get(label)==a or tail==a.lower()):
            return a
        # A numeric interval or exact text of the displayed option is unambiguous.
        shown=re.search(r"\b"+a+r"\s*[.)]\s*(.*?)(?=\s+[A-D]\s*[.)]\s+|$)",q["question"],re.I)
        norm=lambda x: re.sub(r"\s+","",x.lower().rstrip(".。")).replace("–","-").replace("—","-")
        if a in valid and shown and norm(shown[1])==norm(tail):
            return a
    return None


def normalize(record,q):
    if record is None:
        return "missing_record",None,None
    score = record.get("score") or {}
    method = str(score.get("method") or record.get("eval_method") or "")
    body = record.get("raw",record.get("prediction"))
    if method in FAIL or bool(record.get("error")) or not isinstance(body,str) or not body.strip():
        return "run_failure" if method in FAIL or record.get("error") else "empty_output",None,None
    tags=list(TAG.finditer(body))
    if tags:
        opts=[mapping(m[1],q) for m in tags]
        incomplete=re.search(r"<\s*answer\b",body[tags[-1].end():],re.I)
        ans=opts[-1] if len(set(opts))==1 and not incomplete else None
    elif re.search(r"<\s*answer\b",body,re.I):
        ans=None
    else:
        ans=mapping(re.split(r"</\s*think\s*>",body,flags=re.I)[-1],q)
    if ans is not None:
        return "correct" if ans==q["gt"] else "wrong",ans,int(ans==q["gt"])
    return "invalid_answer",None,0


def unit_score(y,c):
    return (y-c)/(1-c)


def wilson(k,n):
    if not n:
        return None,None
    z=1.959963984540054
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    width=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,center-width),min(1.,center+width)


def mcnemar(n10,n01):
    n=n10+n01
    if n==0:
        return "no_discordant_pairs",1.
    if n<25:
        return "exact_two_sided",float(binomtest(n01,n,.5).pvalue)
    return "continuity_corrected",float(chi2.sf((abs(n10-n01)-1)**2/n,1))


def holm(values):
    out=[0.]*len(values)
    previous=0.
    for rank,i in enumerate(sorted(range(len(values)),key=values.__getitem__)):
        previous=max(previous,min(1.,values[i]*(len(values)-rank)))
        out[i]=previous
    return out


class Bootstrap:
    """Resample scene clusters jointly, then apply fixed task weights."""
    def __init__(self,questions,draws,seed):
        self.groups=groups(questions)
        self.ids={key:i for i,key in enumerate(sorted(set(self.groups.values())))}
        n=len(self.ids)
        self.draws=draws
        self.weights=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=draws).astype(np.float32)

    def samples(self,data):
        sums=defaultdict(lambda:defaultdict(lambda: [0.,0.,0.]))
        for qid,task,accuracy,normalized in data:
            v=sums[task][self.ids[self.groups[qid]]]
            v[0]+=accuracy
            v[1]+=normalized
            v[2]+=1
        result={}
        for task,by_group in sorted(sums.items()):
            cols=sorted(by_group)
            b=self.weights[:,cols]@np.array([by_group[k] for k in cols],dtype=np.float32)
            with np.errstate(divide="ignore",invalid="ignore"):
                result[task]=b[:,:2]/b[:,2:]
        return result


def interval(b):
    y=b[np.isfinite(b)]
    if not len(y):
        return None,None,0
    return (*map(float,np.quantile(y,[.025,.975])),len(y))


def scope_tasks(tasks):
    for task in sorted(tasks):
        yield task,[task]
    for level in sorted({t.split("-")[0] for t in tasks}):
        yield level,sorted(t for t in tasks if t.startswith(level+"-"))
    yield "L1-L4",sorted(t for t in tasks if not t.startswith("L5-"))
    yield "Overall",sorted(tasks)
