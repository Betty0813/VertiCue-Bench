"""Score selected predictions and compute paired source-scene statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audits import group_of, make_datasets
from core import (Bootstrap, OUTROOT, REPO, canon_gt, holm, interval, jsonl, mcnemar,
                  normalize, scope_tasks, sha, unique, unit_score, wilson, write_csv, write_json)

SCORING='verticue-offline-v1'
L5_DIR=REPO/'scripts/l5_error_analysis'
sys.path.insert(0,str(L5_DIR))
from audit import parse as parse_l5  # Shared L5 answer parser
sys.path.remove(str(L5_DIR))


def source_files(path):
    if path.is_dir():
        return sorted(path.glob('L*-*/*.json'))
    return [path]


def fingerprint(path):
    files=source_files(path)
    if not files:
        raise ValueError(f'No prediction files in {path}')
    if path.is_file():
        return sha(path)
    h=hashlib.sha256()
    for f in files:
        h.update(f'{f.relative_to(path)}\0{sha(f)}\n'.encode())
    return h.hexdigest()


def predictions(path):
    def rows():
        for file in source_files(path):
            if file.suffix=='.jsonl':
                yield from ((str(file),i,r) for i,r in jsonl(file))
            else:
                yield str(file),None,json.loads(file.read_text(encoding="utf-8-sig"))
    return unique(rows(),lambda x:x[2]['question_id'])


def legacy_score(r):
    score=r.get('score') or {}
    return score.get('correct',r.get('correct')),score.get('method',r.get('eval_method')),r.get('judge',score.get('judge'))


def score(r,q):
    status,a,y=normalize(r,q)
    if r is not None and status in ('correct','wrong','invalid_answer') and q['task'].startswith('L5-'):
        a,reason,_=parse_l5(r.get('raw',r.get('prediction')),q['task'],set(q['answer_space']))
        y=int(a==q['gt'])
        status='correct' if y else ('wrong' if a is not None else 'invalid_answer')
        return status,a,y,reason
    return status,a,y,status



STEM_WORDING = {
    'L1-1': ('Based on the CHM, which bin best matches the height at point A?',
             'Which bin best matches the height at point A?'),
    'L1-3': ('Sort A, B, C, D in descending order of CHM height.',
             'Sort A, B, C, D in descending order of height.'),
}


def normalized_stem(text, task):
    text=' '.join(text.split())
    if task in STEM_WORDING:
        archived, original=STEM_WORDING[task]
        text=text.replace(archived,original)
    return text




def evaluate_runs(config, questions, boots):
    """Score the selected conditions against their released IDs and references."""
    datasets, manifest, results = {}, [], []
    for run in config["runs"]:
        model, condition = run["model"], run["condition"]
        if (model, condition) in datasets:
            raise ValueError(f"Duplicate run: {model}/{condition}")
        if condition == "Tool" and run.get("protocol") != "tool_once_task_geometry":
            raise ValueError("Declare the single-query Tool protocol for the selected results.")
        path = Path(run["path"])
        path = path if path.is_absolute() else REPO / path
        supplied = predictions(path)
        refs = questions[condition]
        exemptions = set(run.get("empty_as_wrong", []))
        if exemptions - supplied.keys():
            raise ValueError("An empty submission must have a prediction record.")
        extras = supplied.keys() - refs.keys()
        if extras or not supplied:
            raise ValueError(f"{path}: empty predictions or unexpected IDs {sorted(extras)[:5]}")
        group = group_of(condition)
        records = {}
        for qid, q in refs.items():
            file, line, pred = supplied.get(qid, (None, None, None))
            if pred is not None:
                if pred.get("task") != q["task"] or canon_gt(pred.get("gt")) != q["gt"]:
                    raise ValueError(f"Prediction task or reference mismatch: {model}/{condition}/{qid}")
                if group == "layout" and pred.get("question"):
                    if " ".join(pred["question"].split()) != " ".join(q["question"].split()):
                        raise ValueError(f"Wrong presentation question: {qid}")
            calls = (pred or {}).get("tool_calls")
            used = len(calls) if isinstance(calls, list) else None
            if condition == "Tool" and used is not None and used > 1:
                raise ValueError(f"More than one Tool call for {qid}")
            status, answer, correct, reason = score(pred, q)
            if qid in exemptions:
                if status != "empty_output":
                    raise ValueError(f"Expected an empty submission for {qid}")
                status, correct, reason = "no_final_answer", 0, "recorded_empty_submission"
            record = dict(model_id=model, condition=condition, run_id=run["run_id"],
                          experiment_version=run["version"], scoring_version=SCORING,
                          task=q["task"], question_id=qid, gt=q["gt"], chance=q["chance"],
                          scene_group=boots[group].groups[qid], output_status=status,
                          parsed_answer=answer, parse_reason=reason, unified_correct=correct,
                          archived_correct=legacy_score(pred)[0] if pred else None,
                          archived_tool_calls=used, prediction_path=file, prediction_line=line)
            records[qid] = record
            results.append(record)
        manifest.append(dict(model=model, condition=condition, run_id=run["run_id"],
                             version=run["version"], protocol=run.get("protocol", ""),
                             path=str(path), sha256=fingerprint(path), n_expected=len(refs),
                             n_received=len(supplied)))
        datasets[model, condition] = records
    return manifest, results, datasets


def combine(samples,counts,tasks,macro=False):
    ts=[t for t in tasks if counts[t]]
    if not ts:
        return np.empty((0,2))
    weights=np.array([1 if macro else counts[t] for t in ts])
    weights=weights/weights.sum()
    return np.einsum('i,ijk->jk',weights,np.stack([samples[t] for t in ts]))


def summary_metrics(data,boots,run_versions):
    leaf,agg=[],[]
    for (m,c),rows in data.items():
        group=group_of(c)
        source='descriptive' if group!='main' else 'scored_predictions'
        usable=[r for r in rows.values() if r['unified_correct'] is not None]
        bs=boots[group].samples((r['question_id'],r['task'],r['unified_correct'],r['chance']) for r in usable)
        cnt=Counter(r['task'] for r in usable)
        for scope,tasks in scope_tasks({r['task'] for r in rows.values()}):
            is_leaf=scope in tasks
            if not tasks:
                continue
            expect=[r for r in rows.values() if r['task'] in tasks]
            v=[r for r in usable if r['task'] in tasks]
            k=sum(r['unified_correct'] for r in v)
            by=defaultdict(list)
            for r in v:
                by[r['task']].append(r)
            for macro in ((False,) if is_leaf else (False,True)):
                def metric(value):
                    return (float(np.mean([np.mean([value(r) for r in a]) for a in by.values()])) if macro
                            else float(np.mean([value(r) for r in v]))) if v else None
                b=combine(bs,cnt,tasks,macro)
                low,high,reps=interval(b[:,0])
                with np.errstate(divide="ignore", invalid="ignore"):
                    if macro and by:
                        cb = np.stack([(bs[t][:,0]-bs[t][:,1])/(1-bs[t][:,1]) for t in by]).mean(axis=0)
                    else:
                        cb = (b[:,0]-b[:,1])/(1-b[:,1])
                nl,nh,nreps=interval(cb)
                def caa(rows):
                    correct = sum(r["unified_correct"] for r in rows)
                    chance = sum(r["chance"] for r in rows)
                    return (correct-chance)/(len(rows)-chance)
                normalized = (float(np.mean([caa(rows) for rows in by.values()])) if macro else caa(v)) if v else None
                wl,wh=wilson(k,len(v)) if is_leaf else (None,None)
                archived=sum(r['archived_correct'] is True for r in expect)
                row=dict(model=m,condition=c,version=run_versions[(m,c)],scope=scope,aggregation='task_macro' if macro else 'item_micro',
                         evidence=source,n_expected=len(expect),n=len(v),n_groups=len({r['scene_group'] for r in v}),n_correct=k,
                         archived_scored_n=sum(isinstance(r['archived_correct'],bool) for r in expect),archived_correct=archived,
                         accuracy=metric(lambda r:r['unified_correct']), chance=metric(lambda r:r['chance']),
                         normalized=normalized,
                         wilson_low=wl,wilson_high=wh,accuracy_cluster_low=low,accuracy_cluster_high=high,
                         normalized_cluster_low=nl,normalized_cluster_high=nh,boot_valid_accuracy=reps,boot_valid_normalized=nreps,
                         incorrect_or_missing_lower_bound=k/len(expect), invalid=sum(r['output_status']=='invalid_answer' for r in expect),
                         missing=sum(r['output_status']=='missing_record' for r in expect),n_excluded=len(expect)-len(v))
                (leaf if is_leaf else agg).append(row)
    return leaf,agg


def compatible(a,b,strict_gt=True):
    return a is not None and b is not None and a['task']==b['task'] and (
        not strict_gt or (a['gt']==b['gt'] and a['answer_space']==b['answer_space']))


def discordance(pairs):
    ab=Counter((a['unified_correct'],b['unified_correct']) for a,b in pairs)
    return [ab[1,1],ab[1,0],ab[0,1],ab[0,0]]



def paired_metrics(config,datasets,boots,q):
    results=[]
    for f in config['families']:
        a,b=f['a'],f['b']
        group=group_of(a)
        plan=a if a!='Tool' else 'Raw'
        task_set={r['task'] for r in q[plan].values()}
        scopes=list(scope_tasks(task_set))
        if group=='flip':
            scopes=[s for s in scopes if s[0] not in ('L1','L1-L4')]
        for m in f['models']:
            da,db=(datasets.get((m,c),{}) for c in (a,b))
            expected=set(q[a])&set(q[b])
            different_gt={k for k in expected if not compatible(q[a][k],q[b][k],group!='flip')}
            different_question={k for k in expected if q[a][k]['question']!=q[b][k]['question']} if group=='main' else set()
            different_meaning={k for k in different_question
                               if normalized_stem(q[a][k]['question'],q[a][k]['task'])!=normalized_stem(q[b][k]['question'],q[b][k]['task'])
                               or q[a][k].get('images')!=q[b][k].get('images')
                               or q[a][k]['source_scenes']!=q[b][k]['source_scenes']}
            admissible=expected-different_gt-different_meaning
            pairs={k:(da[k],db[k]) for k in admissible & da.keys() & db.keys()
                   if da[k]['unified_correct'] is not None and db[k]['unified_correct'] is not None}
            bs=boots[group].samples((k,x['task'],y['unified_correct']-x['unified_correct'],
                                      x['chance']) for k,(x,y) in sorted(pairs.items()))
            cnt=Counter(x['task'] for x,_ in pairs.values())
            for scope,tasks in scopes:
                subset={k for k in expected if q[a][k]['task'] in tasks}
                if not subset:
                    continue
                kind='leaf' if scope in tasks else 'main'
                if kind not in f['groups']:
                    continue
                v=[pairs[k] for k in sorted(subset & pairs.keys())]
                old_v=[(x['archived_correct'],y['archived_correct']) for x,y in v if isinstance(x['archived_correct'],bool) and isinstance(y['archived_correct'],bool)]
                n=len(v)
                n11,n10,n01,n00=discordance(v)
                assert n11+n10+n01+n00==n
                d=(n01-n10)/n if n else None
                aacc=(n11+n10)/n if n else None
                bacc=(n11+n01)/n if n else None
                assert not n or abs(d-(bacc-aacc))<1e-12
                samp=combine(bs,cnt,tasks)
                lo,hi,reps=interval(samp[:,0])
                chance=sum(x['chance'] for x,y in v)/n if n else None
                with np.errstate(divide='ignore', invalid='ignore'):
                    zlo,zhi,zreps=interval(samp[:,0]/(1-samp[:,1]))
                status='descriptive' if group!='main' or f.get('descriptive') else 'fixed_paired'
                method,pval=mcnemar(n10,n01) if n and status=='fixed_paired' else (None,None)
                results.append(dict(model=m,a=a,b=b,scope=scope,family=f["name"]+':'+kind,pair_status=status,
                                    n_expected_common=len(subset),n_a_expected=sum(k in q[a] for k in subset),n_b_expected=sum(k in q[b] for k in subset),
                                    n_a_usable=sum(k in da and da[k]['unified_correct'] is not None for k in subset),
                                    n_b_usable=sum(k in db and db[k]['unified_correct'] is not None for k in subset),
                                    n_gt_or_space_mismatch=len(subset&different_gt),n_stem_different=len(subset&different_question),
                                    n_unpaired=len(subset)-n,n_paired=n,
                                    n_scene_groups=len({x['scene_group'] for x,y in v}),accuracy_a=aacc,accuracy_b=bacc,
                                    shared_archived_scored_n=len(old_v),
                                    delta_archived_scoring=sum(int(y)-int(x) for x,y in old_v)/len(old_v) if old_v else None,
                                    delta=d,delta_low=lo,delta_high=hi,boot_valid=reps,
                                    chance_expected_correct=chance*n if n else None,
                                    caa_a=unit_score(aacc,chance) if n else None,
                                    caa_b=unit_score(bacc,chance) if n else None,
                                    caa_delta=d/(1-chance) if n else None,
                                    caa_delta_low=zlo,caa_delta_high=zhi,boot_valid_caa=zreps,
                                    n11=n11,n10=n10,n01=n01,n00=n00,
                                    method=method,p_raw=pval,p_adjusted=None,grouping='linked source CHM chips; fixed observed task weights',
                                    tested_metric='item correctness (independence assumption)' if method else None))
    all_families=defaultdict(list)
    for r in results:
        all_families[r['family']].append(r)
    for family,rs in all_families.items():
        present=[r for r in rs if r['p_raw'] is not None]
        status='final' if len(present)==len(rs) else ('partial' if present else 'no_formal_tests')
        for r in rs:
            r.update(family_planned=len(rs),family_tested=len(present),family_status=status)
        for r,p in zip(present,holm([r['p_raw'] for r in present])):
            r['p_adjusted']=p
    return results



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--version", required=True, help="New directory name under outputs/statistical_analysis")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not args.version or Path(args.version).name != args.version or args.version in (".", ".."):
        parser.error("Specify a single version name.")
    out = OUTROOT / args.version
    if out.exists():
        raise FileExistsError(out)
    if not cfg["runs"]:
        parser.error("Supply at least one run.")
    selected = {r["condition"] for r in cfg["runs"]}
    q = make_datasets(selected)
    draws, seed = cfg["bootstrap_draws"], cfg["seed"]
    if draws < 1:
        parser.error("bootstrap_draws must be positive.")
    boots = {}
    for i, (group, baseline) in enumerate((("main", "Raw"), ("layout", "Canonical"), ("flip", "Baseline"))):
        if any(group_of(c) == group for c in selected):
            boots[group] = Bootstrap(q[baseline], draws, seed + i)
    manifest, results, datasets = evaluate_runs(cfg, q, boots)
    versions = {(r["model"], r["condition"]): r["version"] for r in manifest}
    cfg.setdefault("families", [])
    if len({f["name"] for f in cfg["families"]}) != len(cfg["families"]):
        raise ValueError("Comparison family names must be unique.")
    for family in cfg["families"]:
        if not family["models"] or len(set(family["models"])) != len(family["models"]):
            raise ValueError("List each model once per comparison family.")
        a, b = family["a"], family["b"]
        if a == b or group_of(a) != group_of(b):
            raise ValueError(f"Invalid condition pair: {a}, {b}")
        for m in family["models"]:
            if (m, a) not in datasets or (m, b) not in datasets:
                raise ValueError(f"Missing run for {m} in comparison {a}, {b}")
    leaf, agg = summary_metrics(datasets, boots, versions)
    paired = paired_metrics(cfg, datasets, boots, q)
    out.mkdir(parents=True)
    write_json(out / "config_snapshot.json", cfg)
    write_json(out / "analysis_metadata.json", dict(seed=seed, bootstrap_draws=draws, scoring=SCORING,
               groups={k: len(v.ids) for k, v in boots.items()}, config_sha256=sha(args.config)))
    for name, data in (("run_manifest", manifest), ("per_question_results", results),
                       ("aggregate_metrics", agg), ("task_metrics", leaf), ("paired_comparisons", paired)):
        write_csv(out / (name + ".csv"), data)
    from report import report
    report(out)
    print(out)


if __name__ == "__main__":
    main()
