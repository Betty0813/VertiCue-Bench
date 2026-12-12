"""Reproduce AE-3 implementation audits and fixed-result statistics without inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audits import CF, layout, layout_map, flip, make_datasets
from core import (Bootstrap, OUTROOT, REPO, canon_gt, holm, interval, jsonl, mcnemar,
                  normalize, scope_tasks, sha, unique, unit_score, wilson, write_csv, write_json)

SCORING='ae3-offline-v1 (L5 reuses R1-5)'
L5_DIR=REPO/'scripts/l5_error_analysis'
sys.path.insert(0,str(L5_DIR))
from audit import parse as parse_l5  # verified R1-5 answer parser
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


def key_digest(questions):
    return hashlib.sha256(''.join(f'{k}\n' for k in sorted(questions)).encode()).hexdigest()


def seal(config, config_path, dataset_files):
    fixed = {r['prediction_path']:r['file_sha256'] for r in dataset_files}
    for r in config['runs']:
        if r['status']=='fixed_existing':
            fixed[r['path']]=fingerprint(Path(r['path']))
    lock=config_path.with_name(config_path.stem+'_fixed_lock.json')
    if not lock.exists():
        if any(row['status']!='pending_new_tool' for row in config['tool']):
            raise ValueError('Establish fixed-source lock before importing new Tool')
        write_json(lock,fixed)
    if json.loads(lock.read_text(encoding="utf-8-sig"))!=fixed:
        raise ValueError(f'Fixed data or prediction source changed. Check {lock} before creating another analysis.')
    return fixed


def current_tool(config,questions,manifest):
    pending,ready=[],[]
    forbidden={Path(r['path']).resolve() for r in config['runs'] if r['path']}
    existing_hashes=set(manifest.values())
    for t in config['tool']:
        if t['status']=='pending_new_tool':
            pending.append(dict(model=t['model'],status=t['status'],items='Tool task/aggregate metrics; Raw–Tool and Tool–Oracle paired tests, CIs; reply/table updates'))
            continue
        if t['status']!='new_tool_ready' or any(not t[x] for x in ('path','run_id','version','expected_ids','sha256')):
            raise ValueError(f"Incomplete or unsupported Tool configuration for {t['model']}")
        p=Path(t['path']).resolve()
        if any(a==p or a in p.parents or p in a.parents for a in forbidden) or t['sha256'] in existing_hashes:
            raise ValueError(f'New Tool must have its own source: {p}')
        if t['protocol']!='tool_once_task_geometry' or fingerprint(p)!=t['sha256']:
            raise ValueError(f'Unconfirmed Tool protocol or source changed: {p}')
        ids=[x.strip() for x in Path(t['expected_ids']).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        if len(ids)!=len(set(ids)) or set(ids)!=set(questions):
            raise ValueError(f'Invalid Tool question manifest: {p}')
        pr=predictions(p)
        missing=set(ids)-set(pr)
        archived_empty=set(t.get('archived_empty_as_wrong',[]))
        if set(pr)-set(ids) or missing!=set(t.get('declared_missing_ids',[])):
            raise ValueError(f'Tool archive coverage mismatch: {p}; missing {sorted(missing)}, extra {sorted(set(pr)-set(ids))}')
        if archived_empty-set(pr):
            raise ValueError(f'Missing expected empty-output record: {p}')
        for k,(_,_,r) in pr.items():
            if r.get('task')!=questions[k]['task'] or canon_gt(r.get('gt'))!=questions[k]['gt']:
                raise ValueError(f'Tool scoring reference mismatch: {k}')
            if t.get('archive_model_id') and r.get('model')!=t['archive_model_id']:
                raise ValueError(f'Tool model label differs from the pinned run: {p}/{k}')
            calls=r.get('tool_calls')
            count=0 if k in archived_empty else 1
            if not isinstance(calls,list) or len(calls)!=count:
                raise ValueError(f'Unexpected Tool once call count: {p}/{k}')
            if k in archived_empty and ((r.get('raw') or '').strip() or legacy_score(r)[0] is not False):
                raise ValueError(f'Empty-output scoring exception differs from archive: {p}/{k}')
            task=questions[k]['task']
            geometry='point' if task.startswith('L1-') else 'circle' if task=='L5-3' else 'box'
            if calls and calls[0].get('name')!=f'get_chm_{geometry}_depth':
                raise ValueError(f'Tool geometry differs from official protocol: {p}/{k}')
            if not isinstance(legacy_score(r)[0],bool):
                raise ValueError(f'Tool archive score is not resolved: {p}/{k}')
        ready.append(dict(t,condition='Tool',original_source=str(p),mapping=None))
    return pending,ready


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


def test_metadata(r,q,condition):
    expected=[]
    if condition=='Separate':
        expected=list((q.get('multi_image') or {}).values())
    elif condition=='RGB-only':
        expected=[(q.get('multi_image') or {}).get('rgb')]
    else:
        expected=[(q.get('images') or {}).get('previews')]
    path=r.get('image_path') or r.get('image_paths')
    logged=list(path.values()) if isinstance(path,dict) else path if isinstance(path,list) else [path] if path else []
    if logged and any(not ep or not str(val).endswith(ep) for val,ep in zip(logged,expected)):
        return 'explicit_image_path_mismatch'
    if logged and len(logged)!=len(expected):
        return 'explicit_image_count_mismatch'
    text=r.get('question')
    if isinstance(text,str) and text.strip() and normalized_stem(q['question'],q['task']) not in normalized_stem(text,q['task']):
        return 'explicit_question_text_mismatch'
    if condition=='Oracle' and isinstance(text,str) and '[ORACLE_CHM]' in text and ' '.join(q['oracle_prompt'].split()) not in ' '.join(text.split()):
        return 'explicit_oracle_text_mismatch'
    return 'stored_paths_match' if logged else 'no_historical_request'


def contiguous_layout_ids(dataset,archive):
    """Relate an evaluation indexed within each task to the cleaned source IDs."""
    order=lambda k:int(k.rsplit('_',1)[1])
    mapping={}
    for task in sorted({q['task'] for q in dataset.values()}):
        clean=sorted((k for k,q in dataset.items() if q['task']==task),key=order)
        logged=sorted((k for k,(_,_,r) in archive.items() if r['task']==task),key=order)
        if len(clean)!=len(logged) or [order(k) for k in logged]!=list(range(len(clean))):
            raise ValueError(f'Separate archive is not contiguously numbered: {task}')
        for new,old in zip(clean,logged):
            if dataset[new]['gt']!=canon_gt(archive[old][2]['gt']):
                raise ValueError(f'GT differs after matching task order: {new}, {old}')
            mapping[new]=old
    if len(mapping)!=len(dataset) or len(mapping)!=len(archive):
        raise ValueError('Separate task-order mapping must be one-to-one')
    return mapping


def normalize_runs(runs, q, mp, boots, fixed, layout_rows, flip_rows):
    manifest, audit, all_rows, issues = [], [], [], []
    datasets={}
    layout_by_id={r['question_id']:r for r in layout_rows}
    flip_by_id={r['triplet_id']:r for r in flip_rows}
    for run in runs:
        m,c=run['model'],run['condition']
        base={k:v for k,v in run.items() if k not in ('mapping','status','sha256')}
        if run['status'] in ('legacy_reference','not_applicable'):
            manifest.append(dict(base,source_status=run['status'],audit_status='not_applicable'))
            continue
        dataset=q[c]
        path=Path(run['path'])
        p=predictions(path)
        canonical_final=c=='Canonical' and run['mapping']=='final'
        reindexed=c=='Separate' and run['mapping']=='task_order'
        mapper=mp if canonical_final else contiguous_layout_ids(dataset,p) if reindexed else {}
        expected={mapper.get(k,k) for k in dataset}
        extras=set(p)-expected
        rgb_inapp=extras & (set(q['Raw'])-set(q['RGB-only'])) if c=='RGB-only' else set()
        extras=extras-rgb_inapp
        group_name='layout' if c in ('Canonical','Separate') else 'flip' if c in CF else 'main'
        records={}
        counts=Counter()
        expected_dataset='ISPRS-full_oracle' if c=='Oracle' else ('ISPRS-variant' if group_name=='layout' else ('ISPRS-L1-triplets-'+c if group_name=='flip' else 'ISPRS-final'))
        if c=='Tool':
            expected_dataset=run.get('qa_protocol','ISPRS-final')
        for key,info in dataset.items():
            source_id=mapper.get(key,key)
            source_info=q['Raw'][source_id] if canonical_final else info
            file,line,r=p.get(source_id,(None,None,None))
            problem=None
            evidence='no_record'
            if r is not None:
                if r.get('task')!=info['task'] or canon_gt(r.get('gt'))!=info['gt']:
                    problem='archive_task_or_gt_mismatch'
                evidence=test_metadata(r,source_info,c)
                if evidence.startswith('explicit_'):
                    problem=evidence
            if c in CF and flip_by_id[key].get(f'{c.lower()}_rule_gt')!=info['gt']:
                problem='counterfactual_height_outside_reference_bins'
            oc,method,judge=legacy_score(r or {})
            status,a,y,reason=score(r,info)
            if status=='empty_output' and (method in ('judge','llm_judge') or judge):
                status='score_cannot_confirm'
            if c=='Tool' and key in run.get('archived_empty_as_wrong',[]) and status=='empty_output':
                y=0
                reason='archived_empty_scored_wrong'
            if problem:
                y=None
            content_evidence='fixed_dataset'
            if c in ('Canonical','Separate'):
                content_evidence='layout_author_confirmed_shared_paths' if reindexed else 'layout_unverified_historical_payload'
                if not layout_by_id[key]['all_files_readable']:
                    content_evidence='layout_missing_prepared_file'
            if c in CF:
                content_evidence='counterfactual_edited_numeric_raster_unavailable' if flip_by_id[key].get('saved_values_match_all_gt') else 'counterfactual_unverified_reference'
            counts[status]+=1
            counts['archived_correct']+=oc is True
            counts['unified_correct']+=y==1
            counts['analysis_n']+=y is not None
            counts['explicit_problem']+=bool(problem)
            counts['matching_saved_path']+=evidence=='stored_paths_match'
            counts['no_historical_request']+=evidence=='no_historical_request'
            counts['score_changed']+=isinstance(oc,bool) and y is not None and int(oc)!=y
            calls=(r or {}).get('tool_calls')
            tool_n=len(calls) if c=='Tool' and isinstance(calls,list) else None
            if tool_n is not None:
                counts[f'archived_tool_calls_{tool_n}']+=1
            body=(r or {}).get('raw',(r or {}).get('prediction'))
            row=dict(model_id=m,condition=c,run_id=run['run_id'],experiment_version=run['version'],
                     dataset_version=expected_dataset,gt_version=expected_dataset,scoring_version=SCORING,
                     question_id=key,prediction_question_id=source_id,task=info['task'],level=info['task'].split('-')[0],
                     source_scene_ids=info['source_scenes'],scene_group=boots[group_name].groups[key],
                     question_type=info['question_type'],answer_space_size=info['answer_space_size'],answer_space=info['answer_space'],
                     chance=info['chance'],gt=info['gt'],parsed_answer=a,archived_correct=oc,archived_method=method,
                     archived_judge=judge,unified_correct=y,output_status=status,parse_reason=reason,
                     input_check=evidence,content_evidence=content_evidence,issue=problem,
                     prediction_path=file,prediction_line=line,qa_path=source_info['qa_file'],qa_line=source_info['qa_line'],
                     source_gt_path=info['gt_file'],stored_image_field=(r or {}).get('image_field'),
                     stored_image_path=(r or {}).get('image_path'),
                     archived_tool_calls=tool_n,archived_tool_name=calls[0].get('name') if tool_n else None,
                     response_hash=hashlib.sha256(body.encode()).hexdigest() if isinstance(body,str) and body else None,
                     response_length=len(body) if isinstance(body,str) else 0)
            records[key]=row
            if problem or y is None or status=='invalid_answer' or (oc is not None and y!=oc):
                desc=problem or (status if y is None or status=='invalid_answer' else 'rescored_disagreement')
                issues.append(dict(model=m,condition=c,question_id=key,issue=desc,original_correct=oc,unified_correct=y,
                                   prediction_path=file,prediction_line=line))
        for key in sorted(extras | rgb_inapp):
            f,l,_=p[key]
            issues.append(dict(model=m,condition=c,question_id=key,issue='rgb_L4_not_applicable' if key in rgb_inapp else 'outside_selected_dataset',prediction_path=f,prediction_line=l))
        datasets[(m,c)] = records
        all_rows.extend(records.values())
        status='issue_found' if extras or counts['explicit_problem'] else 'insufficient_evidence' if counts['no_historical_request'] or group_name!='main' else 'verified'
        manifest.append(dict(base,source_status=run['status'],audit_status=status,dataset_version=expected_dataset,
                             gt_version=expected_dataset,scoring_version=SCORING,model_version=m,
                             model_build='archival build undisclosed',expected_n=len(expected),expected_id_sha256=key_digest(expected),
                             sha256=fixed.get(str(path),run.get('sha256')),intended_image_protocol={'RGB-only':'rgb_only','Separate':'multi_image (RGB, CHM)','Oracle':'previews + frozen oracle_prompt','Tool':'tool_once_task_geometry'}.get(c,'previews')))
        audit.append(dict(model=m,condition=c,expected=len(expected),archived_total=len(p),archived_all_correct=sum(legacy_score(x[2])[0] is True for x in p.values()),
                          id_mapping='task_order' if reindexed else 'variant_final_manifest' if canonical_final else 'question_id',
                          unexpected=len(extras),not_applicable_l4=len(rgb_inapp),audit_status=status,**counts))
    return manifest,audit,all_rows,issues,datasets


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
        group='layout' if c in ('Canonical','Separate') else 'flip' if c in CF else 'main'
        source='descriptive_archive_only' if group!='main' else 'fixed_archive'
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


def same_long_output(a,b):
    return a['response_length']>=150 and bool(a['response_hash']) and a['response_hash']==b['response_hash']


def paired_metrics(config,datasets,boots,q,layout_rows):
    results=[]
    for f in config['families']:
        a,b=f['a'],f['b']
        group='layout' if a=='Canonical' else 'flip' if a=='Baseline' else 'main'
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
            # The layout IDs were verified via the Variant→Final mapping. Mismatched prompt templates remain a separate sensitivity stratum.
            layout_incompatible={r['question_id'] for r in layout_rows if r['source_field_diffs'] or not r['gt_match'] or not r['options_match']} if group=='layout' else set()
            admissible=expected-different_gt-different_meaning-layout_incompatible
            pairs={k:(da[k],db[k]) for k in admissible & da.keys() & db.keys()
                   if da[k]['unified_correct'] is not None and db[k]['unified_correct'] is not None}
            bs=boots[group].samples((k,x['task'],y['unified_correct']-x['unified_correct'],
                                      unit_score(y['unified_correct'],y['chance'])-unit_score(x['unified_correct'],x['chance'])) for k,(x,y) in sorted(pairs.items()))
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
                zlo,zhi,_=interval(samp[:,1])
                status='pending_new_tool' if (a=='Tool' and not da) or (b=='Tool' and not db) else (
                    'descriptive_archive_only' if group!='main' or f.get('descriptive') else 'fixed_paired')
                method,pval=mcnemar(n10,n01) if n and status=='fixed_paired' else (None,None)
                results.append(dict(model=m,a=a,b=b,scope=scope,family=f["name"]+':'+kind,pair_status=status,
                                    n_expected_common=len(subset),n_a_expected=sum(k in q[a] for k in subset),n_b_expected=sum(k in q[b] for k in subset),
                                    n_a_usable=sum(k in da and da[k]['unified_correct'] is not None for k in subset),
                                    n_b_usable=sum(k in db and db[k]['unified_correct'] is not None for k in subset),
                                    n_gt_or_space_mismatch=len(subset&different_gt),n_stem_different=len(subset&different_question),
                                    n_layout_source_mismatch=len(subset&layout_incompatible),n_unpaired=len(subset)-n,n_paired=n,
                                    n_scene_groups=len({x['scene_group'] for x,y in v}),accuracy_a=aacc,accuracy_b=bacc,
                                    shared_archived_scored_n=len(old_v),
                                    delta_archived_scoring=sum(int(y)-int(x) for x,y in old_v)/len(old_v) if old_v else None,
                                    delta=d,delta_low=lo,delta_high=hi,boot_valid=reps,
                                    normalized_delta=float(np.mean([unit_score(y['unified_correct'],y['chance'])-unit_score(x['unified_correct'],x['chance']) for x,y in v])) if v else None,
                                    normalized_delta_low=zlo,normalized_delta_high=zhi,n11=n11,n10=n10,n01=n01,n00=n00,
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


def output_identity(datasets,mp):
    out=[]
    for (model,a),rows in datasets.items():
        targets={'Canonical':['Separate'],'Baseline':['Flip','Placebo'],'Raw':['RGB-only','Oracle']}.get(a,[])
        for b in targets:
            other=datasets.get((model,b),{})
            for k in rows.keys()&other.keys():
                x,y=rows[k],other[k]
                if same_long_output(x,y):
                    out.append(dict(model=model,a=a,b=b,question_id=k,length=x['response_length'],hash=x['response_hash'],
                                     a_path=x['prediction_path'],a_line=x['prediction_line'],b_path=y['prediction_path'],b_line=y['prediction_line'],
                                     finding='identical long response; inspect provenance before attributing to cache'))
    return sorted(out,key=lambda z:(z['model'],z['a'],z['b'],z['question_id']))


def changes(old,new,out):
    def keyed(path):
        with path.open(encoding='utf-8-sig') as f:
            return {(r['model'],r['a'],r['b'],r['scope']):r for r in csv.DictReader(f)}
    a,b=(keyed(d/'paired_comparisons.csv') for d in (old,new))
    cols=('n_paired','delta','delta_low','delta_high','p_adjusted','pair_status')
    rows=[]
    for key,r in b.items():
        for c in cols:
            if r[c]!=a.get(key,{}).get(c):
                rows.append(dict(model=key[0],comparison=f'{key[1]} to {key[2]}',scope=key[3],field=c,previous=a.get(key,{}).get(c),current=r[c]))
    for key in sorted(a.keys()-b.keys()):
        rows.append(dict(model=key[0],comparison=f'{key[1]} to {key[2]}',scope=key[3],field='pair_status',
                         previous=a[key]['pair_status'],current='outside_current_tool_comparison_plan'))
    write_csv(out/'changes.csv',rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--version',required=True)
    p.add_argument('--stage',choices=('audit','all','report'),default='all')
    p.add_argument('--previous',type=Path)
    args=p.parse_args()
    if Path(args.version).name!=args.version or args.version in ('.','..'):
        p.error('Provide a plain version directory name')
    out=OUTROOT/args.version
    if args.stage=='report':
        from report import report
        report(out)
        return
    if out.exists():
        raise FileExistsError(out)
    config=json.loads(args.config.read_text(encoding="utf-8-sig"))
    q,g,files=make_datasets()
    if config.get('tool_question_source')=='full_oracle':
        q['Tool']=q['Oracle']
    elif config.get('tool_question_source') not in (None,'final'):
        raise ValueError('Unsupported Tool question source')
    files=[dict(condition=d['condition'],prediction_path=d['path'],file_sha256=d['sha256']) for d in files]
    fixed=seal(config,args.config,files)
    pending,tool=current_tool(config,q['Tool'],fixed)
    out.mkdir(parents=True)
    write_json(out/'config_snapshot.json',config)
    write_csv(out/'dataset_files.csv',files)
    write_csv(out/'pending_tool_items.csv',pending)
    write_csv(out/'expected_question_ids.csv',[dict(condition=c,question_id=k,task=r['task'],gt=r['gt']) for c,d in q.items() for k,r in d.items()])
    mp=layout_map(q['Raw'],q['Separate'])
    layout_rows=layout(out,q,g,mp)
    flip_rows=flip(out,q,g)
    if args.stage=='audit':
        return
    boot={k:Bootstrap(d,config['bootstrap_draws'],config['seed']+i) for i,(k,d) in enumerate((('main',q['Raw']),('layout',q['Separate']),('flip',q['Baseline'])))}
    runs=config['runs']+tool
    manifest,audit,all_rows,issues,datasets=normalize_runs(runs,q,mp,boot,fixed,layout_rows,flip_rows)
    for path,rs in [('run_manifest',manifest),('data_audit',audit),('per_question_results',all_rows),('affected_results',issues)]:
        write_csv(out/f'{path}.csv',rs)
    if config.get('layout_reindexed'):
        mappers=[{k:r['prediction_question_id'] for k,r in v.items()} for (m,c),v in datasets.items() if c=='Separate']
        if not mappers or any(m!=mappers[0] for m in mappers):
            raise ValueError('Separate model archives disagree on the shared question mapping')
        write_csv(out/'layout_question_id_map.csv',[dict(archived_question_id=mappers[0][k],variant_question_id=k,
            final_question_id=mp[k],task=row['task'],gt=row['gt'],image_field='multi_image',
            rgb=row['multi_image']['rgb'],chm=row['multi_image']['chm']) for k,row in q['Separate'].items()])
    versions={(r['model'],r['condition']):r['version'] for r in runs}
    write_csv(out/'identical_long_outputs.csv',output_identity(datasets,mp))
    leaf,agg=summary_metrics(datasets,boot,versions)
    write_csv(out/'task_metrics.csv',leaf)
    write_csv(out/'aggregate_metrics.csv',agg)
    write_csv(out/'paired_comparisons.csv',paired_metrics(config,datasets,boot,q,layout_rows))
    write_csv(out/'task_chance_levels.csv',[dict(task=t,n=len(rs),format=sorted({r['question_type'] for r in rs}),
        legal_spaces=sorted({tuple(r['answer_space']) for r in rs}),sizes=sorted({r['answer_space_size'] for r in rs}),
        chance_levels=sorted({r['chance'] for r in rs}),evidence=sorted({r['gt_file'] for r in rs}))
        for t in sorted({r['task'] for r in q['Raw'].values()}) for rs in [[r for r in q['Raw'].values() if r['task']==t]]])
    write_csv(out/'oracle_alignment.csv',[dict(question_id=k,task=q['Raw'][k]['task'],raw_gt=q['Raw'][k]['gt'],oracle_gt=r['gt'],
        qa_stem_same=q['Raw'][k]['question']==r['question'],
        qa_stem_equivalent=normalized_stem(q['Raw'][k]['question'],r['task'])==normalized_stem(r['question'],r['task']),
        raw_qa=q['Raw'][k]['qa_file'],oracle_qa=r['qa_file'],qa_line=r['qa_line'],
        oracle_value_fields=sorted({k for m in r['oracle_chm'] for k in m['result']}),oracle_prompt_sha256=hashlib.sha256(r['oracle_prompt'].encode()).hexdigest()) for k,r in q['Oracle'].items()])
    write_json(out/'analysis_metadata.json',dict(seed=config['seed'],bootstrap_draws=config['bootstrap_draws'],
               groups={k:len(v.ids) for k,v in boot.items()},counts={c:len(d) for c,d in q.items()},scoring=SCORING,
               config_sha256=sha(args.config),layout_map_sha256=sha(REPO/'data/Variant_Robustness/variant_final_match_report.json')))
    if args.previous:
        changes(args.previous,out,out)
    from report import report
    report(out)


if __name__=='__main__':
    main()
