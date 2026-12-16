"""Compare performance by land cover and ecoregion on the main VertiCue-Bench split."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO/p) for p in ('scripts/statistical_analysis','scripts/dataset_construction','scripts/land_cover_grouping')]
from audits import GT, QA, load as load_qa
from core import Bootstrap, interval, scope_tasks, sha, wilson, write_csv, write_json
from land_cover_accuracy_by_model import LAND_COVER_ID_TO_NAME, normalize_data_path
from run import combine

SOURCE_INVENTORY=REPO/'scripts/dataset_construction/source_inventory.py'
from source_inventory import refs, source_stem

UNKNOWN='UNASSIGNED'
L5={'L5-1':'SGF','L5-2':'CMD','L5-3':'OSP'}


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def index(path):
    by_path,by_name=defaultdict(dict),defaultdict(dict)
    for r in csv_rows(path):
        identity=(r['chm'],r['naip'],r['land_cover'],r['us_l3code'])
        for k in ('chm','naip'):
            name=normalize_data_path(r[k])
            by_path[name][identity]=r
            by_name[Path(name).name][identity]=r
    return by_path,by_name


def singleton(mapping,key):
    items=mapping.get(key,{})
    return next(iter(items.values())) if len(items)==1 else None


def attach(qa,gt,meta,ecoregions,scene_groups):
    by_path,by_name=index(meta)
    assigned,links={},[]
    for qid,q in qa.items():
        g=gt[qid]
        resolved={k:singleton(by_path,normalize_data_path(g[k])) for k in ('chm_path','naip_path') if isinstance(g.get(k),str)}
        picked=next((k for k,r in resolved.items() if r),None)
        main=resolved.get(picked)
        reason='primary_gt_chm' if picked=='chm_path' else 'primary_gt_naip'
        if main is None:
            reason='primary_paths_unmatched_or_ambiguous'
        elif any(r is not None and r!=main for r in resolved.values()):
            reason='top_level_chm_naip_conflict'
            main=None
        task=q['task']
        role='single_source'
        target=None
        ev=g.get('evidence_gt',{})
        if task=='L4-3':
            target=ev['swap_source']['real_chm_path']
            role='rgb_query_and_registered_chm'
        elif task in ('L5-1','L5-2'):
            k=g['gt'] if task=='L5-1' else {'A':'up','B':'low'}[g['gt']]
            target=ev['per_option_paths'][k]['chm_path']
            role='stored_gt_target_'+k
        if main and target and normalize_data_path(target)!=normalize_data_path(main['chm']):
            reason='stored_primary_and_target_conflict'
            main=None
        local=[]
        for rrole,filename in refs(g):
            m=singleton(by_name,filename)
            local.append(dict(question_id=qid,task=task,role=rrole,filename=filename,source_scene_id=source_stem(filename),
                              source_chm=m['chm'] if m else None,source_naip=m['naip'] if m else None,
                              land_cover=m['land_cover'] if m else UNKNOWN,ecoregion=m['us_l3code'] if m else UNKNOWN,
                              primary_source=bool(main and m==main),resolved=bool(m)))
        ec=sorted({r['ecoregion'] for r in local if r['resolved']})
        lc=sorted({r['land_cover'] for r in local if r['resolved']})
        sources=sorted({r['source_scene_id'] for r in local})
        lc_id=main['land_cover'] if main and main['land_cover'] in LAND_COVER_ID_TO_NAME else UNKNOWN
        ec_id=main['us_l3code'] if main and main['us_l3code'] in ecoregions else UNKNOWN
        assigned[qid]=dict(question_id=qid,task=task,level=task.split('-')[0],l5_task=L5.get(task,''),gt=q['gt'],
                           source_scene_group=scene_groups[qid],primary_chm=main['chm'] if main else None,
                           primary_naip=main['naip'] if main else None,primary_source_scene=source_stem(main['chm']) if main else None,
                           anchor_role=role,assignment_rule=reason,land_cover=lc_id,
                           land_cover_name=LAND_COVER_ID_TO_NAME.get(lc_id,UNKNOWN),ecoregion=ec_id,
                           ecoregion_name=ecoregions.get(ec_id,{}).get('en',UNKNOWN),all_source_scene_ids=sources,
                           all_source_landcovers=lc,all_source_ecoregions=ec,n_source_scenes=len(sources),
                           cross_landcover=len(lc)>1,cross_ecoregion=len(ec)>1,
                           unresolved_source_references=sum(not r['resolved'] for r in local),gt_path=q['gt_file'],qa_path=q['qa_file'],qa_line=q['qa_line'])
        links.extend(local)
    return assigned,links


def predictions(ae3,q,assigned,conditions):
    runs=defaultdict(dict)
    joined=[]
    for r in csv_rows(ae3/'per_question_results.csv'):
        c=r['condition']
        if c not in conditions:
            continue
        k=r['question_id']
        m=r['model_id']
        b=assigned[k]
        d=q[c][k]
        if (r['gt'] != d['gt'] or r['task'] != b['task'] or r['scene_group'] != b['source_scene_group']
                or k in runs[(m,c)]):
            raise ValueError(f"Invalid or duplicate result for {m}/{c}/{k}")
        y=int(r['unified_correct']) if r['unified_correct']!='' else None
        if y not in (0, 1, None):
            raise ValueError(f'Invalid score for {m}/{c}/{k}')
        runs[(m,c)][k]=y
        joined.append(dict(r,ecoregion=b['ecoregion'],land_cover=b['land_cover'],primary_source_scene=b['primary_source_scene'],
                           anchor_role=b['anchor_role'],cross_ecoregion=b['cross_ecoregion'],cross_landcover=b['cross_landcover']))
    for (m,c),data in runs.items():
        if data.keys()!=q[c].keys():
            raise ValueError(f'Unexpected question set: {m}/{c}')
    if not runs:
        raise ValueError('No matching conditions in the selected results.')
    return runs,joined


class Subset:
    """Keep the sampling draws and task weights, sliced to a fixed group and condition."""
    def __init__(self,values,qa,boot):
        self.qa=qa
        self.boot=boot
        self.total=defaultdict(list)
        self.expected=Counter()
        for k,y in sorted(values.items()):
            task=qa[k]['task']
            self.expected[task]+=1
            if y is not None:
                self.total[task].append((k,y))
        self.counts=Counter({t:len(v) for t,v in self.total.items()})
        self.samples=boot.samples((k,t,y,0.) for t,rows in self.total.items() for k,y in rows)

    def calculate(self,tasks):
        rows=[row for t in tasks for row in self.total[t]]
        n=len(rows)
        num=sum(y for _,y in rows)
        keys={self.boot.groups[k] for k,_ in rows}
        bs=combine(self.samples,self.counts,tasks)[:,0] if n else np.full(self.boot.draws,np.nan)
        return sum(self.expected[t] for t in tasks),n,num,len(keys),bs


def summary(s,tasks,conf,paired=False):
    expected,n,k,g,bs=s.calculate(tasks)
    lo,hi,reps=interval(bs)
    l,w=wilson(k,n) if not paired else (None,None)
    if g<conf['min_scene_clusters']:
        lo=hi=None
    return dict(n_expected=expected,n=n,n_excluded=expected-n,n_scene_clusters=g,n_small=0<n<conf['small_stratum_n'],
                estimate=k/n if n else None,n_correct=k if not paired else None,net_correct=k if paired else None,
                cluster_ci_low=lo,cluster_ci_high=hi,cluster_bootstrap_valid=reps,
                wilson_low=l,wilson_high=w,ci_status=('no_usable_items' if not n else 'one_scene_wilson_item_reference' if lo is None and not paired
                else 'one_scene_no_cluster_interval' if lo is None else 'scene_bootstrap')),bs


def partition(values,assigned,field,codes,boot):
    slots={g:{} for g in codes}
    for k,y in values.items():
        slots[assigned[k][field]][k]=y
    return {g:Subset(v,assigned,boot) for g,v in slots.items()}


def pair_values(a,b,qa,qb):
    result={}
    a_kept,b_kept={},{}
    for k in sorted(a.keys()&b.keys()):
        left,right=qa[k],qb[k]
        eligible=(a[k] is not None and b[k] is not None and left['task']==right['task'] and left['gt']==right['gt']
                  and left['answer_space']==right['answer_space'] and left['question']==right['question'])
        result[k]=b[k]-a[k] if eligible else None
        a_kept[k]=a[k] if eligible else None
        b_kept[k]=b[k] if eligible else None
    return result,a_kept,b_kept


def macro(parts,codes):
    chosen=[(g,parts[g]) for g in codes if parts[g][0]['n']]
    if not chosen:
        return dict(categories=[],class_n={},class_scene_clusters={},small_categories=[],equal=None,equal_ci_low=None,equal_ci_high=None,bootstrap_complete=0)
    stack=np.stack([series for _,(_,series) in chosen])
    lo,hi,reps=interval(stack.mean(axis=0))
    return dict(categories=[g for g,_ in chosen],class_n={g:x['n'] for g,(x,_) in chosen},
                class_scene_clusters={g:x['n_scene_clusters'] for g,(x,_) in chosen},
                small_categories=[g for g,(x,_) in chosen if x['n_small']],
                single_scene_categories=[g for g,(x,_) in chosen if x['n_scene_clusters']==1],
                equal=float(np.mean([x['estimate'] for _,(x,_) in chosen])),equal_ci_low=lo,equal_ci_high=hi,
                bootstrap_complete=reps,
                macro_ci_scope='conditional_on_observed_scenes_including_singletons' if any(x['n_scene_clusters']==1 for _,(x,_) in chosen)
                else 'all_observed_class_scene_clusters')


def compare_outputs(ae3,condition_rows,pair_rows):
    counts={(x['model'],x['a'],x['b'],x['scope']):x for x in csv_rows(ae3/'paired_comparisons.csv') if x['pair_status']=='fixed_paired'}
    for r in pair_rows:
        key=(r['model'],r['a'],r['b'],r['scope'])
        if key not in counts:
            continue  # Paired tests are optional for descriptive comparisons.
        saved=counts[key]
        if (r['n'] != int(saved['n_paired']) or r['n_expected'] != int(saved['n_expected_common'])
                or (r['n'] and abs(r['estimate'] - float(saved['delta'])) >= 1e-12)):
            raise ValueError(f"Paired statistics differ for {key}")
    counts={}
    for file in ('task_metrics.csv','aggregate_metrics.csv'):
        for r in csv_rows(ae3/file):
            if r['aggregation']=='item_micro':
                counts[(r['model'],r['condition'],r['scope'])]=r
    for r in condition_rows:
        key=(r['model'],r['condition'],r['scope'])
        saved=counts[key]
        if r['n'] != int(saved['n']) or r['n_correct'] != int(saved['n_correct']):
            raise ValueError(f"Score totals differ for {key}")


def analyze(out,config,config_path):
    ae3=REPO/config['ae3_output']
    meta=REPO/config['source_metadata']
    aem=json.loads((ae3/'analysis_metadata.json').read_text(encoding="utf-8-sig"))
    raw,gt,inputs=load_qa(QA/'VertiCueBench/raw',GT)
    rgb={k:r for k,r in raw.items() if not r['task'].startswith('L4-')}
    q={'Raw':raw, 'Oracle':raw, 'RGB-only':rgb, 'Tool':raw}
    boot=Bootstrap(raw,aem['bootstrap_draws'],aem['seed'])
    # Positive mean-one/variance-one cluster weights keep rare task cells in every draw.
    # All conditions and strata share the same scene weights, so paired dependence is retained.
    rng=np.random.default_rng(aem['seed'])
    boot.weights=rng.exponential(size=(boot.draws,len(boot.ids))).astype(np.float32)
    assigned,refs_table=attach(raw,gt,meta,config['ecoregions'],boot.groups)
    runs,joined=predictions(ae3,q,assigned,config['conditions'])
    write_csv(out/'question_groups.csv',list(assigned.values()))
    write_csv(out/'source_references.csv',refs_table)
    write_csv(out/'predictions_with_groups.csv',joined)
    write_csv(out/'unassigned.csv',[r for r in assigned.values() if UNKNOWN in (r['ecoregion'],r['land_cover'])])
    dimensions={'ecoregion':list(config['ecoregions']),
                'land_cover':[code for code in LAND_COVER_ID_TO_NAME if any(r['land_cover']==code for r in assigned.values())]}
    for field,codes in dimensions.items():
        if any(r[field]==UNKNOWN for r in assigned.values()):codes.append(UNKNOWN)
    rows={d:[] for d in dimensions}
    equal,pair_all=[],[]
    comparisons=[(m,a,b,pair_values(runs[(m,a)],runs[(m,b)],q[a],q[b])) for a,b in config['pairs']
                 for m in sorted({m for m,c in runs if c==a and (m,b) in runs})]
    analyses=[(dict(model=m,condition=c),values,None,None) for (m,c),values in sorted(runs.items())]
    analyses.extend((dict(model=m,a=a,b=b),*v) for m,a,b,v in comparisons)
    for label,values,va,vb in analyses:
        paired=va is not None
        partitions={k:partition(values,assigned,k,cs,boot) for k,cs in dimensions.items()}
        base=Subset(values,assigned,boot)
        task_set={assigned[k]['task'] for k in values}
        for scope,tasks in scope_tasks(task_set):
            if not tasks:continue
            r,_=summary(base,tasks,config,paired)
            identity=dict(label,metric='difference_b_minus_a' if paired else 'accuracy',scope=scope,l5_task=L5.get(scope,''))
            group_land={}
            group_accuracy_a={}
            group_accuracy_b={}
            for field,ps in partitions.items():
                seen_n=seen_expected=0
                for code,p in ps.items():
                    cell,samples=summary(p,tasks,config,paired)
                    seen_n+=cell['n']
                    seen_expected+=cell['n_expected']
                    assert not cell['n'] or cell['cluster_bootstrap_valid']==boot.draws,(label,scope,field,code)
                    named=(config['ecoregions'].get(code,{}).get('en',UNKNOWN) if field=='ecoregion' else LAND_COVER_ID_TO_NAME.get(code,UNKNOWN))
                    extra={}
                    if paired:
                        keys=[k for task in tasks for k,_ in p.total[task]]
                        extra=dict(correct_a=sum(va[k] for k in keys),correct_b=sum(vb[k] for k in keys),
                                   accuracy_a=sum(va[k] for k in keys)/len(keys) if keys else None,
                                   accuracy_b=sum(vb[k] for k in keys)/len(keys) if keys else None)
                    rows[field].append(dict(identity,group_code=code,group_name=named,**cell,**extra))
                    if field=='land_cover':
                        group_land[code]=(cell,samples)
                        if paired:
                            group_accuracy_a[code]=extra['accuracy_a']
                            group_accuracy_b[code]=extra['accuracy_b']
                assert seen_n==r['n'] and seen_expected==r['n_expected'],(label,scope,field)
            cs=[k for k in dimensions['land_cover'] if k!=UNKNOWN]
            equal_main=macro(group_land,cs)
            major=macro(group_land,[c for c in config['major_landcover_codes'] if c in cs])
            eq=dict(identity,**r,**equal_main,major_sensitivity=major['equal'],major_categories=major['categories'],
                    major_ci_low=major['equal_ci_low'],major_ci_high=major['equal_ci_high'],major_bootstrap_complete=major['bootstrap_complete'])
            if paired and r['n']:
                kept=[k for task in tasks for k,_ in base.total[task]]
                eq.update(micro_accuracy_a=sum(va[k] for k in kept)/len(kept),micro_accuracy_b=sum(vb[k] for k in kept)/len(kept))
                if eq['categories']:
                    eq.update(equal_accuracy_a=float(np.mean([group_accuracy_a[c] for c in eq['categories']])),
                              equal_accuracy_b=float(np.mean([group_accuracy_b[c] for c in eq['categories']])))
                    assert abs(eq['equal_accuracy_b']-eq['equal_accuracy_a']-eq['equal'])<1e-12
            if UNKNOWN in group_land:
                eq['n_unassigned']=group_land[UNKNOWN][0]['n']
                valid_classes=[group_land[g][0] for g in cs]
                n=sum(x['n'] for x in valid_classes)
                eq['comparable_assigned_micro']=sum((x['net_correct'] if paired else x['n_correct']) for x in valid_classes)/n if n else None
            else:
                eq.update(n_unassigned=0,comparable_assigned_micro=r['estimate'])
            equal.append(eq)
            if paired:pair_all.append(eq)
    compare_outputs(ae3,[r for r in equal if r['metric']=='accuracy'],pair_all)
    write_csv(out/'ecoregion_results.csv',rows['ecoregion'])
    write_csv(out/'land_cover_results.csv',rows['land_cover'])
    write_csv(out/'micro_vs_equal_land_cover.csv',equal)
    write_csv(out/'group_task_support.csv',[dict(group_type=field,group_code=code,scope=scope,n=sum(r[field]==code and r['task'] in tasks for r in assigned.values()))
              for field,codes in dimensions.items() for code in codes for scope,tasks in scope_tasks({r['task'] for r in assigned.values()})])
    pths=[config_path,meta,ae3/'per_question_results.csv',ae3/'run_manifest.csv',ae3/'config_snapshot.json',ae3/'paired_comparisons.csv',
          ae3/'analysis_metadata.json',REPO/'scripts/land_cover_grouping/land_cover_accuracy_by_model.py',REPO/'scripts/statistical_analysis/core.py',
          REPO/'scripts/statistical_analysis/run.py',SOURCE_INVENTORY,Path(__file__),Path(__file__).with_name('report_r1_6.py')]
    write_csv(out/'source_manifest.csv',[dict(path=str(p),sha256=sha(p)) for p in pths]+inputs)
    write_csv(out/'model_condition_sources.csv',[r for r in csv_rows(ae3/'run_manifest.csv') if (r['model'],r['condition']) in runs])
    write_json(out/'analysis_summary.json',dict(version=out.name,n_questions=len(raw),n_scenes=len(boot.ids),n_distinct_source_chm=len({r['source_scene_id'] for r in refs_table}),
               bootstrap_draws=boot.draws,bootstrap_method='shared_scene_cluster_exponential_multiplier',seed=aem['seed'],
               n_model_conditions=len(runs),pairs=Counter(f'{b}−{a}' for _,a,b,_ in comparisons),
               groups={d:dict(Counter(r[d] for r in assigned.values())) for d in dimensions},
               multicandidate=Counter(r['task'] for r in assigned.values() if r['n_source_scenes']>1),
               cross_landcover=Counter(r['task'] for r in assigned.values() if r['cross_landcover']),
               cross_ecoregion=Counter(r['task'] for r in assigned.values() if r['cross_ecoregion']),
               n_unresolved_references=sum(not r['resolved'] for r in refs_table),
               checked_accuracy_rows=len(equal)-len(pair_all),pair_rows=len(pair_all),
               scoring_version=sorted({r['scoring_version'] for r in joined}),config=str(config_path)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=REPO/'configs/r1_6_original_strata.json')
    p.add_argument('--version',required=True)
    p.add_argument('--reference-dir','--ae3-output',type=Path, help='Directory produced by the statistical analysis')
    p.add_argument('--stage',choices=['all','report'],default='all')
    a=p.parse_args()
    if Path(a.version).name!=a.version or a.version in ('.','..'):
        p.error('Version must be a directory name')
    out=REPO/'outputs/regional_analysis'/a.version
    if a.stage=='all':
        conf=json.loads(a.config.read_text(encoding="utf-8-sig"))
        if a.reference_dir:
            conf['ae3_output']=str(a.reference_dir.resolve())
        out.mkdir(parents=True)
        write_json(out/'config_snapshot.json',conf)
        analyze(out,conf,a.config.resolve())
    from report_r1_6 import report
    report(out)


if __name__=='__main__':
    main()
