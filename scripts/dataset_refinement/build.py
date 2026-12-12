"""Incrementally replace missing-CHM examples, preserving frozen task rules."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import importlib
import itertools
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import lil_matrix

from repair_support import (ROOT,audit_before,cf_tag,check_chm,clean_question,clone_external,clone_group,
                    csv_out,good_group,good_gt,good_path,gt_key,jsonl,read,read_jsonl,setup,sha,source_dict,target,write_json)
from assemble import CONDITIONS,LABELS,new_records,render
from stage import build_task
from external import cases_l5
from l5 import KEYS,Case,balance,chip_edit,display_bounds,measure,old_case,open_tile,osp_edit
from pack import VARIANTS,allowed_request,assets,qa_builder,question,record,task_files
from run import archive_cases,osp_cases,triplet


def token(row):
    g=row['gt'];task=row['task']
    if task=='L5-3':
        centers=g['evidence_gt']['roi']['centers_rc']
        return task,tuple(row['source_ids']),tuple(sorted(tuple(x) for x in centers.values()))
    if task.startswith('L5-'):
        return task,target(g),tuple(sorted(row['source_ids']))
    return None


def choose(config,ecfg,pool,src):
    groups=defaultdict(list);limits={};rng=random.Random(config['seed'])
    def add(i,k,n):
        groups[k].append(i);limits[k]=n
    for i,r in enumerate(pool):
        t=r['task'];g=r['gt'];a=gt_key(g['gt'],t)
        add(i,('task',t),ecfg['quotas'][t])
        if t in ecfg['l5_slots']:
            add(i,('target',t,target(g),a),ecfg['l5_slots'][t].get(target(g),{}).get(a,0))
        elif t in ecfg['answer_slots']:
            add(i,('answer',t,a),ecfg['answer_slots'][t].get(a,0))
        else:
            add(i,('ranking',a),1)
        for s in r['source_ids']:
            add(i,('source',s),ecfg['source_cap'])
        if (mark:=token(r)) is not None:
            add(i,('unique',str(mark)),1)
    matrix=lil_matrix((len(groups),len(pool)))
    for k,indices in enumerate(groups.values()):
        matrix[k,indices]=1
    cost=[-100000-1000*bool(r.get('current'))-10*bool(r.get('existing'))+rng.random()*.0001 for r in pool]
    result=milp(cost,integrality=np.ones(len(pool)),bounds=Bounds(0,1),
                constraints=LinearConstraint(matrix.tocsr(),0,list(limits.values())),
                options={'time_limit':ecfg['max_selection_seconds']})
    if result.x is None:raise RuntimeError(result.message)
    selected=[r for r,x in zip(pool,result.x) if x>.5]
    counts=Counter(r['task'] for r in selected)
    print('Selection',len(selected),'current kept',sum(bool(r.get('current')) for r in selected),dict(counts),flush=True)
    return selected,counts


def l5_pool(config,cfg,rows,out,rng):
    pool=[];templates=qa_builder.load_templates(ROOT/cfg['template'])
    for task,values in [('L5-1',cfg['external_sgf']),('L5-2',cfg['external_cmd'])]:
        for tag in values:
            n=0
            for case in cases_l5(rows,cfg,task,tag,rng):
                d,why=measure(case,cfg['oracle_decimals'])
                if d is None:continue
                for label in KEYS[task]:
                    case2,d2,_=balance(case,d,None,Counter(),cfg['oracle_decimals'],desired=label)
                    g=record(case2,d2,'pending')
                    pool.append(dict(task=task,gt=g,existing=None,source_ids=case2.sources,case=case2,decision=d2))
                n+=1
                if n>=config['l5_pool_per_target']:break
            print('L5 candidate pool',task,tag,n,flush=True)
    settings=deepcopy(cfg)
    settings['sampling']['candidate_grid_px']=4
    settings['sampling']['osp_attempts_per_scene']=480
    n=0;per_source=Counter()
    logs=Counter()
    for case in osp_cases(rows,settings,rng,False):
        if per_source[case.sources[0]]>=6:continue
        d,why=measure(case,cfg['oracle_decimals'])
        if d is None:
            logs[why]+=1
            continue
        for label in 'ABC':
            case2,d2,_=balance(case,d,None,Counter(),cfg['oracle_decimals'],desired=label)
            g=record(case2,d2,'pending')
            pool.append(dict(task='L5-3',gt=g,existing=None,source_ids=case2.sources,case=case2,decision=d2))
        n+=1;per_source[case.sources[0]]+=1
        if n>=config['osp_pool']:break
    print('OSP candidates',n,dict(logs),flush=True)
    csv_out(out/'audit/external_osp_filter.csv',[dict(reason=k,count=v) for k,v in logs.items()])
    return pool


def external(config,ecfg,cfg,parent,original,out,src):
    current=read_jsonl(parent/'external_manifest.jsonl')
    pool=[];seen=set()
    for origin in (parent,original):
        for r in read_jsonl(origin/'external_manifest.jsonl'):
            if r['question_id'] in seen:continue
            seen.add(r['question_id'])
            g=read(r['gt_path'])
            if good_gt(g):
                pool.append(dict(task=r['task'],gt=g,existing=r,current=origin==parent,source_ids=r['source_ids'],path=r['gt_path']))
    for r in new_records(parent):
        if good_gt(r['gt']):
            pool.append(r)
    for r in pool:r.setdefault('current',False)
    rows=[r for r in src.values() if r['region_id']==ecfg['region'] and good_path(r['chm_path'])]
    print('Complete new source supply',len(rows),flush=True)
    rng=random.Random(config['seed'])
    pool.extend(l5_pool(config,cfg,rows,out,rng))
    selected,counts=choose(config,ecfg,pool,src)
    missing=[t for t,n in ecfg['quotas'].items() if counts[t]<n]
    basic=[t for t in missing if t[1]!='5']
    if basic:
        stage_out=out/'work/leaves'
        by_chm={str(Path(r['chm_path']).resolve()):r['source_id'] for r in rows}
        for task in basic:
            directory=stage_out/'candidate_work/round_5'/task
            if not (directory/'pool.jsonl').exists():
                build_task(ecfg,cfg,stage_out,task,5,rows,by_chm)
        pool.extend(r for r in new_records(stage_out) if good_gt(r['gt']))
        selected,counts=choose(config,ecfg,pool,src)
    templates=qa_builder.load_templates(ROOT/cfg['template']);records=[];gts=[];qa=[];oracle=[];logs=[];sequence=Counter()
    selected=sorted(selected,key=lambda r:(ecfg['task_order'].index(r['task']),not r.get('current',False),r['gt']['id']))
    for item in selected:
        t=item['task'];old_id=None
        if item.get('existing'):
            old_id=item['existing']['question_id']
            row,g,q,o,changed=clone_external(item['existing'],out,config)
            state=('modified' if changed else 'retained') if item.get('current') else 'replacement'
        else:
            sequence[t]+=1
            qid=f"{t.lower().replace('-','_')}_ext_epa54_clean_{sequence[t]:05d}"
            if 'case' in item:
                case,d=item['case'],item['decision']
                stem=question(t,record(case,d,qid),templates,cfg['seed']+sequence[t])
                result=assets(case,d,{},out/'external/items'/qid,cfg,stem,qid,display_bounds(case),variants=True)
                g,q,o=result['gt'],result['raw'],result['oracle']
                row=dict(question_id=qid,task=t,region_id=ecfg['region'],gt=g['gt'],source_ids=case.sources,
                         gt_path=str(out/'external/items'/qid/'gt.json'),candidate_sampling_protocol=g['candidate_sampling_protocol'],
                         task_rule_version=g['task_rule_version'],variant_images=result['variants'],
                         review_status='pending_human_review',validation='machine_validated')
            else:
                row,g,q,o=render(item,qid,cfg,out,templates,ecfg['region'])
            state='replacement'
            print('Rendered replacement',t,qid,flush=True)
        row.update(dataset_version=config['version'],change_status=state,parent_question_id=old_id)
        if state!='retained':row['review_status']='pending_human_review'
        records.append(row);gts.append(g);qa.append(q);oracle.append(o)
        logs.append(dict(kind='external',old_id=old_id or '',new_id=row['question_id'],task=t,status=state))
    export_external(out,records,gts,qa,oracle)
    jsonl(out/'external_change_log.jsonl',logs)
    print('External completed',len(records),flush=True)
    return records


def export_external(out,records,gts,qa,oracle):
    ext=out/'external';jsonl(out/'external_manifest.jsonl',records);jsonl(ext/'external_manifest.jsonl',records)
    task_files(ext,qa);task_files(ext,oracle,'oracle');jsonl(ext/'tool_assets/gt_index.jsonl',gts)
    for condition in CONDITIONS:
        inputs=[];requests=[]
        for row,q,o in zip(records,qa,oracle):
            if condition=='RGB-only' and row['task'].startswith('L4-'):continue
            v=o if condition=='Oracle' else q
            if condition in VARIANTS:
                v=dict(q,images={'previews':row['variant_images'][condition]})
            requests.append(allowed_request(v,'Raw' if condition in VARIANTS else condition))
            inputs.append(v)
        jsonl(ext/'requests'/f'{condition}.jsonl',requests)
        if condition not in ('Raw','Oracle'):task_files(ext,inputs,f'conditions/{condition}')


def extend_osp(config,ecfg,cfg,parent,original,out,src):
    records=read_jsonl(out/'external_manifest.jsonl')
    used=Counter(s for r in records for s in r['source_ids'])
    counts=Counter(('base',r['gt']) for r in records if r['task']=='L5-3')
    templates=qa_builder.load_templates(ROOT/cfg['template'])
    gts=[read(r['gt_path']) for r in records]
    qa=[read(Path(r['gt_path']).parent/'input.json') for r in records]
    oracle=[read(Path(r['gt_path']).parent/'oracle.json') for r in records]
    rows=[r for r in src.values() if r['region_id']==ecfg['region'] and good_path(r['chm_path']) and used[r['source_id']]<ecfg['source_cap']]
    settings=deepcopy(cfg);settings['sampling']['candidate_grid_px']=4;settings['sampling']['osp_attempts_per_scene']=480
    rng=random.Random(config['seed']+11)
    sequence=sum(r['task']=='L5-3' and '_clean_' in r['question_id'] for r in records)
    originals={token(dict(task=r['task'],gt=g,source_ids=r['source_ids'])) for r,g in zip(records,gts) if r['task']=='L5-3'}
    logs=Counter()
    for case in osp_cases(rows,settings,rng,False):
        if sum(counts.values())>=ecfg['quotas']['L5-3']:break
        if any(used[s]>=ecfg['source_cap'] for s in case.sources):continue
        d,why=measure(case,cfg['oracle_decimals']);logs[why]+=1
        if d is None:continue
        pending=min('ABC',key=lambda k:counts['base',k])
        case,d,_=balance(case,d,None,counts,cfg['oracle_decimals'],desired=pending)
        entry=dict(task='L5-3',gt=record(case,d,'pending'),source_ids=case.sources)
        tk=token(entry)
        if tk in originals:continue
        sequence+=1;qid=f'l5_3_ext_epa54_clean_{sequence:05d}'
        stem=question('L5-3',record(case,d,qid),templates,cfg['seed']+sequence)
        result=assets(case,d,{},out/'external/items'/qid,cfg,stem,qid,display_bounds(case),variants=True)
        row=dict(question_id=qid,task='L5-3',region_id=ecfg['region'],gt=d['gt'],source_ids=case.sources,
                 gt_path=str(out/'external/items'/qid/'gt.json'),candidate_sampling_protocol='original_v1',
                 task_rule_version=result['gt']['task_rule_version'],variant_images=result['variants'],
                 review_status='pending_human_review',validation='machine_validated',dataset_version=config['version'],change_status='replacement',parent_question_id=None)
        records.append(row);gts.append(result['gt']);qa.append(result['raw']);oracle.append(result['oracle'])
        used.update(case.sources);originals.add(tk);counts['base',d['gt']]+=1
        export_external(out,records,gts,qa,oracle)
        print('OSP replacement',qid,'external total',len(records),flush=True)
    csv_out(out/'audit/osp_extension_filters.csv',[dict(reason=k,count=v) for k,v in logs.items()])
    return records


def counterfactual(config,ecfg,cfg,parent,original,out,src,ext):
    originals=read_jsonl(original/'cf_triplet_manifest.jsonl')
    avoid={s for r in ext for s in r['source_ids']}
    templates=qa_builder.load_templates(ROOT/cfg['template'])
    existing=out/'cf_triplet_manifest.jsonl'
    logs=Counter();groups=read_jsonl(existing) if existing.exists() else []
    used={region:Counter() for region in ('old_region',ecfg['region'])}
    transitions=defaultdict(Counter);seen=set()
    for r in groups:
        region=r['region_id'];task=r['task'];tag=cf_tag(r)
        used[region].update(r['source_ids']);seen.add((region,task,tag,tuple(sorted(r['source_ids']))))
        ct=transitions[region,task,tag]
        ct['base',r['baseline_gt']]+=1;ct['flip',r['flip_gt']]+=1;ct['direction',r['baseline_gt']+r['flip_gt']]+=1
    source_manifest=out/'source_manifests';source_manifest.mkdir(parents=True,exist_ok=True)
    for region in ('old_region',ecfg['region']):
        rows=[r for r in src.values() if r['region_id']==region and good_path(r['chm_path'])]
        jsonl(source_manifest/f'{region}.jsonl',rows)
        for row in originals:
            if row['region_id']!=region or not good_group(row):continue
            if any(r['triplet_id']==row['triplet_id'] for r in groups):continue
            updated,changed=clone_group(row,out,config)
            updated.update(dataset_version=config['version'],change_status='modified' if changed else 'retained',
                           parent_triplet_id=row['triplet_id'],shared_external_source_ids=sorted(set(row['source_ids'])&avoid) if region!='old_region' else [])
            if changed:updated['review_status']='pending_human_review'
            groups.append(updated);used[region].update(updated['source_ids']);seen.add((region,row['task'],cf_tag(row),tuple(sorted(row['source_ids']))))
            ct=transitions[region,row['task'],cf_tag(row)]
            ct['base',row['baseline_gt']]+=1;ct['flip',row['flip_gt']]+=1;ct['direction',row['baseline_gt']+row['flip_gt']]+=1
        root=out/'counterfactual_l5'/('old_region' if region=='old_region' else 'new_region')
        rng=random.Random(config['seed']+int(region!='old_region'))
        export_cf(out,groups)
        new_index=Counter()
        for r in groups:
            if r['region_id']==region and '_clean_' in r['triplet_id']:
                new_index[r['task']]=max(new_index[r['task']],int(r['triplet_id'].rsplit('_',1)[1]))
        for task in KEYS:
            for tag,n in cfg['counterfactual'][task].items():
                current=sum(r['region_id']==region and r['task']==task and cf_tag(r)==tag for r in groups)
                need=n-current
                print('Counterfactual remaining',region,task,tag,need,flush=True)
                if need<=0:continue
                if task=='L5-3':
                    settings=deepcopy(cfg);settings['sampling']['candidate_grid_px']=4;settings['sampling']['osp_attempts_per_scene']=480
                    preferred={s for r in originals if r['region_id']==region and r['task']==task for s in r['source_ids']}
                    candidates=osp_cases(rows,settings,rng,True,preferred,avoid)
                elif region=='old_region':
                    path=ROOT/f'data/VertiCueBench/gt_l5/{task}/gt_{task.lower().replace("-","_")}.jsonl'
                    archive=read_jsonl(path);rng.shuffle(archive)
                    candidates=archive_cases(task,tag,rng,archive)
                else:
                    candidates=cases_l5(rows,cfg,task,tag,rng,True,avoid)
                attempts=0
                for case in candidates:
                    attempts+=1
                    if attempts>config['cf_attempts_per_task']:
                        logs[region,task,tag,'attempt_budget']+=1
                        break
                    logs[region,task,tag,'candidate']+=1
                    if not all(good_path(t['source']) for t in case.tiles.values()):
                        logs[region,task,tag,'missing_source']+=1;continue
                    key=(region,task,tag,tuple(sorted(case.sources)))
                    if key in seen or (task=='L5-3' and any(r['region_id']==region and r['task']==task and set(r['source_ids'])&set(case.sources) for r in groups)):
                        logs[region,task,tag,'duplicate_scene_combination']+=1;continue
                    if any(used[region][s]>=cfg['cf_source_cap'] for s in case.sources):
                        logs[region,task,tag,'source_reuse_limit']+=1;continue
                    d,why=measure(case,cfg['oracle_decimals'])
                    if d is None:
                        logs[region,task,tag,why]+=1;continue
                    edit=osp_edit(case,d,tag,cfg) if task=='L5-3' else chip_edit(case,d,cfg)
                    if edit is None:
                        logs[region,task,tag,'edit_or_matched_placebo_not_found']+=1;continue
                    case,d,edit=balance(case,d,edit,transitions[region,task,tag],cfg['oracle_decimals'])
                    new_index[task]+=1
                    qid=f"{task.lower().replace('-','_')}_cf_{region}_clean_{new_index[task]:05d}"
                    updated=triplet(case,d,edit,cfg,cfg['seed']+new_index[task],qid,templates,root,region,tag if task=='L5-3' else 'chip')
                    updated.update(dataset_version=config['version'],change_status='replacement',parent_triplet_id=None,
                                   shared_external_source_ids=sorted(set(case.sources)&avoid) if region!='old_region' else [])
                    groups.append(updated);used[region].update(case.sources);seen.add(key)
                    ct=transitions[region,task,tag]
                    ct['base',d['gt']]+=1;ct['flip',edit[0][1]['gt']]+=1;ct['direction',d['gt']+edit[0][1]['gt']]+=1
                    logs[region,task,tag,'accepted']+=1;need-=1
                    export_cf(out,groups)
                    print('Replacement CF',qid,'remaining',need,flush=True)
                    if need==0:break
    export_cf(out,groups)
    csv_out(out/'cf_generation_rejections.csv',[dict(region=r,task=t,target=k,reason=s,count=n) for (r,t,k,s),n in logs.items()])
    return groups


def export_cf(out,groups):
    jsonl(out/'cf_triplet_manifest.jsonl',groups)
    for region in ('old_region','epa54'):
        root=out/'counterfactual_l5'/('old_region' if region=='old_region' else 'new_region')
        rows=[r for r in groups if r['region_id']==region]
        jsonl(root/'cf_triplet_manifest.jsonl',rows)
        for variant in ('baseline','flip','placebo'):
            select=[r['versions'][variant] for r in rows]
            task_files(root,[v['raw'] for v in select],f'qa/{variant}')
            task_files(root,[v['oracle'] for v in select],f'oracle/{variant}')
            jsonl(root/'requests'/f'{variant}_raw.jsonl',[allowed_request(v['raw'],'Raw') for v in select])
            jsonl(root/'requests'/f'{variant}_oracle.jsonl',[allowed_request(v['oracle'],'Oracle') for v in select])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['external','cf','osp'],required=True);a=p.parse_args()
    config,ecfg,cfg,parent,original,out=setup()
    audit_before(config,parent,original,out)
    write_json(out/'config_snapshot.json',dict(ecfg,dataset_version=config['version'],parent_version=config['version'],
                                              external_parent=config['external_parent'],counterfactual_parent=config['cf_parent'],repairs=config))
    write_json(out/'config_snapshot/frozen.json',cfg)
    src=source_dict(config,cfg,parent,original)
    if a.stage=='external':
        external(config,ecfg,cfg,parent,original,out,src)
    elif a.stage=='osp':
        extend_osp(config,ecfg,cfg,parent,original,out,src)
    else:
        ext=read_jsonl(out/'external_manifest.jsonl')
        counterfactual(config,ecfg,cfg,parent,original,out,src,ext)


