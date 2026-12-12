"""Representative same-source external QA using the original task builders."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import importlib
from itertools import cycle
from pathlib import Path
import random
from unittest.mock import patch

from PIL import Image

from l5 import BUILD, CFG, KEYS, RANGE, ROOT, RULES, Case, balance, display_bounds, hist, measure, open_tile, sgf_interval, shown_interval
from pack import VARIANTS, allowed_request, assets, native, paint, qa_builder, question, record, spec_for, task_files
from sources import csv_out, jsonl, read_jsonl, sha, write_json
import chm_tool

LEAF={'L1-1':('gt_l1_build','build_l1_1','render_preview'),
      'L2-3':('gt_l2_build','build_l2_3','render_preview_l2_quadrant'),
      'L3-2':('gt_l3_build','build_l3_2','render_preview_l3_no_roi'),
      'L4-1':('gt_l4_build','build_l4_1','render_preview_l4_1')}
LABELS={**dict.fromkeys(('L1-1','L2-3','L4-1'),'ABCD'),'L3-2':'ABC',**KEYS}


@lru_cache(maxsize=80)
def tile(chm,naip):
    return open_tile(chm,naip)


@lru_cache(maxsize=8192)
def feature(chm,naip,lc):
    t=tile(chm,naip)
    if t['nir'] is None or t['chm'].shape!=(256,256):
        return None
    h=BUILD.compute_mean_h_for_land_cover(t['chm'],t['rgb'],t['nir'],t['g'],t['valid'],lc,RULES.mean_configs['L5-1'])
    return None if h is None else (float(h),hist(t))


def open_row(r):
    return tile(r['chm_path'],r['naip_path'])


def cases_l5(rows,cfg,task,target,rng,require_two=False,avoid=(),logs=None):
    kinds=set(RANGE) if task=='L5-1' else {'forest','shrubland'}
    feats=[]
    blocked=set(avoid)
    if logs is None:
        logs=Counter()
    for r in rows:
        lc=r['land_cover_name']
        if lc not in kinds:
            continue
        if require_two and task=='L5-2' and lc!='forest':
            continue
        logs[task,target,'source_read']+=1
        hp=feature(r['chm_path'],r['naip_path'],lc)
        if hp is None:
            logs[task,target,'source_mask_quality']+=1
            continue
        h,f=hp
        if task=='L5-1':
            lo,hi=shown_interval(target)
            s=RULES.sgf_option(lc,h,target,RANGE)
            if s['cond_geo']!=(lo<=h<=hi):
                logs[task,target,'source_display_mismatch']+=1
                continue
        else:
            s=RULES.cmd_classify(lc,h)
            if s is None:
                logs[task,target,'source_cmd_transition_or_type']+=1
                continue
        feats.append((r,h,f,s))
    if task=='L5-1':
        a,b=sgf_interval(target);d=CFG['L5_1']['delta_in']
        pos=[x for x in feats if x[3]['ok'] and a+d<=x[1]<=b-d]
        neg=[x for x in feats if x[3]['cond_sem'] and not x[3]['cond_geo']]
        rest=[x for x in feats if not x[3]['ok']]
    else:
        pos=[x for x in feats if x[3]['type']==target]
        neg=[x for x in feats if x[3]['type']!=target]
        rest=[]
    logs[task,target,'eligible_positive_source']+=len(pos)
    if not pos or not neg or (task=='L5-1' and len(rest)<3):
        return
    seen=set();n=cfg['sampling']['max_combinations_per_target']
    for skip_shared in ((True,False) if blocked else (False,)):
        def ok(x): return not skip_shared or x[0]['source_id'] not in blocked
        pp=[x for x in pos if ok(x)];nn=[x for x in neg if ok(x)];rr=[x for x in rest if ok(x)]
        if not pp or not nn or (task=='L5-1' and len(rr)<3):
            continue
        rng.shuffle(pp)
        for i,p in zip(range(n),cycle(pp)):
            y=rng.choice(nn)
            selected=[p,y]
            if task=='L5-1':
                others=[x for x in rr if x[0]['source_id']!=y[0]['source_id']]
                if len(others)<2:
                    continue
                selected+=rng.sample(others,2)
                sim=CFG['L5_1']['S_rgb']
                if not any(BUILD.cosine_sim(p[2],x[2])>=sim for x in selected[1:]):
                    logs[task,target,'pair_rgb_similarity']+=1
                    continue
                if require_two and not any(BUILD.cosine_sim(y[2],x[2])>=sim for x in selected if x is not y):
                    logs[task,target,'flip_rgb_similarity']+=1
                    continue
            elif BUILD.cosine_sim(p[2],y[2])<CFG['L5_3']['S_rgb_pair']:
                logs[task,target,'pair_rgb_similarity']+=1
                continue
            token=tuple(sorted(x[0]['source_id'] for x in selected))
            if token in seen:
                continue
            seen.add(token)
            rng.shuffle(selected)
            yield Case(task,target,{k:open_row(x[0]) for k,x in zip(KEYS[task],selected)},
                       {k:x[0]['land_cover_name'] for k,x in zip(KEYS[task],selected)})


def leaf_render(task,module,source,gt,x,path,style='terrain',mode='normal',ticks=None,multi=False):
    chm,naip=map(Path,(source['chm_path'],source['naip_path']))
    fn=getattr(module,LEAF[task][2]);opt=dict(cmap=style,colorbar_mode=mode,fixed_ticks=ticks)
    if multi:
        opt.update(multi_rgb_path=path.with_name('rgb.png'),multi_chm_path=path.with_name('chm.png'))
    with native(module):
        if task=='L1-1':
            return fn(chm,naip,x['rgb'],x['chm'],gt['roi'],path,normalize_to_preview_size=False,**opt)
        if task=='L2-3':
            return fn(chm,naip,x['rgb'],x['chm'],gt['roi'],path,**opt)
        if task=='L3-2':
            return fn(chm,naip,x['rgb'],x['chm'],path,**opt)
        return fn(x['rgb'],x['chm'],gt['roi'],gt['query_box'],path,**opt)


def leaf_assets(task,module,source,gt,root,qid,cfg,templates,seed):
    root.mkdir(parents=True,exist_ok=False)
    x=open_row(source)
    gt=dict(gt,id=qid,source_ids=[source['source_id']],task=task,chm_path=source['chm_path'],naip_path=source['naip_path'],
            land_cover=source['land_cover_name'],review_status='pending_human_review',checks='machine_validated',
            task_rule_version='original_v1',candidate_sampling_protocol='original_v1',measurement_spec=spec_for(task),
            parameter_sha256=cfg['parameters_sha256'])
    path=root/'raw.png'; ticks,extent=paint(lambda:leaf_render(task,module,source,gt,x,path,multi=True),path)
    variants={}
    for name,(style,mode) in VARIANTS.items():
        dst=root/f'{name}.png'
        paint(lambda:leaf_render(task,module,source,gt,x,dst,style,mode,ticks if style=='terrain' else None),dst,extent)
        variants[name]=str(dst)
    with Image.open(path) as f:
        size=f.size
    for v in variants.values():
        with Image.open(v) as f:
            assert f.size==size
    raw=dict(question_id=qid,task=task,question=question(task,gt,templates,seed),gt=gt['gt'],
             image_size=gt['image_size'],anchor={'roi':gt.get('roi'),'roi_size':gt.get('roi_size')},
             images={'previews':str(path)},multi_image={'rgb':str(root/'rgb.png'),'chm':str(root/'chm.png')})
    oracle_module=importlib.import_module(f'Oracle_L{task[1]}')
    with patch.object(chm_tool,'_get_record',return_value=(str(root/'gt.json'),gt)):
        facts=oracle_module.build_oracle_chm(raw)
    prompt=oracle_module.format_oracle_prompt(facts)
    oracle=dict(raw,oracle_chm=facts,oracle_prompt=prompt)
    gt.update(render_sizes=dict(previews=list(size)),image_sha256=dict(previews=sha(path),rgb=sha(root/'rgb.png'),chm=sha(root/'chm.png')),
              asset_sha256={'only':{'chm':sha(gt['chm_path']),'naip':sha(gt['naip_path'])}})
    write_json(root/'gt.json',gt);write_json(root/'input.json',raw);write_json(root/'oracle.json',oracle)
    return dict(gt=gt,raw=raw,oracle=oracle,variants=variants,directory=str(root))


def leaf_candidates(task,rows,cfg,rng,root,staging_count=48):
    module_name,func,_=LEAF[task];mod=importlib.import_module(module_name)
    by=defaultdict(list)
    for a in rows:
        by[a['land_cover_name']].append(a)
    n=cfg['sampling']['leaf_pool_per_class']
    pool=[]
    for a in by.values():
        rng.shuffle(a);pool.extend(a[:n])
    if not pool:
        return mod,[]
    rng.shuffle(pool)
    stage=root/'generation_work'/task
    # Write only candidate GT in this staging pass. Final assets are rendered after selection.
    with patch.object(mod,LEAF[task][2],lambda *a,**kw:None):
        getattr(mod,func)([(Path(x['chm_path']),Path(x['naip_path'])) for x in pool],ROOT,stage,staging_count,cfg['seed'],False)
    code=task.lower().replace('-','_');gp=stage/f'gt_{code}.jsonl'
    by_path={Path(a['chm_path']).name:a for a in pool}
    return mod,[(by_path[Path(r['chm_path']).name],r) for r in read_jsonl(gp)] if gp.is_file() else []


def external_dataset(root,cfg,region,rows,pilot=False):
    from run import osp_cases
    root.mkdir(parents=True,exist_ok=False)
    templates=qa_builder.load_templates(ROOT/cfg['template'])
    rng=random.Random(cfg['seed']);digits=cfg['oracle_decimals'];used=Counter();accepted=[];logs=Counter();composition=[]
    raw=[];oracle=[];gt_rows=[];requests=defaultdict(list)

    def accept(task,out):
        q=out['raw'];g=out['gt'];x=out['oracle'];d=Path(out['directory'])
        used.update(g['source_ids']);raw.append(q);oracle.append(x);gt_rows.append(g)
        accepted.append(dict(question_id=q['question_id'],task=task,region_id=region,gt=q['gt'],source_ids=g['source_ids'],gt_path=str(d/'gt.json'),
                         candidate_sampling_protocol=g.get('candidate_sampling_protocol','original_v1'),task_rule_version=g['task_rule_version'],
                         variant_images=out['variants'],review_status=g['review_status'],validation='machine_validated'))
        for condition in ('Raw','Oracle','image_first','separate','RGB-only'):
            if condition=='RGB-only' and task=='L4-1':
                continue
            requests[condition].append(allowed_request(x if condition=='Oracle' else q,condition))
        for name,path in out['variants'].items():
            requests[name].append(allowed_request(dict(q,images={'previews':path}),'Raw'))
        for key,metrics in (g.get('evidence_gt') or {}).get('per_option',{}).items():
            composition.append(dict(question_id=q['question_id'],task=task,candidate=key,**metrics))

    def id_for(task):
        n=1+sum(r['task']==task for r in accepted)
        return f'{task.lower().replace("-","_")}_ext_{region}_{n:05d}'

    for task in LEAF:
        left=Counter({k:1 if pilot else cfg['external'][task]//len(LABELS[task]) for k in LABELS[task]})
        byclass=Counter()
        mod,candidates=leaf_candidates(task,[a for a in rows if used[a['source_id']]<cfg['external_source_cap']],cfg,rng,root)
        logs[task,'all','generated_by_legacy_builder']=len(candidates)
        while any(left.values()):
            feasible=[(a,r) for a,r in candidates if left[r['gt']]>0 and used[a['source_id']]<cfg['external_source_cap']]
            if not feasible:
                break
            a,g=min(feasible,key=lambda pair:(byclass[pair[0]['land_cover_name']],used[pair[0]['source_id']]))
            candidates.remove((a,g));qid=id_for(task)
            out=leaf_assets(task,mod,a,g,root/'items'/qid,qid,cfg,templates,cfg['seed']+len(accepted))
            accept(task,out);left[g['gt']]-=1;byclass[a['land_cover_name']]+=1
        print(region,task,'accepted',sum(x['task']==task for x in accepted),flush=True)

    for task,targets in [('L5-1',cfg['external_sgf']),('L5-2',cfg['external_cmd'])]:
        for target,total in targets.items():
            limit=1 if pilot else total
            counts=Counter()
            candidates=cases_l5(rows,cfg,task,target,rng,logs=logs)
            for case in candidates:
                logs[task,target,'candidate']+=1
                if any(used[s]>=cfg['external_source_cap'] for s in case.sources):
                    logs[task,target,'source_reuse_limit']+=1
                    continue
                base,reason=measure(case,digits)
                if not base:
                    logs[task,target,reason]+=1
                    continue
                qid=id_for(task)
                case,base,_=balance(case,base,None,counts,digits,desired=min(KEYS[task],key=lambda k:counts['base',k]))
                stem=question(task,record(case,base,qid),templates,cfg['seed']+len(accepted))
                out=assets(case,base,{},root/'items'/qid,cfg,stem,qid,display_bounds(case),variants=True)
                accept(task,out);counts['base',base['gt']]+=1;logs[task,target,'accepted']+=1
                if logs[task,target,'accepted']>=limit:
                    break
            print(region,task,target,'accepted',logs[task,target,'accepted'],flush=True)

    task='L5-3';counts=Counter();one=1 if pilot else cfg['external'][task];single=set()
    for case in osp_cases(rows,cfg,rng,False):
        if logs[task,'osp','accepted']>=one:
            break
        if any(used[s]>=cfg['external_source_cap'] or s in single for s in case.sources):
            continue
        logs[task,'osp','candidate']+=1
        g,reason=measure(case,digits)
        if not g:
            logs[task,'osp',reason]+=1
            continue
        case,g,_=balance(case,g,None,counts,digits,desired=min('ABC',key=lambda k:counts['base',k]))
        qid=id_for(task);stem=question(task,record(case,g,qid),templates,cfg['seed']+len(accepted))
        out=assets(case,g,{},root/'items'/qid,cfg,stem,qid,display_bounds(case),variants=True)
        accept(task,out);counts['base',g['gt']]+=1;single.update(case.sources);logs[task,'osp','accepted']+=1
    task_files(root,raw);task_files(root,oracle,'oracle');jsonl(root/'tool_assets'/'gt_index.jsonl',gt_rows)
    for k,qs in requests.items():
        jsonl(root/'requests'/f'{k}.jsonl',qs)
    jsonl(root/'external_manifest.jsonl',accepted)
    csv_out(root/'candidate_composition.csv',composition)
    csv_out(root/'class_task_yield.csv',[dict(task=t,target=k,stage=s,count=n) for (t,k,s),n in sorted(logs.items())])
    print(region,'external',len(accepted),flush=True)
    return accepted
