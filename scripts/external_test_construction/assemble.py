"""Select against the fixed quota table, then export only selected items."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import random
import sqlite3
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from stage import (DEFAULT, ROOT, RENDER, before, gt_key, jsonl, pathify, read_jsonl, settings, source_rows, write_json)
from sources import sha
from pack import VARIANTS, allowed_request, native, paint, qa_builder, question, task_files
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "scripts/oracle_generation")]
import chm_tool
from generate_oracle import measure as measure_oracle


CONDITIONS = ('Raw','Oracle','RGB-only','image_first','separate',*VARIANTS)
LABELS = {'L1-1':'HC','L1-2':'HT','L1-3':'RHR','L1-4':'HDC','L2-1':'CT','L2-2':'TCE','L2-3':'PL','L2-4':'STC',
          'L3-1':'DSL','L3-2':'TD','L3-3':'GSD','L4-1':'RGM','L4-2':'CGM','L4-3':'CC','L5-1':'SGF','L5-2':'CMD','L5-3':'OSP'}


def target(gt):
    x=gt.get('evidence_gt',{}).get('target')
    return x.get('x','') if isinstance(x,dict) else (x or '')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def old_records(parent):
    path=parent/'review_records/reviews.sqlite3'
    excluded=set()
    if path.exists():
        with sqlite3.connect(f'{path.as_uri()}?mode=ro',uri=True) as db:
            excluded={r[0] for r in db.execute("select id from review where status='exclude'")}
    for r in before(parent):
        q=r['question_id']
        p=Path(r['gt_path'])
        g=read(p)
        assert g['id']==q and g['gt']==r['gt']
        assert set(r['source_ids'])==set(g['source_ids'])
        reason='Recommendation for exclusion of audit records' if q in excluded else ''
        if r['task']=='L5-3':
            eligible=sum(not x['hard_excluded'] for x in g['evidence_gt']['candidate_states'].values())
            if r['candidate_sampling_protocol']!='original_v1' or eligible!=1:
                reason='And old normal measurements OSP Non-conforming agreement'
        media=[p.parent/'raw.png',p.parent/'rgb.png',p.parent/'chm.png',*map(Path,r['variant_images'].values())]
        if len(r['variant_images'])!=len(VARIANTS) or not all(x.is_file() for x in media):
            reason='Images are not always in order'
        elif any(sha(p.parent/f'{k}.png')!=g['image_sha256'][tag] for k,tag in [('raw','previews'),('rgb','rgb'),('chm','chm')]):
            reason='Original input photo verification inconsistent'
        yield dict(task=r['task'],gt=g,existing=r,reason=reason,source_ids=r['source_ids'],path=str(p))


def new_records(out):
    seen=set()
    for path in sorted((out/'candidate_work').glob('round_*/*/pool.jsonl')):
        for g in read_jsonl(path):
            t=path.parent.name
            # Oracle_L2 has no STC fraction-above branch. Keep the frozen
            # request protocol and sample from its original supported statistics.
            if t=='L2-4' and g['region_stat']=='fraction_above':
                continue
            mark=json.dumps([t,{k:g[k] for k in g if k!='id'}],sort_keys=True,ensure_ascii=False)
            if mark in seen:
                continue
            seen.add(mark)
            yield dict(task=t,gt=g,existing=None,reason='',source_ids=g['source_ids'],path=str(path.parent))


def plan(cfg,parent,out,src):
    old=list(old_records(parent))
    pool=[r for r in old if not r['reason']]+list(new_records(out))
    groups=defaultdict(list); limits={}
    coverage=defaultdict(list)
    rng=random.Random(cfg['seed'])

    def cap(index,key,limit):
        groups[key].append(index);limits[key]=limit

    for i,r in enumerate(pool):
        t=r['task'];g=r['gt'];a=gt_key(g['gt'],t);y=target(g)
        cap(i,('task',t),cfg['quotas'][t])
        if t in cfg['l5_slots']:
            cap(i,('target',t,y,a),cfg['l5_slots'][t].get(y,{}).get(a,0))
        elif t in cfg['answer_slots']:
            cap(i,('answer',t,a),cfg['answer_slots'][t].get(a,0))
        elif t=='L1-3':
            ranks=a.split(',')
            assert sorted(ranks)==list('ABCD')
            if cfg['ranking_unique']:
                cap(i,('order',a),1)
            for role,point in (('first',ranks[0]),('last',ranks[-1])):
                coverage['rank',role,point].append(i)
        for s in r['source_ids']:
            cap(i,('source',s),cfg['source_cap'])
            coverage['scenario',t,s].append(i)
        for c in {src[s]['land_cover_name'] for s in r['source_ids']}:
            coverage['class',t,c].append(i)
    sz=len(pool)
    mat=lil_matrix((len(groups)+len(coverage),sz+len(coverage)))
    up=[]
    for row,(k,indices) in enumerate(groups.items()):
        mat[row,indices]=1
        up.append(limits[k])
    for slot,(k,indices) in enumerate(coverage.items()):
        row=len(groups)+slot
        mat[row,indices]=-1
        mat[row,sz+slot]=1
        up.append(0)
    cost=[-100000-(1000 if r['existing'] else 0)+rng.random()*.001 for r in pool]
    cost.extend(-3 if k[0]=='class' else -.2 if k[0]=='scenario' else -1 for k in coverage)
    result=milp(cost,integrality=np.ones(len(cost)),bounds=Bounds(0,1),
                constraints=LinearConstraint(mat.tocsr(),-np.inf,up),options={'time_limit':cfg['max_selection_seconds']})
    if result.x is None:
        raise RuntimeError(result.message)
    selected=[r for r,pick in zip(pool,result.x[:sz]) if pick>.5]
    counts=Counter(r['task'] for r in selected)
    print('selection',len(selected),sum(bool(r['existing']) for r in selected),dict(counts),flush=True)
    return selected,old,counts


def all_source_paths(gt):
    vals=gt['chm_path']
    paths=list(vals.values()) if isinstance(vals,dict) else [vals]
    for row in gt.get('evidence_gt',{}).get('per_option_paths',{}).values():
        if isinstance(row,dict) and 'chm_path' in row:
            paths.append(row['chm_path'])
    return set(map(pathify,paths))


@contextmanager
def scope(index_file, rows, questions):
    def get_record(qid):
        if qid not in rows:
            raise ValueError(f'{qid!r} does not belong to {index_file}')
        row=rows[qid]
        if not all(Path(x).is_file() for x in all_source_paths(row)):
            raise ValueError(f'One or more CHM sources missing for {qid}')
        return str(index_file),row
    def get_question(qid):
        if qid not in questions:
            raise ValueError(f'{qid!r} does not belong to {index_file}')
        return questions[qid]
    with patch.object(chm_tool,'_get_record',get_record),patch.object(chm_tool,'_question_text_for_id',get_question):
        yield


def render(r,qid,base_cfg,out,templates,region):
    t=r['task']
    raw_gt=gt_key(r['gt']['gt'],t)
    gt=dict(r['gt'],id=qid,task=t,gt=raw_gt,task_rule_version='original_v1',candidate_sampling_protocol='original_v1',
            review_status='pending_human_review',parameter_sha256=base_cfg['parameters_sha256'])
    for k in ('chm_path','naip_path'):
        x=gt[k]
        gt[k]={j:pathify(z) for j,z in x.items()} if isinstance(x,dict) else pathify(x)
    gt['measurement_spec']=dict(protocol='inherit_v1',height_unit='m',statistic='original task measurements',
                                oracle_module='get_chm_depth_tools',display_precision='native tool values')
    folder=out/'external/items'/qid
    folder.mkdir(parents=True,exist_ok=True)
    work=Path(r['path']); prefix=r['gt']['id']
    args=read(work/f'{prefix}.render.json')
    with np.load(work/f'{prefix}.npz',allow_pickle=False) as arrays:
        args.update({k:arrays[k] for k in arrays.files})
    for k in ('chm_path','naip_path'):
        if k in args:
            args[k]=Path(pathify(args[k]))
    function=getattr(mod:=importlib.import_module('gt_l'+t[1]+'_build'),RENDER[t])
    canonical=folder/'raw.png'
    def draw(path,including_split=False,**kwargs):
        given=dict(args,out_path=path)|kwargs
        if including_split:
            given.update(multi_rgb_path=folder/'rgb.png',multi_chm_path=folder/'chm.png')
        if t.startswith('L1-'):
            given['normalize_to_preview_size']=False
        with native(mod):
            return function(**given)
    ticks,bounds=paint(lambda:draw(canonical,True),canonical)
    variants={}
    for name,(style,mode) in VARIANTS.items():
        path=folder/f'{name}.png'
        paint(lambda:draw(path,cmap=style,colorbar_mode=mode,fixed_ticks=ticks if style=='terrain' else None),path,bounds)
        variants[name]=str(path)
    gt['image_sha256']={key:sha(folder/f'{file}.png') for key,file in [('previews','raw'),('rgb','rgb'),('chm','chm')]}
    with Image.open(canonical) as im:
        gt['render_sizes']={'previews':list(im.size)}
    raw=dict(question_id=qid,task=t,question=question(t,r['gt'],templates,base_cfg['seed']),gt=raw_gt,
             image_size=gt['image_size'],anchor={k:gt.get(k) for k in ('roi','roi_size','query_box','chm_boxes')},
             images={'previews':str(canonical)},multi_image={k:str(folder/f'{k}.png') for k in ('rgb','chm')})
    oracle=measure_oracle(raw,gt)
    for key,record in [('gt',gt),('input',raw),('oracle',oracle)]:
        write_json(folder/f'{key}.json',record)
    row=dict(question_id=qid,region_id=region,task=t,gt=raw_gt,source_ids=r['source_ids'],gt_path=str(folder/'gt.json'),
             candidate_sampling_protocol='original_v1',task_rule_version='original_v1',variant_images=variants,
             review_status='pending_human_review',validation='machine_validated')
    return row,gt,raw,oracle


def pack(cfg,base_cfg,out,parent,selected):
    write_json(out/'config_snapshot.json',cfg)
    templates=qa_builder.load_templates(ROOT/base_cfg['template'])
    selected=sorted(selected,key=lambda r:(cfg['task_order'].index(r['task']),not bool(r['existing']),
                                          r['existing']['question_id'] if r['existing'] else r['path']+r['gt']['id']))
    seq=Counter(); records=[];gt=[];qa=[];oracle=[]
    requests=defaultdict(list)
    evaluator_inputs=defaultdict(list)
    for r in selected:
        if r['existing']:
            row=dict(r['existing']); g=r['gt']; d=Path(row['gt_path']).parent
            q=read(d/'input.json'); o=read(d/'oracle.json')
            status='retained';old_id=q['question_id']
        else:
            t=r['task'];seq[t]+=1
            qid=f"{t.lower().replace('-','_')}_ext_{cfg['region']}_v2_{seq[t]:05d}"
            row,g,q,o=render(r,qid,base_cfg,out,templates,cfg['region'])
            status='added';old_id=None
            print('packed',qid,flush=True)
        row.update(dataset_version=cfg['dataset_version'],change_status=status,parent_question_id=old_id)
        records.append(row);gt.append(g);qa.append(q);oracle.append(o)
        for k in CONDITIONS:
            if k=='RGB-only' and q['task'].startswith('L4-'):
                continue
            if k in VARIANTS:
                v=dict(q,images={'previews':row['variant_images'][k]})
                item=allowed_request(v,'Raw')
            else:
                v=o if k=='Oracle' else q
                item=allowed_request(v,k)
            requests[k].append(item)
            if k not in ('Raw','Oracle'):
                evaluator_inputs[k].append(v)
    ext=out/'external'
    task_files(ext,qa);task_files(ext,oracle,'oracle')
    jsonl(ext/'tool_assets/gt_index.jsonl',gt)
    jsonl(out/'external_manifest.jsonl',records)
    for k,rows in requests.items():
        jsonl(ext/'requests'/f'{k}.jsonl',rows)
    for k,rows in evaluator_inputs.items():
        task_files(ext,rows,f'conditions/{k}')
    jsonl(ext/'external_manifest.jsonl',records)
    return records


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=DEFAULT)
    ap.add_argument('--pack',action='store_true')
    a=ap.parse_args()
    cfg,base,parent,out=settings(a.config)
    src={r['source_id']:r for r in source_rows(cfg,base,parent)}
    selected,old,counts=plan(cfg,parent,out,src)
    if a.pack:
        missing = {task: count-counts[task] for task,count in cfg['quotas'].items() if counts[task]<count}
        if missing:
            raise ValueError(f"Unfilled external quotas: {missing}. Generate another candidate round with stage.py.")
        pack(cfg,base,out,parent,selected)
