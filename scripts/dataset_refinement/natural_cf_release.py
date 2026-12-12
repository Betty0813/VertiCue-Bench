"""Release natural numeric L5 edits separately from the unchanged external set."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import itertools
import json
from pathlib import Path
import random
import shutil
from unittest.mock import patch

from repair_support import (ROOT,read,read_jsonl,write_json,jsonl,csv_out,sha,good_path,
                            clone_group,cf_tag,walk)
from natural_support_pilot import PARAMS,load_case as chip_case,edit as chip_edit
from natural_osp_pilot import load_case as osp_case,edit as osp_edit,SUPPORT_PARAMS
import run as legacy_run
from run import triplet,archive_cases,osp_cases
from external import cases_l5
from l5 import KEYS,measure,balance
from pack import qa_builder
from build import export_cf

CONFIG=ROOT/'configs/counterfactual_natural_v5.yaml'


def setup():
    config=read(CONFIG);base=ROOT/'outputs/dataset_builds'
    parent=base/config['parent_version'];out=base/config['version']
    cfg=read(parent/'config_snapshot/frozen.json')
    return config,cfg,parent,out


def approved(config):
    result={}
    for folder in config['approved_prototype_roots']:
        for row in read_jsonl(ROOT/'outputs/dataset_builds'/folder/'cf_triplet_manifest.jsonl'):
            result[row['original_triplet_id']]=row
    assert set(config['review_triplets'])==set(result)
    return result


def natural_edit(case,base,cfg,config,old=None,prototype=None):
    if case.task=='L5-3':
        revised,stats=osp_edit(case,base,cf_tag(old) if old else case.edit_mode,cfg)
        return revised,dict(SUPPORT_PARAMS,roi_boundary_fade_px=cfg['edit']['feather_px'])
    params=dict(PARAMS,buffer_px=config['support_default_buffer_px'])
    if prototype:params.update(prototype['support_params'])
    revised,_=chip_edit(case,base,cfg,old.get('flip_gt') if old else None,params)
    return revised,params


def initialise(config,cfg,parent,out):
    out.mkdir(parents=True,exist_ok=True)
    snapshot=out/'audit/parent_files_before.json'
    if not snapshot.exists():
        files=[parent/'external_manifest.jsonl',parent/'cf_triplet_manifest.jsonl',
               parent/'evaluation_plan.yaml',parent/'review_records/review_sample.json']
        files.extend(Path(v['gt_path']) for r in read_jsonl(parent/'cf_triplet_manifest.jsonl') for v in r['versions'].values())
        write_json(snapshot,{str(p):sha(p) for p in files})
    write_json(out/'config_snapshot.json',config)
    write_json(out/'config_snapshot/frozen.json',cfg)
    (out/'source_manifests').mkdir(exist_ok=True)
    for p in (parent/'source_manifests').glob('*.jsonl'):
        destination=out/'source_manifests'/p.name
        if not destination.exists():shutil.copy2(p,destination)


def eligibility(config,cfg,parent,out):
    path=out/'audit/current_eligibility.jsonl'
    finished=read_jsonl(path) if path.exists() else []
    known={r['id'] for r in finished};prototypes=approved(config)
    for old in read_jsonl(parent/'cf_triplet_manifest.jsonl'):
        qid=old['triplet_id']
        if qid in known:continue
        case=osp_case(old,parent) if old['task']=='L5-3' else chip_case(old)
        base,reason=measure(case,cfg['oracle_decimals'])
        assert base and base['gt']==old['baseline_gt'],(qid,reason)
        revised,params=natural_edit(case,base,cfg,config,old,prototypes.get(qid))
        entry=dict(id=qid,region=old['region_id'],task=old['task'],target=cf_tag(old),
                   success=revised is not None,support_params=params,
                   reason='ok' if revised else 'natural_edit_or_matched_placebo_not_found')
        if revised:entry.update(baseline_gt=base['gt'],flip_gt=revised[0][1]['gt'],placebo_gt=revised[1][1]['gt'])
        finished.append(entry);jsonl(path,finished)
        print('Eligibility',len(finished),qid,entry['success'],flush=True)
    csv_out(out/'current_eligibility.csv',finished)
    print('Eligibility summary',dict(Counter((r['region'],r['task'],r['success']) for r in finished)),flush=True)
    return finished


def output_root(out,region):
    return out/'counterfactual_l5'/('old_region' if region=='old_region' else 'new_region')


def save_triplet(case,base,revised,cfg,config,out,region,mode,qid,params,old=None):
    templates=qa_builder.load_templates(ROOT/cfg['template'])
    args=(case,base,revised,cfg,config['seed'],qid,templates,output_root(out,region),region,mode)
    if old:
        stem=old['versions']['baseline']['raw']['question']
        with patch.object(legacy_run,'question',lambda *args:stem):row=triplet(*args)
    else:row=triplet(*args)
    row.update(dataset_version=config['version'],parent_triplet_id=old['triplet_id'] if old else None,
               change_status='modified' if old else 'replacement',support_method=params['method'],support_params=params,
               review_status='pending_human_review')
    return row


def clone_prototype(old,prototype,config,out):
    # Assets remain byte-for-byte identical to the six author-approved examples.
    row=deepcopy(prototype);old_id=row['triplet_id'];new_id=old['triplet_id']
    row['triplet_id']=new_id
    for variant,v in row['versions'].items():
        qid=new_id+'_'+variant
        v['question_id']=qid;v['raw']['question_id']=qid;v['oracle']['question_id']=qid
    row,_=clone_group(row,out,{})
    for variant,v in row['versions'].items():
        folder=Path(v['gt_path']).parent
        gt=read(v['gt_path']);gt['id']=v['question_id']
        write_json(folder/'gt.json',gt)
        write_json(folder/'input.json',v['raw']);write_json(folder/'oracle.json',v['oracle'])
    row.update(dataset_version=config['version'],parent_triplet_id=new_id,change_status='modified',
               approved_prototype_id=old_id,role='formal_counterfactual',review_status='pending_human_review')
    return row


def build_existing(config,cfg,parent,out,elig):
    manifest=out/'cf_triplet_manifest.jsonl';groups=read_jsonl(manifest) if manifest.exists() else []
    ids={r['triplet_id'] for r in groups};prototypes=approved(config)
    feasible={r['id'] for r in elig if r['success']}
    for old in read_jsonl(parent/'cf_triplet_manifest.jsonl'):
        qid=old['triplet_id']
        if qid in ids or qid not in feasible:continue
        if qid in prototypes:row=clone_prototype(old,prototypes[qid],config,out)
        else:
            case=osp_case(old,parent) if old['task']=='L5-3' else chip_case(old)
            base,why=measure(case,cfg['oracle_decimals'])
            revised,params=natural_edit(case,base,cfg,config,old)
            assert revised is not None,(qid,why)
            row=save_triplet(case,base,revised,cfg,config,out,old['region_id'],old['edit_mode'],qid,params,old)
        groups.append(row);ids.add(qid);export_cf(out,groups)
        print('Updated existing',len(groups),qid,flush=True)
    return groups


def identity(case,region,tag):
    return region,case.task,tag,tuple(case.sources)


def candidate_sources(config,parent,region,rng,groups):
    raw=read_jsonl(parent/'source_manifests'/f'{region}.jsonl')
    extra=ROOT/'outputs/dataset_builds'/config['version']/'audit'/f'additional_allowed_{region}_sources.jsonl'
    if extra.exists():
        indexed={r['source_id']:r for r in raw}
        indexed.update({r['source_id']:r for r in read_jsonl(extra)})
        raw=list(indexed.values())
    preferred={s for r in read_jsonl(parent/'cf_triplet_manifest.jsonl') if r['region_id']==region for s in r['source_ids']}
    by=defaultdict(list)
    for r in raw:by[r['land_cover_name']].append(r)
    selected=[]
    for values in by.values():
        rng.shuffle(values);values.sort(key=lambda r:r['source_id'] not in preferred)
        selected.extend(values[:config['replacement_sources_per_class']])
    selected=[r for r in selected if good_path(r['chm_path'])]
    jsonl(ROOT/'outputs/dataset_builds'/config['version']/'audit'/f'replacement_source_pool_{region}.jsonl',selected)
    return selected


def fill_missing(config,cfg,parent,out,groups,sampling_round=0):
    previous_log=out/'generation_rejections.csv'
    if previous_log.exists():
        number=1+len(list((out/'audit').glob('generation_rejections_run_*.csv')))
        shutil.copy2(previous_log,out/'audit'/f'generation_rejections_run_{number:03d}.csv')
    logs=Counter();used={r:Counter() for r in ('old_region','epa54')};seen=set();osp_used=defaultdict(set)
    transitions=defaultdict(Counter)
    def register(row):
        region=row['region_id'];task=row['task'];tag=cf_tag(row)
        used[region].update(row['source_ids']);seen.add((region,task,tag,tuple(sorted(row['source_ids']))))
        if task=='L5-3':osp_used[region].update(row['source_ids'])
        transitions[region,task,tag].update({('base',row['baseline_gt']):1,('flip',row['flip_gt']):1,
                                           ('direction',row['baseline_gt']+row['flip_gt']):1})
    for row in groups:register(row)
    ext_sources={s for r in read_jsonl(parent/'external_manifest.jsonl') for s in r['source_ids']}
    for region in ('old_region','epa54'):
        sampling_seed=config['seed']+int(region!='old_region')+sampling_round*config['sampling_round_seed_stride']
        rng=random.Random(sampling_seed)
        rows=candidate_sources(config,parent,region,rng,groups)
        for task,targets in cfg['counterfactual'].items():
            for tag,quota in targets.items():
                current=sum(r['region_id']==region and r['task']==task and cf_tag(r)==tag for r in groups)
                need=quota-current
                if need<=0:continue
                print('Natural replacement need',region,task,tag,need,flush=True)
                if task=='L5-3':
                    settings=deepcopy(cfg);settings['sampling']['candidate_grid_px']=4
                    settings['sampling']['osp_attempts_per_scene']=480
                    eligible_rows=[r for r in rows if r['source_id'] not in osp_used[region]
                                   and used[region][r['source_id']]<config['source_cap']]
                    fresh={r['source_id'] for r in eligible_rows if r.get('acquisition')=='bounded_same_region_optical_partner'}
                    stream=osp_cases(eligible_rows,settings,rng,True,preferred=fresh,avoid=ext_sources if region!='old_region' else ())
                    candidates=(case for case in stream if not osp_used[region].intersection(case.sources))
                else:
                    generated=cases_l5(rows,cfg,task,tag,rng,True,ext_sources if region!='old_region' else ())
                    if region=='old_region':
                        archive=read_jsonl(ROOT/f'data/VertiCueBench/gt_l5/{task}/gt_{task.lower().replace("-","_")}.jsonl')
                        rng.shuffle(archive)
                        candidates=itertools.chain(archive_cases(task,tag,rng,archive),generated)
                    else:candidates=generated
                for attempt,case in enumerate(candidates,1):
                    if attempt>config['max_attempts_per_target']:
                        logs[region,task,tag,'attempt_budget']+=1;break
                    logs[region,task,tag,'candidate']+=1
                    key=identity(case,region,tag)
                    if key in seen or task=='L5-3' and config['require_unique_osp_source'] and osp_used[region].intersection(case.sources):
                        logs[region,task,tag,'duplicate_source_combination']+=1;continue
                    if any(used[region][s]>=config['source_cap'] for s in case.sources):
                        logs[region,task,tag,'source_reuse_cap']+=1;continue
                    if not all(good_path(t['source']) for t in case.tiles.values()):
                        logs[region,task,tag,'missing_chm']+=1;continue
                    base,why=measure(case,cfg['oracle_decimals'])
                    if not base:
                        logs[region,task,tag,why]+=1;continue
                    if task=='L5-3':case.edit_mode=tag
                    revised,params=natural_edit(case,base,cfg,config)
                    if revised is None:
                        logs[region,task,tag,'natural_edit_or_matching_failed']+=1;continue
                    case,base,revised=balance(case,base,revised,transitions[region,task,tag],cfg['oracle_decimals'])
                    seq=1+sum(r['region_id']==region and r['task']==task and '_natural_' in r['triplet_id'] for r in groups)
                    qid=f"{task.lower().replace('-','_')}_cf_{region}_natural_{seq:05d}"
                    row=save_triplet(case,base,revised,cfg,config,out,region,tag if task=='L5-3' else 'vegetation_patch',qid,params)
                    row.update(sampling_round=sampling_round,sampling_seed=sampling_seed)
                    groups.append(row);register(row);export_cf(out,groups);need-=1
                    print('Natural replacement accepted',qid,'remaining',need,'attempts',attempt,flush=True)
                    if need<=0:break
                logs[region,task,tag,'unfilled']=need
                csv_out(out/'generation_rejections.csv',[dict(region=r,task=t,target=g,reason=w,count=n) for (r,t,g,w),n in logs.items()])
    return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['plan','build'],required=True)
    parser.add_argument('--sampling-round',type=int,default=0)
    args=parser.parse_args();config,cfg,parent,out=setup()
    assert 0<=args.sampling_round<config['max_sampling_rounds']
    initialise(config,cfg,parent,out)
    plan=eligibility(config,cfg,parent,out)
    if args.phase=='build':
        groups=build_existing(config,cfg,parent,out,plan)
        groups=fill_missing(config,cfg,parent,out,groups,args.sampling_round)
        actual=Counter((r['region_id'],r['task'],cf_tag(r)) for r in groups)
        gaps=[dict(region=region,task=task,target=tag,missing=n-actual[region,task,tag])
              for region in ('old_region','epa54') for task,tags in cfg['counterfactual'].items()
              for tag,n in tags.items() if actual[region,task,tag]!=n]
        write_json(out/'audit/build_status.json',dict(groups=len(groups),gaps=gaps,complete=not gaps))
        print('Natural CF complete' if not gaps else 'Natural CF checkpoint with gaps',len(groups),dict(actual),flush=True)


if __name__=='__main__':main()
