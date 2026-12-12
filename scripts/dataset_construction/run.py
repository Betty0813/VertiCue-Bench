"""Build the two isolated ISPRS revision datasets without invoking model evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import random
import sys


from l5 import (BUILD, KEYS, ROOT, Case, balance, display_bounds, measure,
                natural_chip_edit, natural_osp_edit, old_case, open_tile, osp_centers)
from pack import allowed_request, assets, qa_builder, question, record, spec_for, task_files
from sources import csv_out, jsonl, options, read_jsonl, sha, write_json


def old_manifest(cfg):
    data=ROOT/cfg['data_root']
    result=[]
    with (ROOT/cfg['old_source_index']).open() as f:
        for r in csv.DictReader(f):
            a=BUILD.resolve_chm_path(data,r['chm']);b=BUILD.resolve_naip_path(data,r['naip'])
            if a is not None and b is not None:
                result.append(dict(r,source_id=Path(r['chm']).stem,land_cover_name=BUILD.lc_code_to_name(int(r['land_cover'])),
                                   chm_path=str(a),naip_path=str(b),region_id='old_region'))
    return result


def osp_cases(rows,cfg,rng,competitive,preferred=(),avoid=()):
    ordered=list(rows);rng.shuffle(ordered)
    preference=set(preferred)
    shared=set(avoid)
    ordered.sort(key=lambda x:(x['source_id'] in shared,x['source_id'] not in preference,
                               x['land_cover_name'] not in ('water','wetland')))
    for item in ordered[:cfg['sampling']['max_osp_scenes']]:
        tile=open_tile(Path(item['chm_path']),Path(item['naip_path']))
        if tile['nir'] is None or tile['chm'].shape!=(256,256):
            continue
        for centers in osp_centers(tile,rng,competitive,cfg):
            yield Case('L5-3','open_and_sheltered',{'only':tile},{'only':item['land_cover_name']},centers,competitive=competitive)


def archive_cases(task,target,rng,rows):
    for r in rows:
        ev=r['evidence_gt'];cats=ev['per_option']
        if task=='L5-1':
            if ev['target']['x']!=target or sum(p['lc']==target for p in cats.values())<2:
                continue
        elif ev['target']!=target or any(p['land_cover']!='forest' for p in cats.values()):
            continue
        yield old_case(task,r)


def triplet(case,base,edit,options,seed,qid,templates,root,region,mode):
    bounds=display_bounds(case)
    stem=question(case.task,record(case,base,qid),templates,seed)
    by_variant=[]
    for variant,entry in zip(('baseline','flip','placebo'),[(case,base,{}),*edit]):
        c,d,changes=entry
        bid=f'{qid}_{variant}'
        result=assets(c,d,changes,root/'items'/qid/variant,options,stem,bid,bounds)
        by_variant.append(result)
    gt=[v['raw']['gt'] for v in by_variant]
    gs=[v['gt'] for v in by_variant]
    assert gt[0]==gt[2]!=gt[1]
    assert len({x['raw']['question'] for x in by_variant})==1 and len({x['gt']['image_sha256']['rgb'] for x in by_variant})==1
    assert len({x['gt']['image_sha256']['previews'] for x in by_variant})==3
    assert len({x['oracle']['oracle_prompt'] for x in by_variant})==3
    assert len({json.dumps(x['evidence_gt'].get('roi'),sort_keys=True) for x in gs})==1
    assert len({tuple(x['source_ids']) for x in gs})==1
    assert len({json.dumps(x['options'],sort_keys=True) for x in gs})==1
    assert all(x['parameter_sha256']==options['parameters_sha256'] for x in gs)
    return dict(triplet_id=qid,task=case.task,target=case.target,edit_mode=mode,region_id=region,baseline_origin=case.origin,
                original_question_id=case.original_id,source_ids=case.sources,baseline_gt=gt[0],flip_gt=gt[1],placebo_gt=gt[2],
                task_rule_version=gs[0]['task_rule_version'],candidate_sampling_protocol=gs[0]['candidate_sampling_protocol'],
                parameter_sha256=options['parameters_sha256'],checks='machine_validated',review_status='pending_human_review',
                versions={v:{'question_id':a['raw']['question_id'],'gt':a['raw']['gt'],'gt_path':str(Path(a['directory'])/'gt.json'),
                            'raw':a['raw'],'oracle':a['oracle'],'metrics':a['gt']['edit_metrics']} for v,a in zip(('baseline','flip','placebo'),by_variant)})


def cf_dataset(root,cfg,region,rows,pilot=False,avoid=()):
    root.mkdir(parents=True,exist_ok=False)
    rng=random.Random(cfg['seed']+int(region!='old_region'))
    logs=Counter();used=Counter();transitions=defaultdict(Counter);groups=[];digits=cfg['oracle_decimals']
    templates=qa_builder.load_templates(ROOT/cfg['template'])
    original={t:read_jsonl(ROOT/f'data/VertiCueBench/gt_l5/{t}/gt_{t.lower().replace("-","_")}.jsonl') for t in KEYS}
    osp_preference={Path(r['chm_path']).stem for r in original['L5-3']} if region=='old_region' else set()
    avoid=set(avoid)

    def accept(case,tag,mode='chip'):
        task=case.task
        logs[task,tag,'candidate']+=1
        if any(used[s]>=cfg['cf_source_cap'] for s in case.sources):
            logs[task,tag,'source_reuse_limit']+=1
            return False
        base,reason=measure(case,digits)
        if base is None:
            logs[task,tag,reason]+=1
            return False
        if case.original_gt and base['gt']!=case.original_gt:
            logs[task,tag,'original_gt_not_reproduced']+=1
            return False
        ed=natural_osp_edit(case,base,mode,cfg) if task=='L5-3' else natural_chip_edit(case,base,cfg)
        if not ed:
            logs[task,tag,'edit_or_matched_placebo_not_found']+=1
            return False
        use=transitions[task,tag]
        case,base,ed=balance(case,base,ed,use,digits)
        num=1+sum(x['task']==task for x in groups)
        rid='old' if region=='old_region' else region
        qid=f'{task.lower().replace("-","_")}_cf_{rid}_{num:05d}'
        data=triplet(case,base,ed,cfg,cfg['seed']+num,qid,templates,root,region,mode)
        if set(case.sources)&avoid:
            data['shared_external_source_ids']=sorted(set(case.sources)&avoid)
        groups.append(data);used.update(case.sources)
        use['base',base['gt']]+=1;use['flip',ed[0][1]['gt']]+=1;use['direction',base['gt']+ed[0][1]['gt']]+=1
        logs[task,tag,'accepted']+=1
        print(region,task,tag,num,'accepted',qid,flush=True)
        return True

    for task in ('L5-1','L5-2'):
        for target,quota in cfg['counterfactual'][task].items():
            n=1 if pilot else quota
            if region=='old_region':
                rr=original[task].copy();rng.shuffle(rr)
                candidates=archive_cases(task,target,rng,rr)
            else:
                from external import cases_l5
                candidates=cases_l5(rows,cfg,task,target,rng,require_two=True,avoid=avoid)
            for case in candidates:
                accept(case,target)
                if logs[task,target,'accepted']>=n:
                    break
    quotas={mode:1 if pilot else n for mode,n in cfg['counterfactual']['L5-3'].items()}
    # Scan one source stream for both modes; keep separate mode counts and diverse scenes.
    taken=set()
    for c in osp_cases(rows,cfg,rng,True,osp_preference,avoid):
        if all(logs['L5-3',k,'accepted']>=n for k,n in quotas.items()):
            break
        if taken.intersection(c.sources):
            continue
        remaining=sorted(quotas,key=lambda k:logs['L5-3',k,'accepted']/quotas[k])
        for mode in remaining:
            if logs['L5-3',mode,'accepted']<quotas[mode] and accept(c,mode,mode):
                taken.update(c.sources)
                break
    for v in ('baseline','flip','placebo'):
        select=[m['versions'][v] for m in groups]
        task_files(root,[x['raw'] for x in select],f'qa/{v}')
        task_files(root,[x['oracle'] for x in select],f'oracle/{v}')
        jsonl(root/'requests'/f'{v}_raw.jsonl',[allowed_request(x['raw'],'Raw') for x in select])
        jsonl(root/'requests'/f'{v}_oracle.jsonl',[allowed_request(x['oracle'],'Oracle') for x in select])
    jsonl(root/'cf_triplet_manifest.jsonl',groups)
    csv_out(root/'generation_rejections.csv',[dict(task=t,target=tag,stage=kind,count=n) for (t,tag,kind),n in sorted(logs.items())])
    return groups


def snapshot(out,cfg,config_path):
    items=['configs/l5_config.jsonl','configs/counterfactual_natural_v5.yaml',
           'configs/wildbench_qa_templates.json','scripts/l5_semantic_audit/original.py',
           'eval/chm_tool.py','scripts/build_wildbench_qa.py']+[f'scripts/gt_l{i}_build.py' for i in range(1,6)]
    items.extend(str(x.relative_to(ROOT)) for x in sorted(Path(__file__).parent.glob('*.py')))
    write_json(out/'config_snapshot'/'frozen.json',cfg)
    write_json(out/'config_snapshot'/'checksums.json',dict(config=sha(config_path),files={k:sha(ROOT/k) for k in items}))
    write_json(out/'config_snapshot'/'task_parameters.json',json.loads((ROOT/cfg['parameters']).read_text()))
    write_json(out/'measurement_spec.json',{k:spec_for(k) for k in cfg['external']})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/dataset_build.yaml')
    p.add_argument('--stage',choices=['old','new','external'],required=True)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--region',choices=['epa54','epa12'],default='epa54')
    args=p.parse_args();cfg=options(args.config)
    out=ROOT/cfg['out_root']/(('pilot_' if args.pilot else '')+cfg['version'])
    out.mkdir(parents=True,exist_ok=True)
    if not (out/'config_snapshot'/'frozen.json').exists():
        snapshot(out,cfg,args.config)
    elif json.loads((out/'config_snapshot'/'frozen.json').read_text())!=cfg:
        raise ValueError('Configuration changed; create a new dataset version')
    if args.stage=='old':
        rows=old_manifest(cfg)
        jsonl(out/'source_manifests'/'old_region.jsonl',rows)
        cf_dataset(out/'counterfactual_l5'/'old_region',cfg,'old_region',rows,args.pilot)
    else:
        cache=ROOT/cfg['out_root']/'source_cache'/args.region
        rows=read_jsonl(cache/('sources_pilot.jsonl' if args.pilot else 'sources.jsonl'))
        if not rows:
            raise ValueError(f'No validated TIFF pairs in {cache}')
        dest=out/'source_manifests'/f'{args.region}.jsonl'
        if not dest.exists():
            jsonl(dest,rows)
        if args.stage=='external':
            from external import external_dataset
            if cfg.get('external_require_full_chm'):
                rows=[row for row in rows if row['chm_valid']==1.0]
            if not rows:
                raise ValueError(f'No complete-height source pairs for {args.region}')
            external_dataset(out/'external',cfg,args.region,rows,args.pilot)
        else:
            manifest=out/'external'/'external_manifest.jsonl'
            avoid={s for a in read_jsonl(manifest) for s in a['source_ids']} if manifest.exists() else set()
            cf_dataset(out/'counterfactual_l5'/'new_region',cfg,args.region,rows,args.pilot,avoid)


if __name__ == "__main__":
    main()
