"""Shared operations for the complete-CHM revision release."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import rasterio

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/external_test_construction'))
from assemble import all_source_paths,read,target
from stage import source_rows,gt_key
from sources import csv_out,jsonl,read_jsonl,sha,write_json

CONFIG=ROOT/'configs/dataset_clean_v3.yaml'


def setup():
    config=read(CONFIG)
    base=ROOT/'outputs/dataset_builds'
    parent=base/config['external_parent']; original=base/config['cf_parent']; out=base/config['version']
    ecfg=read(ROOT/config['external_config'])
    cfg=read(original/'config_snapshot/frozen.json')
    return config,ecfg,cfg,parent,original,out


@lru_cache(maxsize=None)
def check_chm(path):
    with rasterio.open(path) as ds:
        a=ds.read(1)
        bad=~np.isfinite(a)|(ds.read_masks(1)==0)
        if ds.nodata is not None:
            bad|=a==ds.nodata
        return dict(path=path,pixels=int(a.size),missing=int(bad.sum()),shape=list(a.shape),
                    nodata=ds.nodata,crs=str(ds.crs),sha256=sha(path))


def good_path(path):
    return check_chm(str(Path(path).resolve()))['missing']==0


def good_gt(gt):
    return all(good_path(p) for p in all_source_paths(gt))


def good_group(row):
    return all(good_gt(read(v['gt_path'])) for v in row['versions'].values())


def clean_question(text,config):
    phrases=config.get('remove_question_texts',[])
    if config.get('remove_question_text'):
        phrases=[*phrases,config['remove_question_text']]
    for phrase in phrases:
        text=text.replace(phrase,'')
    return text


def walk(value,replacements,config):
    if isinstance(value,str):
        if value.startswith('/'):
            for old,new in replacements:
                if value==old or value.startswith(old+'/'):
                    return new+value[len(old):]
        return clean_question(value,config)
    if isinstance(value,list):
        return [walk(x,replacements,config) for x in value]
    if isinstance(value,dict):
        return {k:walk(v,replacements,config) for k,v in value.items()}
    return value


def clone_folder(old,new):
    new.mkdir(parents=True,exist_ok=True)
    for source in old.iterdir():
        if not source.is_file() or source.suffix=='.json':
            continue
        dst=new/source.name
        if dst.exists():
            assert sha(source)==sha(dst)
            continue
        try:
            os.link(source,dst)
        except OSError:
            shutil.copy2(source,dst)


def clone_external(row,out,config):
    old=Path(row['gt_path']).parent
    new=out/'external/items'/row['question_id']
    clone_folder(old,new)
    replacements=[(str(old),str(new))]
    records={}
    for name in ('gt','input','oracle'):
        obj=walk(read(old/f'{name}.json'),replacements,config)
        write_json(new/f'{name}.json',obj)
        records[name]=obj
    updated=walk(row,replacements,config)
    changed=records['input']['question']!=read(old/'input.json')['question']
    return updated,records['gt'],records['input'],records['oracle'],changed


def clone_group(row,out,config):
    result=json.loads(json.dumps(row))
    taskdir=out/'counterfactual_l5'/('old_region' if row['region_id']=='old_region' else 'new_region')
    root=taskdir/'items'/row['triplet_id']
    mappings=[(str(Path(v['gt_path']).parent),str(root/variant)) for variant,v in row['versions'].items()]
    result=walk(result,mappings,config)
    changed=False
    for variant,v in row['versions'].items():
        old=Path(v['gt_path']).parent;new=root/variant
        clone_folder(old,new)
        for name in ('gt','input','oracle'):
            obj=walk(read(old/f'{name}.json'),mappings,config)
            if name=='input':
                changed|=obj['question']!=read(old/f'{name}.json')['question']
            write_json(new/f'{name}.json',obj)
    return result,changed


def cf_tag(row):
    return row['edit_mode'] if row['task']=='L5-3' else row['target']


def source_dict(config,cfg,parent,original):
    rows=source_rows(read(ROOT/config['external_config']),cfg,original)
    for p in (parent/'source_manifest.jsonl', original/'source_manifests/old_region.jsonl'):
        rows.extend(read_jsonl(p))
    return {r['source_id']:r for r in rows}


def audit_before(config,parent,original,out):
    out.mkdir(parents=True,exist_ok=True)
    path=out/'audit/before.json'
    if not path.is_file():
        ext=read_jsonl(parent/'external_manifest.jsonl')
        cf=read_jsonl(original/'cf_triplet_manifest.jsonl')
        bad_ext=[r['question_id'] for r in ext if not good_gt(read(r['gt_path']))]
        bad_cf=[r['triplet_id'] for r in cf if not good_group(r)]
        files=[parent/'external_manifest.jsonl',original/'cf_triplet_manifest.jsonl']
        files.extend(Path(v['gt_path']) for r in ext for v in [r])
        files.extend(Path(v['gt_path']) for r in cf for v in r['versions'].values())
        write_json(path,dict(config=config,bad_external=bad_ext,bad_cf=bad_cf,
                           original_files={str(p):sha(p) for p in files}))
        print('Initial affected',len(bad_ext),'external',len(bad_cf),'triplets',flush=True)
    return read(path)
