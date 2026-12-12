"""Retrieve a bounded number of optical partners for already local CHM tiles."""
import argparse
from pathlib import Path
import os
import json

import numpy as np
import rasterio

from natural_cf_release import setup
from repair_support import ROOT,read,read_jsonl,write_json,jsonl,good_path
from sources import inspect_pair
from locate_naip import run as locate
from extract_ranges import members
from l5 import OSP


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seconds',type=int,default=120)
    args=parser.parse_args();config,cfg,parent,out=setup()
    cache=ROOT/'outputs/dataset_builds/source_cache/epa54'
    candidates=read_jsonl(out/'audit/local_complete_chm_missing_naip.jsonl')
    selected=[];wet=[]
    for r in candidates:
        lc=int(r['land_cover'])
        if lc not in (11,90):continue
        with rasterio.open(cache/'rasters'/r['chm']) as ds:h=ds.read(1).astype('float32')/100
        if float(h.max())<=OSP['T_shelter']:continue
        if lc==11:selected.append(r)
        else:wet.append((float(h.std()),r))
    selected.extend(r for _,r in sorted(wet,key=lambda z:z[0],reverse=True)[:128])
    targets=out/'audit/cf_natural_optical_partners_146.txt'
    targets.write_text('\n'.join(r['naip'] for r in selected)+'\n')
    ranges=cache/'ranges';before=sum(p.stat().st_size for p in ranges.glob('*.bin'))
    assert before+512*2**20<cfg['download_budget_bytes']
    write_json(out/'audit/additional_source_plan.json',dict(region='epa54',fixed_bounds=cfg['regions']['epa54']['bounds'],
        targets=len(selected),allowed_classes=['water','wetland'],max_additional_bytes=512*2**20,existing_range_bytes=before,
        total_budget_bytes=cfg['download_budget_bytes'],reason='one remaining OSP annular triplet',selection='height variability of complete local CHM; no model predictions'))
    locate(cfg,'epa54',args.seconds,32,targets)
    log=cache/f'naip_locator_{targets.stem}.json'
    found=[r for block in read(log) for r in block['results']]
    mapping={Path(r['naip']).name:r for r in selected};dest=out/'source_assets/epa54/rasters';accepted=[]
    for record in found:
        segment=Path(record['path']).read_bytes()
        for name,payload in members(segment):
            if name not in mapping:continue
            row=mapping[name];naip=dest/row['naip'];chm=dest/row['chm']
            if not naip.exists():naip.parent.mkdir(parents=True,exist_ok=True);naip.write_bytes(payload)
            if not chm.exists():chm.parent.mkdir(parents=True,exist_ok=True);os.link(cache/'rasters'/row['chm'],chm)
            typed={k:int(v) if k in ('utm_zone','x','y','land_cover','us_l3code') else v for k,v in row.items()}
            assert typed['utm_zone']==16 and typed['us_l3code']==54 and typed['land_cover'] in (11,90)
            assert 450000<=typed['x']<500000 and 4550000<=typed['y']<4600000
            src=inspect_pair(typed,dest)
            assert good_path(src['chm_path'])
            src.update(region_id='epa54',acquisition='bounded_same_region_optical_partner')
            accepted.append(src)
    unique={r['source_id']:r for r in accepted}
    extra=out/'audit/additional_allowed_epa54_sources.jsonl';jsonl(extra,list(unique.values()))
    original=read_jsonl(parent/'source_manifests/epa54.jsonl')
    merged={r['source_id']:r for r in original};merged.update(unique)
    jsonl(out/'source_manifests/epa54.jsonl',list(merged.values()))
    after=sum(p.stat().st_size for p in ranges.glob('*.bin'))
    assert after-before<=512*2**20 and after<cfg['download_budget_bytes']
    write_json(out/'audit/additional_source_acquisition.json',dict(targets=len(selected),accepted=len(unique),
               downloaded_bytes=after-before,range_cache_total_bytes=after,total_budget_bytes=cfg['download_budget_bytes'],
               region_changed=False,new_semantic_classes=False,source_manifest=str(extra)))
    print('Additional same-region optical partners:',len(unique),'downloaded bytes',after-before,flush=True)


if __name__=='__main__':main()
