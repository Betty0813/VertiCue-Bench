"""Resolve the official upstream catalogue and validate the extracted TIFF pairs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import tarfile
import urllib.request
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

ROOT=Path(__file__).resolve().parents[2]
BASE='https://rangeland.ntsg.umt.edu/data/rap/chm-naip/'
CLASSES={11:'water',21:'developed',31:'barren',41:'forest',52:'shrubland',71:'grassland',81:'pasture',82:'cultivated_crop',90:'wetland'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
        f.write('\n')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,default=str)+'\n')


def csv_out(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=fields or list(dict.fromkeys(k for x in rows for k in x))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        w.writerows([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in x.items()} for x in rows])


def options(path):
    # The JSON subset is valid YAML and requires no YAML dependency.
    cfg=json.loads(Path(path).read_text(encoding='utf-8'))
    if sha(ROOT/cfg['parameters'])!=cfg['parameters_sha256']:
        raise ValueError('Frozen task parameters do not match the specified SHA-256')
    return cfg


def link_plan(cfg,region,cache):
    r=cfg['regions'][region];zone=r['zone']
    plan=[]
    for kind in ('chm','naip'):
        directory=BASE+f'{kind}/{zone}/'
        index=urllib.request.urlopen(directory,timeout=25).read().decode()
        for group in r['archive_groups']:
            match=re.search(r'href="([^\"]*'+str(zone)+'-'+str(group)+r'\.tar)"',index)
            if not match:
                raise FileNotFoundError(f'{directory}: archive group {group} not listed')
            url=urljoin(directory,match[1]); path=cache/f'{kind}_{zone}-{group}.tar'
            with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=25) as f:
                n=int(f.headers['Content-Length'])
            plan.append(dict(kind=kind,group=group,url=url,path=str(path),expected_bytes=n))
    return plan


def download(cfg,plan,cache):
    # Account for all planned whole archives before starting any transfer.
    if sum(x['expected_bytes'] for x in plan)>cfg['download_budget_bytes']:
        raise ValueError('Official archive size exceeds download budget')
    def fetch(x):
        p=Path(x['path'])
        if p.is_file() and p.stat().st_size==x['expected_bytes']:
            return p
        part=p.with_suffix('.tar.part')
        with p.with_suffix('.tar.log').open('ab') as log:
            subprocess.run(['curl','--fail','--retry','2','--connect-timeout','15','--max-time',str(cfg['download_timeout_s']),
                            '--continue-at','-','--output',str(part),x['url']],stdout=log,stderr=log,check=True)
        if part.stat().st_size!=x['expected_bytes']:
            raise ValueError(f'Size mismatch: {part}')
        if not tarfile.is_tarfile(part):
            raise ValueError(f'Invalid archive: {part}')
        part.rename(p)
        return p
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fetch,plan))


def index_region(cfg,region,cache):
    r=cfg['regions'][region]; a,b,c,d=r['bounds']; parts=[]
    for frame in pd.read_csv(ROOT/cfg['upstream_index'],chunksize=500000):
        taken=frame[(frame.utm_zone==r['zone'])&(frame.us_l3code==r['ecoregion'])&(frame.x>=a)&(frame.x<c)&(frame.y>=b)&(frame.y<d)]
        if len(taken):
            parts.append(taken)
    final=pd.concat(parts,ignore_index=True)
    assert final.chm.is_unique
    final.to_csv(cache/'official_index_window.csv',index=False)
    return final


def choose_rows(cfg,df,groups,pilot):
    n=cfg['pilot_sources_per_class'] if pilot else cfg['source_cap_per_class']
    keep=df[df.y.astype(str).str[:3].astype('int64').isin(groups)]
    keep=keep[~keep.land_cover.isin([21] if cfg['include_crops'] else [21,82])]
    available={}
    for lc,rows in keep.groupby('land_cover'):
        rows=rows.drop_duplicates(['utm_zone','x','y'])
        available[int(lc)]=len(rows)
    picks=[]
    for lc,rows in keep.groupby('land_cover'):
        rows=rows.drop_duplicates(['utm_zone','x','y']).sample(frac=1,random_state=cfg['seed']+int(lc))
        picks.extend(rows.head(n).to_dict('records'))
    return picks,available


def extract(plan,picks,cache):
    target=cache/'rasters'
    missing=[]
    for x in plan:
        kind=x['kind'];group=x['group'];archive=Path(x['path'])
        refs={Path(r[kind]).name:r[kind] for r in picks if int(str(r['y'])[:3])==group}
        if not archive.is_file():
            missing.extend(dict(kind=kind,group=group,name=k,reason='archive_unavailable') for k in refs)
            continue
        with tarfile.open(archive,'r:') as tar:
            needed={name for name,rel in refs.items() if not (target/rel).is_file()}
            for member in tar:
                key=Path(member.name).name
                if not member.isfile() or key not in needed:
                    continue
                path=target/refs[key]
                path.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as src, path.with_suffix('.tmp').open('wb') as out:
                    shutil.copyfileobj(src,out)
                path.with_suffix('.tmp').rename(path)
                needed.remove(key)
                if not needed:
                    break
            missing.extend(dict(kind=kind,group=group,name=k,reason='member_unavailable') for k in needed)
    return target,missing


def inspect_pair(r,root):
    paths=[root/r[k] for k in ('chm','naip')]
    if not all(p.is_file() for p in paths):
        raise ValueError('tiff_missing')
    with rasterio.open(paths[0]) as c,rasterio.open(paths[1]) as n:
        if c.shape!=(256,256) or c.res!=(1.,1.) or c.count!=1 or c.dtypes[0]!='uint16' or c.nodata!=65535:
            raise ValueError('chm_format_or_encoding')
        if not c.crs or not n.crs or n.count!=5 or set(n.dtypes)!={'uint8'}:
            raise ValueError('naip_format_or_bands')
        mask=n.read(5)
        if not np.isin(mask,[0,1]).all():
            raise ValueError('naip_mask_encoding')
        cf=float((c.read(1)!=65535).mean());nf=float(mask.mean())
        if not cf or not nf:
            raise ValueError('no_valid_data')
        wgs=Transformer.from_crs(c.crs,4326,always_xy=True).transform_bounds(*c.bounds,densify_pts=9)
        meta=dict(chm_crs=str(c.crs),naip_crs=str(n.crs),chm_res=list(c.res),naip_res=list(n.res),chm_valid=cf,
                  naip_valid=nf,bounds_wgs84=list(wgs),chm_transform=list(c.transform),naip_transform=list(n.transform))
    return dict(r,chm_path=str(paths[0]),naip_path=str(paths[1]),source_id=Path(r['chm']).stem,land_cover_name=CLASSES[int(r['land_cover'])],**meta)


def prepare(cfg,region,pilot=False,fetch=False,source_root=None):
    cache=ROOT/cfg['out_root']/'source_cache'/region
    cache.mkdir(parents=True,exist_ok=True)
    cp=cache/'official_index_window.csv'
    frame=pd.read_csv(cp) if cp.exists() else index_region(cfg,region,cache)
    groups=set(cfg['regions'][region]['archive_groups'])
    picks,available=choose_rows(cfg,frame,groups,pilot)
    if source_root is not None:
        root=Path(source_root).resolve()
        if not (root/'chm').is_dir() or not (root/'naip').is_dir():
            raise FileNotFoundError(f'Expected chm/ and naip/ under {root}')
        plan,missing=[],[]
    else:
        path=cache/'download_plan.json'
        plan=json.loads(path.read_text(encoding='utf-8')) if path.exists() else link_plan(cfg,region,cache)
        write_json(path,plan)
        if fetch:
            download(cfg,plan,cache)
        root,missing=extract(plan,picks,cache)
    accepted=[];rejected=[]
    r=cfg['regions'][region];old_bounds=(-120.5301,34.4318,-119.9914,34.6777)
    for row in picks:
        try:
            a=inspect_pair(row,root)
            lo,b,hi,d=a['bounds_wgs84']
            if lo<old_bounds[2] and hi>old_bounds[0] and b<old_bounds[3] and d>old_bounds[1]:
                raise ValueError('old_footprint_overlap')
            accepted.append(dict(a,region_id=region))
        except (ValueError,rasterio.errors.RasterioIOError) as error:
            rejected.append(dict(source_id=Path(row['chm']).stem,land_cover=row['land_cover'],reason=str(error)))
    suffix='_pilot' if pilot else ''
    jsonl(cache/f'sources{suffix}.jsonl',accepted)
    csv_out(cache/f'rejected{suffix}.csv',rejected)
    write_json(cache/f'extraction{suffix}.json',dict(region=region,official_rows=len(frame),archive_eligible_counts=available,
               selected=len(picks),accepted=len(accepted),missing_archive_members=missing,plan=plan))
    print(region,'pilot' if pilot else 'batch',len(accepted),'/',len(picks),flush=True)
    return accepted


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',default=str(ROOT/'configs/dataset_build.yaml'))
    p.add_argument('--region',default='epa54')
    p.add_argument('--download',action='store_true')
    p.add_argument('--source-root',type=Path,help='Use an extracted source directory containing chm/ and naip/')
    p.add_argument('--index-only',action='store_true')
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args();cfg=options(a.config)
    if a.source_root and a.download:
        p.error('Choose extracted sources or a download.')
    if a.index_only:
        dest=ROOT/cfg['out_root']/'source_cache'/a.region;dest.mkdir(parents=True,exist_ok=True)
        plan=dest/'download_plan.json'
        if not plan.is_file():
            write_json(plan,link_plan(cfg,a.region,dest))
        print(len(index_region(cfg,a.region,dest)),flush=True)
    else:
        prepare(cfg,a.region,a.pilot,a.download,a.source_root)
