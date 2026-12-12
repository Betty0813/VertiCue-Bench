"""Replay the original L1 triplets and save verified numeric edits to a separate directory."""
from __future__ import annotations

import argparse
import ast
import hashlib
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio

from core import REPO, jsonl, sha, write_csv, write_json

GENERATOR=REPO/'scripts/gt_l1_build.py'
CF=REPO/'scripts/counterfactual'
DATA=REPO/'data'
sys.path.insert(0,str(GENERATOR.parent))
import gt_l1_build as generator


def instrumented_editors():
    """Add evidence to successful edit returns while using the existing editing code."""
    class Capture(ast.NodeTransformer):
        def visit_Return(self,node):
            value=node.value
            if isinstance(value,ast.Tuple) and isinstance(value.elts[0],ast.Name) and value.elts[0].id=='chm_edit':
                captured=ast.parse('(roi, roi_valid, w, Delta2, attempt)',mode='eval').body
                node.value=ast.Tuple(elts=[*value.elts,captured],ctx=ast.Load())
            return node

    source=ast.parse(GENERATOR.read_text(encoding='utf-8'))
    builders={n.name:n for n in source.body if isinstance(n,ast.FunctionDef) and n.name.startswith('build_l1_')}
    editors={}
    for i in range(1,5):
        local={n.name:n for n in builders[f'build_l1_{i}'].body if isinstance(n,ast.FunctionDef)}
        name=f'_edit_chm_l1_{i}'
        needed={name:local[name]}
        while True:
            deps={n.id for f in needed.values() for n in ast.walk(f) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
            missing=(deps & local.keys())-needed.keys()
            if not missing:
                break
            needed.update({k:local[k] for k in sorted(missing)})
        namespace=vars(generator).copy()
        tree=ast.Module(body=[Capture().visit(fn) if fn.name==name else fn for fn in needed.values()],type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree),str(GENERATOR),'exec'),namespace)
        editors[f'L1-{i}']=namespace[name]
    return editors


def png_pixels(path):
    with Image.open(path) as img:
        return np.asarray(img.convert('RGB'))


def render(chm_path,naip_path,rgb,arr,points,path,options):
    generator.render_preview(chm_path,naip_path,rgb,arr,points,path,**options)
    return png_pixels(path)


def difference(a,b):
    return int(np.count_nonzero(np.any(a!=b,axis=-1))) if a.shape==b.shape else None


def point_values(arr,points):
    return {k:round(float(arr[y,x]),4) for k,(x,y) in points.items()}


def compare_heights(actual,record):
    return all(abs(actual[k]-float(record[f'height_{k}']))<=1e-4 for k in actual)


def write_raster(folder,arr,roi,roi_valid,w,base,transform,crs):
    effective=np.isfinite(base)&np.isfinite(arr)&(base!=arr)
    unchanged_mask=np.array_equal(np.isfinite(base),np.isfinite(arr))
    outside=int(np.count_nonzero(effective & ~roi_valid))
    if not unchanged_mask or outside or not effective.any():
        raise ValueError('Replayed edit violates archived editing invariants')
    folder.mkdir(parents=True)
    opts=dict(driver='GTiff',width=arr.shape[1],height=arr.shape[0],transform=transform,crs=crs,compress='deflate')
    with rasterio.open(folder/'edited_chm_m.tif','w',dtype='float32',count=1,nodata=np.nan,**opts) as ds:
        ds.write(arr,1)
        ds.set_band_description(1,'Canopy height (metres)')
        ds.update_tags(units='m',source='GT- and rendered-pixel-verified replay')
    masks=[roi,roi_valid,effective]
    with rasterio.open(folder/'edit_masks.tif','w',dtype='uint8',count=len(masks),**opts) as ds:
        ds.write(np.stack(masks).astype(np.uint8))
        for i,label in enumerate(('roi_geometry','valid_roi','numerically_changed_pixels'),1):
            ds.set_band_description(i,label)
    np.save(folder/'feather_weights.npy',w.astype(np.float32))
    with rasterio.open(folder/'edited_chm_m.tif') as ds:
        assert ds.crs==crs and ds.transform==transform and np.array_equal(ds.read(1),arr,equal_nan=True)
    with rasterio.open(folder/'edit_masks.tif') as ds:
        assert np.array_equal(ds.read(),np.stack(masks))
    return dict(edited_pixel_count=int(effective.sum()),valid_roi_pixels=int(roi_valid.sum()),
                outside_roi_changed_pixels=outside,valid_grid_unchanged=unchanged_mask,
                raster=str(folder/'edited_chm_m.tif'),mask=str(folder/'edit_masks.tif'),weights=str(folder/'feather_weights.npy'))


def records(condition,task):
    path=CF/condition/task/f"gt_{task.lower().replace('-','_')}.jsonl"
    return {r['id']:r for _,r in jsonl(path)}


def editor_params(task,points,base_record):
    if task=='L1-3':
        return (points,),{}
    if task=='L1-4':
        return (points['A'],points['B']),{}
    return (points['A'],),({'T':float(base_record['threshold_T'])} if task=='L1-2' else {})


def replay(out,limit):
    editors=instrumented_editors()
    rows=[]
    with tempfile.TemporaryDirectory(prefix='ae3_l1_render_') as temp:
        tmp=Path(temp)/'preview.png'
        for task,editor in editors.items():
            base_gt,flip_gt,placebo_gt=(records(c,task) for c in ('baseline','flip','placebo'))
            assert base_gt.keys()==flip_gt.keys()==placebo_gt.keys()
            for ordinal,(qid,b) in enumerate(base_gt.items()):
                if limit and ordinal>=limit:
                    break
                cpath,npath=(DATA/b[k] for k in ('chm_path','naip_path'))
                base,ds=generator.read_chm_meters(cpath)
                with ds:
                    rgb,_=generator.read_naip_warp_to_chm(npath,ds)
                    tf,crs=ds.transform,ds.crs
                points={k:tuple(v) for k,v in b['roi'].items()}
                assert compare_heights(point_values(base,points),b),qid
                vmin,vmax=generator._chm_display_bounds(base)
                p0=CF/'baseline'/task/'previews'/f'{qid}.png'
                hist_base=png_pixels(p0)
                options=dict(no_title=False,cmap=generator.DEFAULT_CMAP,chm_preview_roi=False)
                base_diff=difference(render(cpath,npath,rgb,base,points,tmp,options),hist_base)
                args,extra=editor_params(task,points,b)
                for idx,(mode,ref) in enumerate((('flip',flip_gt[qid]),('placebo',placebo_gt[qid])),1):
                    historical=CF/mode/task/'previews'/f'{qid}.png'
                    hist=png_pixels(historical)
                    row=dict(question_id=qid,task=task,condition=mode,source_chm=str(cpath),archived_png=str(historical),
                             archived_png_sha=sha(historical),baseline_render_pixel_diff=base_diff,default_seed_candidate=42+ordinal*2+idx,
                             archived_gt=ref['gt'],height_match=False,status='no_height_match',edited_render_pixel_diff=None)
                    seeds=dict.fromkeys([row['default_seed_candidate'],*range(256)])
                    seen=set()
                    best=None
                    for seed in seeds:
                        got=editor(base,*args,mode=mode,rng_local=random.Random(seed),vmin=vmin,vmax=vmax,**extra)
                        if len(got)!=3:
                            continue
                        arr,_,(roi,rv,w,delta,attempt)=got
                        actual=point_values(arr,points)
                        if not compare_heights(actual,ref):
                            continue
                        row.update(height_match=True,status='height_match_without_pixel_match')
                        checksum=hashlib.sha256(arr.tobytes()+roi.tobytes()+w.tobytes()).hexdigest()
                        if checksum in seen:
                            continue
                        seen.add(checksum)
                        diff=difference(render(cpath,npath,rgb,arr,points,tmp,options),hist)
                        if diff is not None and (best is None or diff<best):
                            best=diff
                            row.update(edited_render_pixel_diff=best,replayed_heights_m=actual)
                        if diff==0:
                            row.update(status='replayed_render_and_heights_verified',candidate_rng_seed=seed,delta_m=delta,attempt=attempt,
                                       **write_raster(out/mode/task/qid,arr,roi,rv,w,base,tf,crs))
                            break
                    row['distinct_height_matching_rasters']=len(seen)
                    rows.append(row)
            print(task,[(c,sum(r['task']==task and r['status']==c for r in rows)) for c in sorted({r['status'] for r in rows if r['task']==task})],flush=True)
    write_csv(out/'replay_manifest.csv',rows)
    write_json(out/'replay_summary.json',dict(generator=str(GENERATOR),generator_sha256=sha(GENERATOR),original_triplets=str(CF),
               attempted=len(rows),verified=sum(r['status']=='replayed_render_and_heights_verified' for r in rows),
               searched_rng_seeds='seed candidate from index and 0–255; archival heights and full decoded PNG equality required',
               output='Float32 CHM in metres, three mask bands, feather weights; original arrays were not serialized'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit-per-task',type=int,default=0)
    a=p.parse_args()
    out=a.output.resolve()
    if not out.is_relative_to(REPO/'outputs/statistical_analysis'):
        p.error('Use a new output directory under outputs/statistical_analysis')
    out.mkdir(parents=True)
    replay(out,a.limit_per_task)


if __name__=='__main__':
    main()
