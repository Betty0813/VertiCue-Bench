"""Inspect frozen data and rebuild the declared request structure offline."""
from __future__ import annotations

import ast
import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw
import rasterio

from core import REPO, canon_gt, jsonl, question, sha, unique, write_csv, write_json

GT = REPO/'data/VertiCueBench'
QA = REPO/'eval/eval_data'
CF = ('Baseline', 'Flip', 'Placebo')


def load(qa, gt, id_map=None):
    q, g, files = {}, {}, []
    for f in sorted(qa.glob('QA_L*_*.jsonl')):
        _, label, index = f.stem.split('_')
        leaf = f'{label}-{index}'
        base = gt/f'gt_{label.lower()}' if gt == GT else gt
        gf = gt if gt.is_file() else base/leaf/f'gt_{label.lower()}_{index}.jsonl'
        by_id = unique((r for _,r in jsonl(gf)),lambda r:r['id'])
        for line,r in jsonl(f):
            k = r['question_id']
            if k in q or r['task'] != leaf:
                raise ValueError(f'Duplicate or wrong task {k}')
            # Oracle keeps the submitted QA labels and its separate generated values.
            ref = by_id[id_map[k] if id_map else k]
            q[k] = question(r, ref if qa.name != 'oracle' else {**ref,'gt':r['gt']})
            q[k].update(qa_file=str(f), qa_line=line, gt_file=str(gf), base_gt=canon_gt(ref['gt']))
            g[k] = ref
        files.extend((dict(path=str(p),sha256=sha(p)) for p in (f,gf)))
    if not q:
        raise ValueError(f'No dataset in {qa}')
    return q,g,files


def make_datasets():
    from csv import DictReader

    with (REPO / "docs/metadata/presentation_pairs.csv").open(encoding="utf-8") as stream:
        paired_ids = {row["variant_id"]: row["question_id"] for row in DictReader(stream)}
    cf = QA / "counterfactual"
    params = {
        "Raw": (QA / "VertiCueBench/raw", GT, None),
        "Oracle": (QA / "VertiCueBench/oracle", GT, None),
        "Separate": (QA / "Variant_Robustness", GT, paired_ids),
        **{
            c: (cf / "L1" / c.lower(), REPO / "data/counterfactual/tool_assets/L1" / c.lower() / "gt_index.jsonl", None)
            for c in CF
        },
    }
    datasets, gt, files = {}, {}, []
    for condition, (qa, references, id_map) in params.items():
        datasets[condition], gt[condition], inputs = load(qa, references, id_map)
        files.extend(dict(condition=condition, **item) for item in inputs)
    datasets["Canonical"] = datasets["Separate"]
    datasets["Tool"] = datasets["Raw"]
    datasets["RGB-only"] = {
        qid: row for qid, row in datasets["Raw"].items() if not row["task"].startswith("L4-")
    }
    return datasets, gt, files


def layout_map(main,var):
    p = REPO/'data/Variant_Robustness/variant_final_match_report.json'
    report = json.loads(p.read_text())['tasks']
    mapped={}
    for task,r in report.items():
        prefix=task.lower().replace('-','_')
        for x in r['mapping_variant_to_final']:
            key=f"{prefix}_{x['variant_index']}"
            val=f"{prefix}_{x['final_index']}"
            if key in mapped or key not in var or val not in main:
                raise ValueError(f'Invalid layout map {key}: {val}')
            mapped[key]=val
    if set(mapped)!=set(var) or len(set(mapped.values()))!=len(var):
        raise ValueError('Layout mapping must be a bijection onto its selected Final subset')
    return mapped


def functions():
    p=REPO/'eval/utils.py'
    names={'_relative_image_paths_for_record','build_user_prompt','build_user_prompt_close'}
    nodes=[x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name in names]
    from typing import Any, Dict, List, Optional, Tuple
    ns={k:v for k,v in locals().items() if k in {'Any','Dict','List','Optional','Tuple'}}
    ns['image_to_data_url']=lambda p:f'local-file:{p}' if (REPO/p).is_file() else ''
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns)
    return ns['_relative_image_paths_for_record'],ns['build_user_prompt'],ns['build_user_prompt_close']


@lru_cache(maxsize=64)
def image(path):
    return Image.open(REPO/path).convert('RGB')


def rects(im):
    """Measure nonwhite panel runs at mid-height. Text and colorbar are excluded from panel matching."""
    x=np.asarray(im)
    mask=(x[:,:,:3]<245).any(axis=2)
    cols=np.where(mask[int(im.height*.37):int(im.height*.63)].mean(axis=0)>.65)[0]
    runs=[a for a in np.split(cols,np.where(np.diff(cols)>1)[0]+1) if len(a) >= im.width*.12]
    boxes=[]
    for a in runs:
        yy=np.where(mask[:,a].mean(axis=1)>.55)[0]
        if len(yy):
            boxes.append((int(a[0]),int(yy[0]),int(a[-1]+1),int(yy[-1]+1)))
    return boxes


def compare_crop(a, b):
    a,b=(np.asarray(x.resize((96,96),Image.Resampling.BILINEAR),dtype=np.float32) for x in (a,b))
    return round(float(np.abs(a-b).mean()),4)


def montage(path, panels):
    canvas=Image.new('RGB',(720,222*((len(panels)+1)//2)),'white')
    draw=ImageDraw.Draw(canvas)
    for i,(title,im) in enumerate(panels):
        x,y=360*(i%2),222*(i//2)
        draw.text((x+8,y+5),title,fill='black')
        canvas.paste(ImageOps.contain(im,(344,194)),(x+8,y+21))
    canvas.save(path)


def data_image(path,chm=False):
    with rasterio.open(REPO/'data'/path) as ds:
        if chm:
            a=ds.read(1,masked=True).astype('float32').filled(np.nan)
            v=np.nanpercentile(a,98)
            return Image.fromarray(np.uint8(np.clip(np.nan_to_num(a)/max(v,1)*255,0,255))).convert('RGB')
        a=ds.read([1,2,3]).transpose(1,2,0)
        return Image.fromarray(a.astype(np.uint8))


def layout(out,q,g,mp):
    resolve,build,_=functions()
    samples=out/'layout_examples'
    samples.mkdir(exist_ok=True)
    written=set()
    rows=[]
    for key,sep in q['Separate'].items():
        final=mp[key]
        raw=q['Raw'][final]
        vf,ff=g['Separate'][key],g['Raw'][final]
        a=raw['images']['previews']
        v=sep['images']['previews']
        mi=sep.get('multi_image') or {}
        source_keys=[k for k in ('chm_path','naip_path','roi','query_box','chm_boxes','evidence_gt','image_size') if k in vf or k in ff]
        diffs=[k for k in source_keys if vf.get(k)!=ff.get(k)]
        joint={k:vf[k] for k in vf.keys()&ff.keys() if k not in {'id','gt','options'}}
        stat_diffs=[k for k in joint if joint[k]!=ff[k]]
        opt_same=vf.get('options')==ff.get('options')
        logical=resolve(sep,'multi_image') or []
        blocks=build({'question':sep['question'],'image_paths':dict(logical)})
        image_blocks=[x['image_url']['url'].removeprefix('local-file:') for x in blocks if x['type']=='image_url']
        files=[a,v,mi.get('rgb',''),mi.get('chm','')]
        ready=all(p and (REPO/p).is_file() for p in files)
        dims=[]
        cc,vc,rc,hc=[],[],[],[]
        dr,dh=None,None
        if ready:
            ca,va,ri,hi=map(image,files)
            dims=[m.size for m in (ca,va,ri,hi)]
            cc,vc,rc,hc=map(rects,(ca,va,ri,hi))
            if len(vc)==2 and rc and hc:
                dr=compare_crop(va.crop(vc[0]),ri.crop(max(rc,key=lambda b:b[2]-b[0])))
                dh=compare_crop(va.crop(vc[1]),hi.crop(max(hc,key=lambda b:b[2]-b[0])))
            if sep['task'].split('-')[0] not in written:
                src_panels=[]
                for src,label in (('naip_path','Source RGB'),('chm_path','Source CHM (grayscale)')):
                    p=vf.get(src)
                    if isinstance(p,str) and (REPO/'data'/p).is_file():
                        src_panels.append((label,data_image(p,src=='chm_path')))
                montage(samples/f'{key}.png', src_panels+[(f'Canonical {ca.size}',ca),(f'Variant joined {va.size}',va),
                                                          (f'Separate RGB {ri.size}',ri),(f'Separate CHM {hi.size}',hi)])
                written.add(sep['task'].split('-')[0])
        rows.append(dict(question_id=key,task=sep['task'],final_id=final,canonical_path=a,variant_joined_path=v,
                         separate_rgb=mi.get('rgb'),separate_chm=mi.get('chm'),source_chm=vf.get('chm_path'),
                         source_rgb=vf.get('naip_path'),source_grid=vf.get('image_size'),source_field_diffs=diffs,
                         shared_field_diffs=stat_diffs,options_match=opt_same,gt_match=sep['gt']==raw['gt'],
                         question_match=sep['question']==raw['question'],canonical_matches_variant_png=ready and sha(REPO/a)==sha(REPO/v),
                         canonical_wh=dims[0] if dims else None,variant_joined_wh=dims[1] if dims else None,
                         separate_rgb_wh=dims[2] if dims else None,separate_chm_wh=dims[3] if dims else None,
                         canonical_panel_boxes=cc,variant_panel_boxes=vc,separate_rgb_panel_boxes=rc,separate_chm_panel_boxes=hc,
                         joined_vs_separate_rgb_crop_MAE=dr,joined_vs_separate_chm_crop_MAE=dh,all_files_readable=ready,
                         offline_order=[x[0] for x in logical],offline_image_paths=image_blocks,
                         offline_two_distinct=ready and image_blocks==files[2:] and sha(REPO/files[2])!=sha(REPO/files[3]),
                         runtime_resize_or_tiles='unavailable'))
    write_csv(out/'layout_input_manifest.csv',rows)
    return rows


def rebuild_gt(task, gt, h):
    a=h['A']
    if task=='L1-2':
        return 'T' if a>gt['threshold_T'] else 'F'
    if task=='L1-3':
        return ','.join(sorted(h,key=h.get,reverse=True)) if len(set(h.values()))==len(h) else 'TIE'
    if task=='L1-1':
        return 'ABCD'[sum(a>=t for t in (2,5,10))] if a>=0 else 'OUT_OF_DEFINED_BINS'
    return 'ABCD'[sum(abs(a-h['B'])>=t for t in (1,3,5))]


@lru_cache(maxsize=150)
def source_height(path):
    p=REPO/'data'/path
    if not p.is_file():
        return None
    with rasterio.open(p) as ds:
        return ds.read(1,masked=True).astype('float64').filled(np.nan)/100


def pixel_change(baseline,edited,rgb_box,chm_box):
    if baseline.size!=edited.size:
        return {'same_size':False}
    diff=(np.asarray(baseline)!=np.asarray(edited)).any(axis=2)
    ys,xs=np.where(diff)
    out={'same_size':True,'changed_pixels':int(diff.sum()),'bbox':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)] if len(xs) else []}
    for name,box in [('rgb',rgb_box),('chm',chm_box)]:
        if box:
            x0,y0,x1,y1=box
            out[f'{name}_changed_px']=int(diff[y0:y1,x0:x1].sum())
    if chm_box:
        out['right_of_chm_changed_px']=int(diff[:,chm_box[2]:].sum())
    return out


def flip(out,q,g):
    rows=[]
    samples=out/'flip_examples'
    samples.mkdir(exist_ok=True)
    written=set()
    for key in sorted(set.union(*(set(q[c]) for c in CF))):
        if not all(key in q[c] for c in CF):
            rows.append(dict(triplet_id=key,status='missing_member'))
            continue
        base=g['Baseline'][key]
        task=q['Baseline'][key]['task']
        record=dict(triplet_id=key,task=task)
        paths=[q[c][key]['images']['previews'] for c in CF]
        ready=all((REPO/p).is_file() for p in paths)
        images=list(map(image,paths)) if ready else []
        record['image_paths']=paths
        record['preview_wh']=[im.size for im in images]
        record['paths_distinct']=len(set(paths))==3
        record['same_question']=len({q[c][key]['question'] for c in CF})==1
        for c in CF:
            d=g[c][key]
            label=c.lower()
            record[f'{label}_gt']=q[c][key]['gt']
            h={x:float(d['height_'+x]) for x in d['roi']}
            record[f'{label}_heights_m']=h
            record[f'{label}_rule_gt']=rebuild_gt(task,d,h)
            record[f'{label}_legacy_bin_gt']='D' if task=='L1-1' and h['A']<0 else record[f'{label}_rule_gt']
            record[f'{label}_numeric_path']=d['chm_path']
        orig=source_height(base['chm_path'])
        base_h={k:float(orig[y,x]) for k,(x,y) in base['roi'].items()} if orig is not None else {}
        if any(not np.isfinite(v) for v in base_h.values()):
            base_h={}
        record['baseline_source_heights_m']=base_h
        record['baseline_raster_gt']=rebuild_gt(task,base,base_h) if base_h else None
        record['baseline_raster_heights_match']=bool(base_h) and all(abs(v-record['baseline_heights_m'][k])<.0051 for k,v in base_h.items())
        record['shared_roi']=all(g[c][key]['roi']==base['roi'] for c in CF)
        record['shared_options_threshold']=all(tuple(g[c][key].get(k) for k in ('options','threshold_T'))==tuple(base.get(k) for k in ('options','threshold_T')) for c in CF)
        record['shared_rgb_source']=all(g[c][key]['naip_path']==base['naip_path'] for c in CF)
        record['numeric_paths_same_as_baseline']=all(g[c][key]['chm_path']==base['chm_path'] for c in CF)
        record['flip_changes_gt']=record['flip_gt']!=record['baseline_gt']
        record['placebo_retains_gt']=record['placebo_gt']==record['baseline_gt']
        record['saved_values_match_all_gt']=all(record[f'{c.lower()}_gt']==record[f'{c.lower()}_rule_gt'] for c in CF)
        record['oracle_sync']='not_run'
        record['status']='insufficient_evidence' if record['saved_values_match_all_gt'] else 'issue_found'
        if images:
            boxes=rects(images[0])
            rgb,chm=boxes[:2] if len(boxes)>=2 else (None,None)
            record['baseline_panel_boxes']=boxes
            for c,im in zip(CF[1:],images[1:]):
                record.update({f'{c.lower()}_{k}':v for k,v in pixel_change(images[0],im,rgb,chm).items()})
            if task not in written or record['status']=='issue_found':
                montage(samples/f'{key}.png',[(f"{c}: GT {record[c.lower()+'_gt']}",im) for c,im in zip(CF,images)])
                written.add(task)
        rows.append(record)
    write_csv(out/'flip_input_manifest.csv',rows)
    return rows


def attach_cf_followup(out,rows,config):
    """Link the edit replays and aligned Oracle checks without changing the original GT."""
    if not config.get('cf_followup_summary'):
        return
    def table(path):
        with path.open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    replay_path=Path(config['cf_replay_summary']).with_name('replay_manifest.csv')
    oracle_path=Path(config['cf_followup_summary']).with_name('l1_oracle_input_audit.csv')
    replay={(r['question_id'],r['condition']):r for r in table(replay_path)}
    oracle={(r['question_id'],r['variant']):r for r in table(oracle_path)}
    for row in rows:
        key=row['triplet_id']
        for condition in ('flip','placebo'):
            r=replay.get((key,condition),{})
            row[f'{condition}_replayed_chm']=r.get('raster','')
            row[f'{condition}_edit_mask']=r.get('mask','')
            row[f'{condition}_replay_status']=r.get('status','unavailable')
        n=sum((key,condition.lower()) in oracle for condition in CF)
        row['oracle_sync']='all_three_version_inputs_verified' if n==3 else 'excluded_from_aligned_oracle' if not n else 'partial_version_coverage'
    write_csv(out/'flip_input_manifest.csv',rows)
