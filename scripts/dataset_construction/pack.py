"""Write validated R1 revision examples and the allow-listed inference inputs."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
from PIL import Image
from matplotlib.figure import Figure

from l5 import BUILD, CFG, KEYS, OSP, RULES, ROOT, shown_interval, sgf_interval, display_bounds, measure, qa_builder
from l5_assets import write_chm
from sources import jsonl, sha, write_json


@contextmanager
def native(module):
    names=[n for n in ('normalize_preview_png','normalize_preview_png_width_only') if hasattr(module,n)]
    with patch.multiple(module,**dict.fromkeys(names,lambda *args,**kwargs:None)):
        yield


def paint(function,path,extent=None):
    """Keep the exact canonical panel scale, including when the colorbar is blank."""
    fixed=[]
    original=Figure.savefig
    def savefig(fig,destination,*a,**kw):
        if isinstance(destination,(str,Path)) and Path(destination)==path:
            if extent is None:
                fig.canvas.draw()
                fixed.append(fig.get_tightbbox(fig.canvas.get_renderer()).padded(.1))
            kw['bbox_inches']=extent if extent is not None else fixed[0]
        return original(fig,destination,*a,**kw)
    with patch.object(Figure,'savefig',savefig):
        ticks=function()
    return ticks,extent if extent is not None else fixed[0]


def spec_for(task):
    shared={'protocol':'matched_measurement_v1','display_precision_decimals':6,'height_unit':'m','valid_chm':'finite valid source centimeters excluding 65535'}
    if task in ('L5-1','L5-2'):
        shared.update(region='each 256 by 256 candidate, NAIP warped to CHM grid',
              filter='optical valid & finite CHM & (NDVI > 0.20 for forest/shrubland; NDWI > 0.20 and NDVI < 0 and NIR < 0.25 for water)',
              mask_gate='at least 100 pixels and at least 5 percent of jointly valid pixels',statistic='arithmetic mean of selected CHM pixels')
    elif task=='L5-3':
        shared.update(region='each inner disk and each concentric annular ring, pixel center geometry on 1 m CHM grid',
              filter='optical valid & finite CHM; water exclusion independently uses optical valid pixels',
              statistic='inner mean, population standard deviation, fraction > open threshold; mean of ring means and threshold-exceedance rates across valid radii',
              R_set=np.linspace(OSP['R_out_min'],OSP['R_out_max'],OSP['K_R']).astype(int).tolist())
    else:
        shared.update(region={'L1-1':'marked point','L2-3':'four quadrants of marked ROI','L3-2':'ordered CHM transect summaries','L4-1':'four candidate rectangles and query patch'}[task],
                      filter='as computed by existing generator and Oracle',statistic='task-specific original geometry facts',
                      display_precision_decimals='original per-field Oracle format')
    return shared


def record(case,decision,qid):
    task=case.task
    if task=='L5-3':
        ev={'roi':{'r_in':OSP['r_in'],'r_out_range':[OSP['R_out_min'],OSP['R_out_max']],
                   'centers_rc':{k:[int(v[1]),int(v[0])] for k,v in case.centers.items()},'coordinate_order':'col,row'},
            'metrics':decision['measurements'],'candidate_states':decision['candidate_states'],'stability':{'mean_margin':decision['margin']}}
        tile=case.tiles['only']
    else:
        ev={'per_option_paths':{'image_size':[256,256]},'per_option':{}}
        for k,x in case.tiles.items():
            alias=k if task=='L5-1' else {'A':'up','B':'low'}[k]
            ev['per_option_paths'][alias]=dict(chm_path=x['source'],naip_path=x['naip'])
            state=dict(decision['candidate_states'][k],lc=case.classes[k],land_cover=case.classes[k],mean_h_m=decision['measurements'][k])
            ev['per_option'][k]=state
        ev['target']=dict(x=case.target,T_range_m=list(sgf_interval(case.target))) if task=='L5-1' else case.target
        ev['rgb_hist_cosine']=decision['rgb_similarity']
        tile=case.tiles[decision['gt']]
    options=[dict(key=k,text=k if task!='L5-2' else {'A':'Up','B':'Bottom'}[k]) for k in KEYS[task]]
    return dict(id=qid,task=task,chm_path=tile['source'],naip_path=tile['naip'],gt=decision['gt'],image_size=[256,256],
                options=options,evidence_gt=ev,measurement_spec=spec_for(task),source_ids=case.sources,
                candidate_sampling_protocol='competitive_v1' if case.competitive else 'original_v1',task_rule_version='frozen_l5_20261123',
                original_question_id=case.original_id,baseline_origin=case.origin,review_status='pending_human_review',input_changed=True)


def question(task,row,templates,seed):
    q=qa_builder.format_question(task,row,templates[task],'en',random.Random(seed))
    opts=qa_builder.translate_options(row.get('options',[]),'en')
    if opts:
        q+=' '+' '.join(f"{item['key']}. {item['text']}" for item in opts)
    return q


def render(case,path,bounds,cmap='terrain',colorbar_mode='normal',fixed_ticks=None,multi=False):
    vmin,vmax=bounds
    kw=dict(show_colorbar=True,no_title=False,cmap=cmap,colorbar_mode=colorbar_mode,fixed_ticks=fixed_ticks)
    if multi:
        kw.update(multi_rgb_path=path.with_name('rgb.png'),multi_chm_path=path.with_name('chm.png'))
    with native(BUILD):
        if case.task=='L5-1':
            return BUILD.render_preview_l5_1({k:a['rgb'] for k,a in case.tiles.items()},{k:a['chm'] for k,a in case.tiles.items()},vmin,vmax,path,**kw)
        if case.task=='L5-2':
            a,b=case.tiles['A'],case.tiles['B']
            return BUILD.render_preview_l5_2(a['rgb'],a['chm'],b['rgb'],b['chm'],vmin,vmax,path,**kw)
        a=case.tiles['only']
        return BUILD.render_preview_l5_3(a['rgb'],a['chm'],case.centers,OSP['r_in'],vmin,vmax,path,**kw)


VARIANTS={'viridis':('viridis','normal'),'gray':('gray','normal'),'turbo':('turbo','normal'),
          'legend2':('terrain','blank'),'legend3_1':('terrain','tick_shift_plus2'),
          'legend3_2':('terrain','tick_scale_x1_5'),'legend3_3':('terrain','tick_scale_x2')}


def mention(facts,digits):
    return '[ORACLE_CHM]\n'+'\n'.join(f"{k}: "+', '.join(f'{name}={value:.{digits}f}' for name,value in fields.items()) for k,fields in facts.items())


def assets(case,decision,edits,directory,options,text,qid,bounds,variants=False):
    from dataclasses import replace
    directory.mkdir(parents=True,exist_ok=False)
    copied={}
    true_sources=case.sources
    for key,tile in case.tiles.items():
        a=dict(tile)
        finite=np.isfinite(a['chm'])
        if key in edits:
            new=directory/f'{key}_numeric_chm.tif'
            reread=write_chm(new,a['chm'],a['source'])
            assert np.array_equal(finite,np.isfinite(reread))
            assert np.isfinite(reread).any() and np.nanmin(reread)>=0 and np.nanmax(reread)<655.35
            a.update(chm=reread,source=str(new))
        mask=edits[key]['mask'] if key in edits else np.zeros_like(finite)
        support_mask=np.zeros_like(finite)
        if case.task!='L5-3':
            _,support_mask,_=RULES.mean_and_mask(a,case.classes[key],case.task)
        np.savez_compressed(directory/f'{key}_masks.npz',finite_chm=finite,optical_valid=a['valid']==1,edited=mask,
                           measurement_support=support_mask)
        if case.task=='L5-3':
            field={}
            for label,coord in case.centers.items():
                field[f'{label}_inner']=BUILD.circle_mask(256,256,coord,OSP['r_in'])
                for radius in np.linspace(OSP['R_out_min'],OSP['R_out_max'],OSP['K_R']).astype(int):
                    field[f'{label}_ring_{radius}']=BUILD.ring_mask(256,256,coord,OSP['r_in'],int(radius))
            np.savez_compressed(directory/'osp_domains.npz',**field)
        copied[key]=a
    stored=replace(case,tiles=copied)
    checked,reason=measure(stored,options['oracle_decimals'])
    if checked!=decision:
        raise ValueError(f'{qid}: measurement changed after GeoTIFF roundtrip ({reason})')
    row=record(stored,checked,qid)
    row.update(source_ids=true_sources,checks='machine_validated',original_source_paths={k:v['source'] for k,v in case.tiles.items()},
               parameter_sha256=options['parameters_sha256'],display_bounds_m=list(bounds),
               edit_metrics={k:{name:value for name,value in log.items() if name!='mask'} for k,log in edits.items()})
    row['asset_sha256']={k:{'chm':sha(a['source']),'naip':sha(a['naip']),'masks':sha(directory/f'{k}_masks.npz')} for k,a in copied.items()}
    img=directory/'raw.png';ticks,extent=paint(lambda:render(stored,img,bounds,multi=True),img)
    variant_assets={}
    if variants:
        for name,(cmap,mode) in VARIANTS.items():
            vpath=directory/f'{name}.png'
            paint(lambda:render(stored,vpath,bounds,cmap,mode,ticks if cmap=='terrain' else None),vpath,extent)
            variant_assets[name]=str(vpath)
    paths=dict(previews=str(img));multi=dict(rgb=str(directory/'rgb.png'),chm=str(directory/'chm.png'))
    for key,p in paths.items()|multi.items():
        with Image.open(p) as im:
            row.setdefault('render_sizes',{})[key]=list(im.size)
        row.setdefault('image_sha256',{})[key]=sha(p)
    q=dict(question_id=qid,task=case.task,question=text,gt=row['gt'],images=paths,multi_image=multi,image_size=[256,256])
    for p in variant_assets.values():
        with Image.open(p) as v:
            assert list(v.size)==row['render_sizes']['previews']
    o=dict(q,oracle_chm=checked['facts'],oracle_prompt=mention(checked['facts'],options['oracle_decimals']))
    result=dict(gt=row,raw=q,oracle=o,variants=variant_assets,directory=str(directory))
    write_json(directory/'gt.json',row)
    write_json(directory/'input.json',q)
    write_json(directory/'oracle.json',o)
    return result


def task_files(root,rows,variant_folder='qa'):
    by={}
    for obj in rows:
        by.setdefault(obj['task'],[]).append(obj)
    for task,rs in by.items():
        q=f'QA_{task.replace("-","_")}.jsonl'
        jsonl(root/variant_folder/q,rs)


def allowed_request(row,condition):
    icons={'Raw':[row['images']['previews']], 'image_first':[row['images']['previews']],
           'RGB-only':[row.get('multi_image',{}).get('rgb')],
           'separate':[row.get('multi_image',{}).get(k) for k in ('rgb','chm')], 'Oracle':[row['images']['previews']]}
    text=row['question']+('\n'+row['oracle_prompt'] if condition=='Oracle' else '')
    if not all(icons[condition]):
        raise ValueError(f'Incomplete {condition} media for {row["question_id"]}')
    return {'question_id':row['question_id'],'text':text,'image_paths':icons[condition],
            'image_first':condition in ('image_first','separate')}
