"""Compare vegetation-shaped supports against the fixed rectangular edit."""
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from repair_support import ROOT,read,read_jsonl,write_json
import l5
from l5 import Case,KEYS,RULES,open_tile,measure
import run as legacy_run
from run import triplet
from pack import qa_builder

PARENT='isprs_templates_v4_20261125'
PILOT='experiments/natural_support_v2_20261125'
EXAMPLES=('l5_1_cf_old_region_clean_00001','l5_1_cf_epa54_clean_00012',
          'l5_2_cf_old_00004','l5_2_cf_epa54_clean_00003')
PARAMS=dict(method='vegetation_patch_v1',density_sigma_px=2.0,density_threshold=0.35,min_component_pixels=64,
            feather_px=8,outer_border_inset_px=0,buffer_px=0)
BUFFER_CANDIDATES=(0,3,6)


def load_case(row):
    g=read(row['versions']['baseline']['gt_path'])
    ev=g['evidence_gt'];tiles={};classes={}
    for k in KEYS[row['task']]:
        alias=k if row['task']=='L5-1' else {'A':'up','B':'low'}[k]
        p=ev['per_option_paths'][alias]
        tiles[k]=open_tile(p['chm_path'],p['naip_path'])
        classes[k]=ev['per_option'][k]['lc']
    return Case(row['task'],row['target'],tiles,classes,original_id=row.get('original_question_id'),
                original_gt=row['baseline_gt'],origin=row['baseline_origin'])


def vegetation_domain(tile,land_cover,task,params=PARAMS):
    _,mask,_=RULES.mean_and_mask(tile,land_cover,task)
    return spatial_domain(mask,tile,params)


def spatial_domain(mask,tile,params=PARAMS):
    density=ndimage.gaussian_filter(mask.astype(np.float32),sigma=params['density_sigma_px'],mode='nearest')
    proposed=density>=params['density_threshold']
    components,n=ndimage.label(proposed,np.ones((3,3),dtype=np.int8))
    counts=np.bincount(components.ravel(),minlength=n+1)
    accepted=counts>=params['min_component_pixels']
    accepted[0]=False
    region=accepted[components]
    radius=params['buffer_px']
    if radius:
        axis=np.arange(-radius,radius+1)
        disk=axis[:,None]**2+axis[None,:]**2<=radius**2
        region=ndimage.binary_dilation(region,structure=disk)
    return region & (tile['valid']==1) & np.isfinite(tile['chm'])


def edit(case,base,cfg,desired_flip=None,params=PARAMS):
    masks={t['source']:vegetation_domain(t,case.classes[k],case.task,params) for k,t in case.tiles.items()}
    def domain(tile,_):
        return masks[tile['source']]
    order=list(KEYS[case.task])
    if desired_flip:
        order=[base['gt'],desired_flip]+[k for k in order if k not in (base['gt'],desired_flip)]
    with patch.object(l5,'base_support',domain),patch.dict(KEYS,{case.task:order}):
        edited=l5.chip_edit(case,base,cfg)
    return edited,masks


def run():
    root=ROOT/'outputs/dataset_builds';parent=root/PARENT;out=root/PILOT
    out.mkdir(parents=True,exist_ok=True)
    cfg=read(parent/'config_snapshot/frozen.json')
    write_json(out/'support_config.json',dict(PARAMS,buffer_candidates_px=BUFFER_CANDIDATES,
              base_edit_config=cfg['edit'],parent=PARENT,role='small_sample_validation'))
    originals={r['triplet_id']:r for r in read_jsonl(parent/'cf_triplet_manifest.jsonl')}
    templates=qa_builder.load_templates(ROOT/cfg['template'])
    results=[];success=[]
    for qid in EXAMPLES:
        row=originals[qid];case=load_case(row)
        base,reason=measure(case,cfg['oracle_decimals'])
        assert base and base['gt']==row['baseline_gt'],(qid,reason)
        for buffer_px in BUFFER_CANDIDATES:
            params=dict(PARAMS,buffer_px=buffer_px)
            edited,masks=edit(case,base,cfg,row['flip_gt'],params)
            if edited is not None:break
        if edited is None:
            results.append(dict(id=qid,task=case.task,success=False,reason='original_amplitude_and_matching_constraints_unsatisfied'))
            print('Organic support failed',qid,flush=True)
            continue
        same_flip=edited[0][1]['gt']==row['flip_gt']
        assert edited[0][1]['gt']!=base['gt'] and edited[1][1]['gt']==base['gt']
        new_id=qid+'_natural_pilot'
        stem=row['versions']['baseline']['raw']['question']
        with patch.object(legacy_run,'question',lambda *args:stem):
            result=triplet(case,base,edited,cfg,cfg['seed'],new_id,templates,out,row['region_id'],'vegetation_patch')
        result.update(original_triplet_id=qid,role='small_sample_validation',support_method=PARAMS['method'],support_params=params)
        logs={variant:{k:{field:v for field,v in metric.items() if field in ('pixels','max_abs_m','total_abs_m')}
                       for k,metric in result['versions'][variant]['metrics'].items()} for variant in ('flip','placebo')}
        entry=dict(id=qid,new_id=new_id,task=case.task,success=True,same_flip_candidate=same_flip,
                   baseline_gt=base['gt'],flip_gt=edited[0][1]['gt'],placebo_gt=edited[1][1]['gt'],
                   support_pixels={k:int(masks[t['source']].sum()) for k,t in case.tiles.items()},support_params=params,metrics=logs)
        results.append(entry);success.append(result)
        print('Organic support passed',qid,base['gt'],edited[0][1]['gt'],'matched original winner',same_flip,flush=True)
    write_json(out/'results.json',results)
    from sources import jsonl
    jsonl(out/'cf_triplet_manifest.jsonl',success)
    print('Organic support validation',len(success),'/',len(EXAMPLES),flush=True)


if __name__=='__main__':run()
