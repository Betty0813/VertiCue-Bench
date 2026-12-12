"""Small OSP comparison: scene patches with a continuous ROI boundary fade."""
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from repair_support import ROOT,read,read_jsonl,write_json,jsonl
from natural_support_pilot import PARAMS,PARENT,PILOT,vegetation_domain
import l5
import run as legacy_run
from l5 import Case,OSP,RULES,open_tile,measure
from run import triplet
from pack import qa_builder

SUBDIR='osp_natural_v2'
SUPPORT_PARAMS=dict(PARAMS,method='vegetation_patch_soft_roi_v1',buffer_px=3)
EXAMPLES=('l5_3_cf_old_00013','l5_3_cf_epa54_clean_00002')
UNSUITABLE=('l5_3_cf_old_region_clean_00003',)


def source_class(parent,region,source_id):
    path=parent/'source_manifests'/f'{region}.jsonl'
    for row in read_jsonl(path):
        if row['source_id']==source_id:
            return row['land_cover_name']
    raise ValueError(f'No source metadata for {source_id}')


def load_case(row,parent):
    g=read(row['versions']['baseline']['gt_path']);roi=g['evidence_gt']['roi']
    tile=open_tile(g['chm_path'],g['naip_path'])
    centers={key:(xy[1],xy[0]) for key,xy in roi['centers_rc'].items()}
    lc=source_class(parent,row['region_id'],row['source_ids'][0])
    return Case('L5-3',row['target'],{'only':tile},{'only':lc},centers,
                original_id=row.get('original_question_id'),original_gt=row['baseline_gt'],
                origin=row['baseline_origin'],competitive=True)


def edit(case,base,mode,cfg):
    a=case.tiles['only']
    # The optical vegetation mask only selects editable pixels. OSP labels and
    # water/height decisions continue to use their original evaluators.
    vegetation=vegetation_domain(a,'forest','L5-1',SUPPORT_PARAMS)
    original_support=l5.support
    support_stats=[]
    def support(tile,domain,edit_config):
        # Follow scene patches, fading across the ROI boundary instead of
        # trimming every patch to a circular outline. Scoring ROIs stay fixed.
        distance=ndimage.distance_transform_edt(~domain)
        radius=edit_config['feather_px']
        gate=np.where(distance<radius,.5*(1+np.cos(np.pi*np.minimum(distance/radius,1))),0.)
        weight=original_support(tile,vegetation,edit_config)*gate
        selected=weight>0
        support_stats.append(dict(geometric_pixels=int(domain.sum()),vegetation_pixels=int(selected.sum()),
                                 outside_geometric_pixels=int((selected&~domain).sum())))
        return weight
    with patch.object(l5,'support',support):
        revised=l5.osp_edit(case,base,mode,cfg)
    return revised,support_stats


def main():
    root=ROOT/'outputs/dataset_builds';parent=root/PARENT;out=root/PILOT/SUBDIR
    out.mkdir(parents=True,exist_ok=True)
    cfg=read(parent/'config_snapshot/frozen.json')
    rows={r['triplet_id']:r for r in read_jsonl(parent/'cf_triplet_manifest.jsonl')}
    chosen=[rows[qid] for qid in EXAMPLES]
    templates=qa_builder.load_templates(ROOT/cfg['template'])
    manifest=out/'cf_triplet_manifest.jsonl'
    successes=read_jsonl(manifest) if manifest.exists() else []
    prior=out/'results.json'
    results={r['id']:r for r in read(prior)} if prior.exists() else {}
    for previous in successes:
        previous['support_params']['method']=SUPPORT_PARAMS['method']
        results[previous['original_triplet_id']]['support_params']['method']=SUPPORT_PARAMS['method']
    for row in chosen+[rows[qid] for qid in UNSUITABLE]:
        if any(r['original_triplet_id']==row['triplet_id'] for r in successes):continue
        case=load_case(row,parent);base,why=measure(case,cfg['oracle_decimals'])
        assert base and base['gt']==row['baseline_gt'],(row['triplet_id'],why)
        revised,stats=edit(case,base,row['edit_mode'],cfg)
        if revised is None:
            results[row['triplet_id']]=dict(id=row['triplet_id'],region=row['region_id'],mode=row['edit_mode'],success=False,
                                reason='No valid flip and matched placebo under frozen rules',support_stats=stats)
            print('OSP natural support failed',row['triplet_id'],flush=True)
            continue
        if row['triplet_id'] in UNSUITABLE:
            raise AssertionError('Previously unsuitable control now passes; inspect before exporting')
        assert revised[0][1]['gt']==row['flip_gt'] and revised[1][1]['gt']==row['baseline_gt']
        qid=row['triplet_id']+'_natural_osp_soft_pilot'
        stem=row['versions']['baseline']['raw']['question']
        with patch.object(legacy_run,'question',lambda *args:stem):
            new=triplet(case,base,revised,cfg,cfg['seed'],qid,templates,out,row['region_id'],row['edit_mode'])
        params=dict(SUPPORT_PARAMS,roi_boundary_fade_px=cfg['edit']['feather_px'])
        new.update(original_triplet_id=row['triplet_id'],role='small_sample_validation',support_method='vegetation_patch_soft_roi_v1',
                   support_params=params)
        successes.append(new)
        results[row['triplet_id']]=dict(id=row['triplet_id'],new_id=qid,region=row['region_id'],mode=row['edit_mode'],
                            success=True,support_params=params,support_stats=stats,
                            baseline_gt=new['baseline_gt'],flip_gt=new['flip_gt'],placebo_gt=new['placebo_gt'])
        print('OSP natural support passed',row['triplet_id'],new['baseline_gt'],new['flip_gt'],new['placebo_gt'],flush=True)
    jsonl(out/'cf_triplet_manifest.jsonl',successes)
    write_json(out/'results.json',list(results.values()))
    write_json(out/'support_config.json',dict(SUPPORT_PARAMS,
          domain='fixed optical vegetation patches, weighted by continuous fade outside original editable OSP domains',
          roi_boundary_fade_px=cfg['edit']['feather_px'],scoring_roi='unchanged',examples=EXAMPLES,
          unsuitable_controls=UNSUITABLE,base_edit_config=cfg['edit'],role='small_sample_validation'))
    print('OSP natural validation',len(successes),'/',len(chosen),flush=True)


if __name__=='__main__':main()
