"""Shared raster and measurement helpers for L5 dataset construction."""

import json
import sys

import numpy as np
import rasterio

from sources import ROOT

DATA = ROOT / "data"
sys.path[:0] = [str(ROOT / "scripts/l5_semantic_audit"), str(ROOT / "scripts")]
from original import OriginalRules
from gt_l1_build import _feather_weight
import build_wildbench_qa as qa_builder

CFG = json.loads((ROOT / "configs/l5_config.jsonl").read_text())
RULES = OriginalRules(ROOT, CFG)
BUILD = RULES.module
WATER = CFG["L5_4"]["water"]


def pair_for(row,key):
    if key=='only':
        return row
    paths=row['evidence_gt']['per_option_paths']
    return paths[key if key in paths else {'A':'up','B':'low'}[key]]

def arrays(paths):
    chm, ds=BUILD.read_chm_meters(DATA/paths['chm_path'])
    try:
        rgb,v,nir,g=BUILD.read_naip_rgbn_mask_warp_to_chm(DATA/paths['naip_path'],ds)
    finally:
        ds.close()
    return dict(chm=chm,rgb=rgb,valid=v,nir=nir,g=g,source=str(DATA/paths['chm_path']))

def write_chm(path,meters,original):
    with rasterio.open(original) as source:
        meta=dict(source.profile)
    meta.update(count=1,dtype='uint16',nodata=65535,compress='deflate')
    raw=np.where(np.isfinite(meters),np.rint(meters*100),65535).astype('uint16')
    with rasterio.open(path,'w',**meta) as ds:
        ds.write(raw,1)
    chk,ds=BUILD.read_chm_meters(path)
    ds.close()
    assert np.array_equal(np.isnan(chk),np.isnan(meters)) and np.allclose(chk,meters,atol=.0001,equal_nan=True)
    return chk
