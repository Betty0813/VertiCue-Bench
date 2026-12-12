"""Prioritize optical retrieval for potential C responses using staged CHM only."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio

from sources import ROOT, options

sys.path.insert(0, str(ROOT / 'scripts'))
from gt_l3_build import SLOPE_MARGIN


def rough_slope(m, valid, axis):
    counts = valid.sum(axis=axis)
    good = counts > 0
    x = np.flatnonzero(good)
    y = m.sum(axis=axis)[good] / counts[good]
    if len(x) < 10:
        return np.inf
    d = x - x.mean()
    return abs((d @ y) / (d @ d)) / 100


def select(cfg, region):
    cache = ROOT / cfg['out_root'] / 'source_cache' / region
    index = pd.read_csv(cache / 'official_index_window.csv')
    candidates = []
    for row in index.itertuples(index=False):
        if row.land_cover in (21, 82) and (row.land_cover == 21 or not cfg['include_crops']):
            continue
        chm, naip = (cache / 'rasters' / x for x in (row.chm, row.naip))
        if not chm.is_file() or naip.is_file():
            continue
        with rasterio.open(chm) as ds:
            arr = ds.read(1)
        valid = arr != 65535
        values = np.where(valid, arr, 0)
        slopes = [rough_slope(values, valid, a) for a in (0, 1)]
        if min(slopes) < SLOPE_MARGIN:
            candidates.append((min(slopes), row.naip))
    path = cache / 'trend_naip_targets.txt'
    paths = [p for _, p in sorted(candidates)[:128]]
    path.write_text('\n'.join(paths) + '\n')
    print('Potential native CHM trends', len(candidates), 'NAIP requests', len(paths), 'slope threshold', SLOPE_MARGIN, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=ROOT / 'configs/dataset_build.yaml')
    parser.add_argument('--region', default='epa54')
    args = parser.parse_args()
    select(options(args.config), args.region)
