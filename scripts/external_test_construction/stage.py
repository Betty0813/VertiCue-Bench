"""Stage candidate pools for the independent test set using the frozen task builders."""
import argparse
import contextlib
from collections import Counter
import importlib
import inspect
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/dataset_construction'))
from sources import jsonl, options, read_jsonl, write_json
from pack import qa_builder

DEFAULT = ROOT/'configs/external_v2.yaml'
BUILD_CONFIG = ROOT/'configs/dataset_build.yaml'
RENDER = {
    'L1-1':'render_preview','L1-2':'render_preview','L1-3':'render_preview','L1-4':'render_preview',
    'L2-1':'render_preview_l2','L2-2':'render_preview_l2','L2-3':'render_preview_l2_quadrant','L2-4':'render_preview_l2',
    'L3-1':'render_preview_l3_quadrant','L3-2':'render_preview_l3_no_roi','L3-3':'render_preview_l3_quadrant',
    'L4-1':'render_preview_l4_1','L4-2':'render_preview_l4_2','L4-3':'render_preview_l4_3',
}


def settings(path):
    cfg = json.loads(path.read_text(encoding='utf-8'))
    base = ROOT/'outputs/dataset_builds'
    parent, out = (base/cfg[key] for key in ('parent_version','dataset_version'))
    assert parent != out
    snapshot = parent/'config_snapshot/frozen.json'
    base_cfg = options(snapshot if snapshot.is_file() else BUILD_CONFIG)
    if base_cfg['version'] != cfg['parent_version']:
        raise ValueError(f"The candidate-pool configuration must match {cfg['parent_version']}.")
    assert cfg['source_cap'] == base_cfg['external_source_cap']
    return cfg, base_cfg, parent, out


def before(parent):
    generated = parent/'external/external_manifest.jsonl'
    if not generated.is_file():
        generated = parent/'external_manifest.jsonl'
    if not generated.is_file():
        raise FileNotFoundError(
            f"Generate the seed external pool at {parent} with "
            "scripts/dataset_construction/run.py --stage external before staging candidates."
        )
    return read_jsonl(generated)


def source_rows(cfg, base_cfg, parent):
    cache = ROOT/base_cfg['out_root']/'source_cache'/cfg['region']
    refs = [cache/'sources.jsonl', *sorted((parent/'source_manifests').glob(cfg['region']+'*.jsonl'))]
    known = {}
    for f in refs:
        if not f.is_file():
            continue
        for row in read_jsonl(f):
            assert row['region_id'] == cfg['region']
            if not base_cfg.get('external_require_full_chm') or row['chm_valid']==1.0:
                known[row['source_id']] = row
    if not known:
        raise FileNotFoundError(f"No source pairs found under {cache}. Run sources.py first.")
    return list(known.values())


def gt_key(value, task):
    return str(qa_builder.translate_gt_for_judgment(value,task,'en'))


def pathify(path):
    return str((ROOT/path).resolve())


def gt_references(gt, by_chm):
    p = gt['chm_path']
    paths = list(p.values()) if isinstance(p,dict) else [p]
    return list(dict.fromkeys(by_chm[pathify(x)] for x in paths))


def stage(cfg, base_cfg, parent, out, tasks=None, round_num=1):
    old = before(parent)
    sources = source_rows(cfg,base_cfg,parent)
    out.mkdir(parents=True,exist_ok=True)
    only = tasks or [t for t in cfg['task_order'] if t in RENDER and sum(x['task']==t for x in old)<cfg['quotas'][t]]
    by_chm = {pathify(r['chm_path']):r['source_id'] for r in sources}
    for task in only:
        build_task(cfg,base_cfg,out,task,round_num,sources,by_chm)


def build_task(cfg, base_cfg, out, task, round_num, sources, by_chm):
    work = out/'candidate_work'/f'round_{round_num}'/task
    work.mkdir(parents=True,exist_ok=False)
    generation_log = work/'legacy_generation.log'
    rng = random.Random(cfg['seed'] + round_num)
    pairs = [(Path(s['chm_path']),Path(s['naip_path'])) for s in sources]
    rng.shuffle(pairs)
    code = task.lower().replace('-','_')
    mod = importlib.import_module('gt_l'+task[1]+'_build')
    renderer = RENDER[task]
    sig = inspect.signature(getattr(mod,renderer))

    def capture(*args, **kwargs):
        given = dict(sig.bind(*args,**kwargs).arguments)
        path = Path(given.pop('out_path'))
        given.pop('multi_rgb_path',None)
        given.pop('multi_chm_path',None)
        arrays = {k:given.pop(k) for k in list(given) if isinstance(given[k],np.ndarray)}
        np.savez(work/f'{path.stem}.npz',**arrays)
        write_json(work/f'{path.stem}.render.json',given)

    count = cfg['candidate_pool'].get(task,cfg['candidate_pool']['default'])
    args = [pairs,ROOT,work]
    if task == 'L4-3':
        with (ROOT/base_cfg['parameters']).open() as f:
            args.append(json.load(f)['L5_2'])
    args += [count,cfg['seed']+round_num,False]
    # Within a single legacy pass L4-3 repeatedly reads the same immutable pairs.
    # Cache only TIFF/optical data, leaving comparison and trial order to the generator.
    with contextlib.ExitStack() as stack, generation_log.open('w',encoding='utf-8') as logs:
        stack.enter_context(contextlib.redirect_stdout(logs))
        stack.enter_context(patch.object(mod,renderer,capture))
        if task=='L3-1':
            from peak_graph import bounded_search
            stack.enter_context(patch.object(mod,'_two_largest_peak_clusters',bounded_search(mod)))
        for name in dir(mod):
            if name.startswith(('render_debug','_render_debug','render_trend_debug')):
                stack.enter_context(patch.object(mod,name,lambda *args,**kwargs:None))
        if task=='L4-3':
            fn = mod.read_naip_warp_to_chm
            ready = {}
            def cached(naip, ds):
                k = (str(naip),ds.name)
                if k not in ready:
                    ready[k] = fn(naip,ds)
                return ready[k]
            stack.enter_context(patch.object(mod,'read_naip_warp_to_chm',cached))
        getattr(mod,'build_'+code)(*args)
    rs = read_jsonl(work/f'gt_{code}.jsonl')
    n = Counter()
    for row in rs:
        assert (work/f"{row['id']}.npz").exists(), (task,row['id'])
        row['source_ids'] = gt_references(row,by_chm)
        n[gt_key(row['gt'],task)] += 1
    jsonl(work/'pool.jsonl',rs)
    write_json(work/'candidate_yield.json',dict(task=task,source_pairs=len(pairs),sample_budget=count,valid_candidates=len(rs),answers=dict(n)))
    print(task,len(rs),len({s for r in rs for s in r['source_ids']}),dict(n) if task!='L1-3' else f'{len(n)} distinct rankings',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=DEFAULT)
    p.add_argument('--tasks',nargs='+')
    p.add_argument('--round',type=int,default=1)
    a=p.parse_args()
    stage(*settings(a.config),a.tasks,a.round)
