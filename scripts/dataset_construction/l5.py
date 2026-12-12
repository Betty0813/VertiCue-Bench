"""Fixed-candidate L5 verification and bounded numeric counterfactual edits."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

ROOT=Path(__file__).resolve().parents[2]
from l5_assets import BUILD, CFG, RULES, WATER, arrays, pair_for, qa_builder, _feather_weight
from source_inventory import source_stem

KEYS={'L5-1':'ABCD','L5-2':'AB','L5-3':'ABC'}
RANGE=CFG['L5_1']['T_range']
OSP=CFG['L5_4']
TARGET_DISPLAY={'forest':'forest','shrubland':'shrubland','water':'water'}
NATURAL=json.loads((ROOT/'configs/counterfactual_natural_v5.yaml').read_text(encoding='utf-8'))


@dataclass
class Case:
    task: str
    target: str
    tiles: dict
    classes: dict
    centers: dict | None = None   # Internal [row, col].
    original_id: str | None = None
    original_gt: str | None = None
    origin: str = 'new_combination'
    competitive: bool = False

    @property
    def sources(self):
        return sorted({source_stem(v['source']) for v in self.tiles.values()})


def open_tile(chm, naip):
    tile=arrays(dict(chm_path=str(chm),naip_path=str(naip)))
    tile['naip']=str(naip)
    return tile


def old_case(task,row):
    ev=row['evidence_gt']
    field='lc' if task=='L5-1' else 'land_cover'
    candidates={k:open_tile(ROOT/'data'/pair_for(row,k)['chm_path'],ROOT/'data'/pair_for(row,k)['naip_path']) for k in KEYS[task]}
    target=ev['target']['x'] if task=='L5-1' else ev['target']
    return Case(task,target,candidates,{k:ev['per_option'][k][field] for k in candidates},
                original_id=row['id'],original_gt=row['gt'],origin='existing_benchmark')


def sgf_interval(target):
    r=RANGE[target]
    return r['T_low'],r['T_high']


def shown_interval(target):
    return tuple(qa_builder.round_to_nearest_half(x) for x in sgf_interval(target))


def hist(tile):
    if 'hist' not in tile:
        tile['hist']=BUILD.rgb_hist_feature(tile['rgb'],bins=8)
    return tile['hist']


def measure(case,decimals):
    keys=KEYS[case.task]
    if case.task=='L5-3':
        return measure_osp(case,decimals)
    means={}
    for k in keys:
        a=case.tiles[k]
        m=BUILD.compute_mean_h_for_land_cover(a['chm'],a['rgb'],a['nir'],a['g'],a['valid'],case.classes[k],RULES.mean_configs[case.task])
        if m is None:
            return None,'mask_quality'
        means[k]=float(m)
    facts={k:{'filtered_mean_height_m':round(x,decimals)} for k,x in means.items()}
    if case.task=='L5-1':
        st={k:RULES.sgf_option(case.classes[k],x,case.target,RANGE) for k,x in means.items()}
        a,b=shown_interval(case.target)
        for k,x in means.items():
            printed=facts[k]['filtered_mean_height_m']
            states=(st[k]['cond_geo'],a<=x<=b,a<=printed<=b,RULES.sgf_option(case.classes[k],printed,case.target,RANGE)['cond_geo'])
            if len(set(states))!=1:
                return None,'sgf_display_or_rounding_disagreement'
        wins=[k for k,v in st.items() if v['ok']]
        if len(wins)!=1:
            return None,'sgf_nonunique'
        w=wins[0]
        lo,hi=sgf_interval(case.target)
        guard=CFG['L5_1']['delta_in']
        if not lo+guard<=means[w]<=hi-guard:
            return None,'sgf_winner_buffer'
        if not any(v['cond_sem'] and not v['cond_geo'] for k,v in st.items() if k!=w):
            return None,'sgf_distractor'
        sim=max(BUILD.cosine_sim(hist(case.tiles[w]),hist(case.tiles[k])) for k in keys if k!=w)
        if sim<CFG['L5_1']['S_rgb']:
            return None,'sgf_rgb_similarity'
    else:
        st={k:RULES.cmd_classify(case.classes[k],means[k]) for k in keys}
        if any(s is None for s in st.values()):
            return None,'cmd_transition_or_type'
        for k in keys:
            printed=RULES.cmd_classify(case.classes[k],facts[k]['filtered_mean_height_m'])
            if not printed or printed['type']!=st[k]['type']:
                return None,'cmd_rounding'
        wins=[k for k,v in st.items() if v['type']==case.target]
        if len(wins)!=1:
            return None,'cmd_nonunique'
        w=wins[0]
        sim=BUILD.cosine_sim(*[hist(case.tiles[k]) for k in keys])
        if sim<CFG['L5_3']['S_rgb_pair']:
            return None,'cmd_rgb_similarity'
    return dict(gt=w,facts=facts,measurements=means,candidate_states=st,rgb_similarity=float(sim)),'ok'


def water_signals(tile):
    valid=tile['valid']==1
    nir=tile['nir']
    ndwi=BUILD.ndwi(tile['g'],nir)
    return valid,np.mean([(ndwi>t)&(nir<WATER['t_nir'])&valid for t in WATER['T_ndwi']],axis=0)


def measure_osp(case,decimals):
    a=case.tiles['only']
    rin=OSP['r_in']
    roi=dict(r_in=rin,r_out_range=[OSP['R_out_min'],OSP['R_out_max']],centers_rc=case.centers)
    water={}
    for k,coord in case.centers.items():
        inner=BUILD.circle_mask(256,256,coord,rin)
        if min(float((a['valid'][inner]==1).mean()),float(np.isfinite(a['chm'][inner]).mean()))<.95:
            return None,'osp_validity'
        water[k]=BUILD.water_frac_in_circle(a['rgb'],a['nir'],a['g'],a['valid'],coord,rin,WATER['T_ndwi'],WATER['t_nir'])
    if any(x is None for x in water.values()):
        return None,'osp_water_missing'
    dry=[k for k,v in water.items() if v<=WATER['P_water_ok']]
    trap=max(water,key=water.get)
    if water[trap]<WATER['P_water_trap'] or (len(dry)<2 if case.competitive else not dry):
        return None,'osp_candidate_water_composition'
    m=RULES.osp_geometry(a,roi,water)
    if len(m)!=3:
        return None,'osp_metrics'
    score=RULES.osp_score(m,WATER['P_water_hard'])
    features=('in_mean','in_std','in_frac_gt_open')
    penalties=dict.fromkeys('ABC',0.)
    for field in features:
        low,high=min(x[field] for x in m.values()),max(x[field] for x in m.values())
        if high>low:
            for k in 'ABC':
                penalties[k]+=(m[k][field]-low)/(high-low)
    if not case.competitive:
        penalties.update({k:9999. for k in 'ABC' if score['invalid'][k]})
    if trap not in sorted('ABC',key=penalties.get)[:2]:
        return None,'osp_trap_open_rank'
    if score['best'] not in dry or score['margin']<OSP['stability']['delta_score']:
        return None,'osp_margin_or_winner'
    rounded={k:{f:round(v,decimals) if f!='water_frac_in' else v for f,v in x.items()} for k,x in m.items()}
    rounded_score=RULES.osp_score(rounded,WATER['P_water_hard'])
    if rounded_score['best']!=score['best'] or rounded_score['margin']<OSP['stability']['delta_score']:
        return None,'osp_rounding'
    facts={k:{'inner_mean_m':v['in_mean'],'inner_std_m':v['in_std'],'inner_fraction_above_open':v['in_frac_gt_open'],
              'ring_mean_m':v['ring_mean'],'ring_fraction_above_shelter':v['ring_frac_gt_shelter']} for k,v in rounded.items()}
    return dict(gt=score['best'],facts=facts,measurements=m,candidate_states={k:dict(water_fraction=water[k],hard_excluded=score['invalid'][k],
                score=score['scores'][k]) for k in 'ABC'},margin=score['margin'],dry=dry,trap=trap),'ok'


def display_bounds(case):
    all_h=np.concatenate([a['chm'][np.isfinite(a['chm'])] for a in case.tiles.values()])
    low,high=map(float,np.percentile(all_h,[1,99]))
    return low,max(high,low+.01)


def base_support(a,cfg):
    b=cfg['chip_border_px']
    region=np.zeros(a['chm'].shape,dtype=bool)
    region[b:-b,b:-b]=True
    return region


def support(a,domain,cfg):
    return _feather_weight(domain&(a['valid']==1)&np.isfinite(a['chm']),cfg['feather_px'])


def shifted(chm,w,d):
    # Each delta is limited by the available height headroom before application.
    allowance=np.where(d>=0,655.34-chm,chm)
    signed=np.sign(d)*np.minimum(abs(d)*w,np.maximum(allowance,0))
    return (np.rint((chm+signed)*100)/100).astype(np.float32)


def goal_tile(a,mask,w,desired,cap):
    c=a['chm']
    def mh(d):
        v=c[mask];p=w[mask]
        return float((np.rint((v+np.sign(d)*np.minimum(abs(d)*p,np.where(d>=0,655.34-v,v)))*100)/100).mean())
    lo,hi=-cap,cap
    if not mh(lo)<=desired<=mh(hi):
        return None
    for _ in range(15):
        d=(lo+hi)/2
        if mh(d)<desired:
            lo=d
        else:
            hi=d
    return (lo+hi)/2


def apply(case,shifts,bounds,cfg):
    out=dict(case.tiles)
    edits={}
    for key,(w,delta) in shifts.items():
        a=case.tiles[key]
        old=a['chm']
        new=shifted(old,w,delta)
        finite=np.isfinite(old)
        dif=np.abs(new-old)
        changed=finite&(dif>.005)
        if not changed.any() or not np.array_equal(finite,np.isfinite(new)):
            return None
        if np.any(changed&(w<=0)) or float(np.nanmax(dif))>cfg['max_abs_m']+.0001:
            return None
        saturated=changed&(old>=bounds[0])&(old<=bounds[1])&((new<bounds[0])|(new>bounds[1]))
        steps=dif[changed]
        n=int(changed.sum());total=float(steps.sum())
        if saturated.sum()/n>cfg['max_new_saturated_fraction']:
            return None
        edits[key]=dict(mask=changed,delta=float(delta),pixels=n,total_abs_m=total,mean_abs_m=float(steps.mean()),
                        max_abs_m=float(steps.max()),new_saturated_px=int(saturated.sum()),valid_fraction=n/int(finite.sum()))
        out[key]=dict(a,chm=new)
    return replace(case,tiles=out),edits


def matched(a,b,cfg):
    def rel(field):
        t1,t2=[sum(x[field] for x in i.values()) for i in (a,b)]
        return abs(t1-t2)/max(t1,t2)
    return rel('pixels')<=cfg['max_area_relative_diff'] and rel('total_abs_m')<=cfg['max_total_relative_diff']


def chip_edit(case,base,options,*,edit_domains=None):
    cfg=options['edit'];digits=options['oracle_decimals'];bounds=display_bounds(case)
    gt=base['gt'];means=base['measurements']
    for other in KEYS[case.task]:
        if other==gt or case.classes[gt]!=case.classes[other]:
            continue
        if case.task=='L5-1':
            lo,hi=sgf_interval(case.target);px,py=shown_interval(case.target)
            lower,upper=max(lo,px)+.07,min(hi,py)-.07
            if upper<=lower:
                continue
            high=means[other]>hi
            move_out=max(hi,py)+.13 if high else min(lo,px)-.13
            targets={gt:move_out,other:(lower+upper)/2}
        else:
            tr=CFG['L5_3']['T_range']['forest'];low=tr['T_low'];high_m=tr['T_high']
            high=base['candidate_states'][gt]['is_high']
            ts=np.linspace(low,high_m,CFG['L5_3']['K_T'])
            targets={gt:ts[2]-.22 if high else ts[8]+.22,other:ts[8]+.22 if high else ts[2]-.22}
        measured={}
        for k in (gt,other):
            a=case.tiles[k]
            domain=base_support(a,cfg) if edit_domains is None else edit_domains[k]
            w=support(a,domain,cfg)
            _,mask,_=RULES.mean_and_mask(a,case.classes[k],case.task)
            measured[k]=(mask,w)

        def calculate(dest, winner):
            shifts={}
            for k,value in dest.items():
                mask,w=measured[k]
                delta=goal_tile(case.tiles[k],mask,w,value,cfg['max_abs_m'])
                if delta is None:
                    return None
                shifts[k]=(w,delta)
            edited=apply(case,shifts,bounds,cfg)
            if edited is None:
                return None
            out,log=edited
            decision,_=measure(out,digits)
            return (out,decision,log) if decision and decision['gt']==winner else None

        flip=calculate(targets,other)
        if not flip:
            continue
        orig=means[gt]
        if case.task=='L5-1':
            winner_targets=[lower+.05,upper-.05,(lower+upper)/2]
            directions=[1,-1]
        else:
            winner_targets=[orig+(1 if high else -1)*i for i in (.25,.6,1.2,1.8,2.6,3.5,4.5)]
            directions=[-1 if high else 1]
        # Constrain the second edit to the same two supports and search only finite amplitudes.
        for w in sorted(winner_targets,key=lambda v:abs(v-orig),reverse=True):
            for sign in directions:
                for amp in (.4,.8,1.2,1.7,2.2,2.7,3.2,3.8,4.5,5.1):
                    placebo=calculate({gt:w,other:means[other]+sign*amp},gt)
                    if placebo and matched(flip[2],placebo[2],cfg):
                        if case.task=='L5-2' and any(placebo[1]['candidate_states'][k]['type']!=base['candidate_states'][k]['type'] for k in 'AB'):
                            continue
                        return flip,placebo
    return None


def osp_edit(case,base,mode,options,*,support_weights=support):
    cfg=options['edit'];digits=options['oracle_decimals'];bounds=display_bounds(case)
    a=case.tiles['only'];gt=base['gt'];other=next(k for k in base['dry'] if k!=gt)
    inn={k:BUILD.circle_mask(256,256,v,OSP['r_in']) for k,v in case.centers.items()}
    if mode=='inner':
        ds={k:inn[k] for k in (gt,other)}
        flip_direction={gt:1,other:-1}
    else:
        rings={k:BUILD.ring_mask(256,256,v,OSP['r_in'],72) for k,v in case.centers.items()}
        ds={gt:rings[gt]&~rings[other]&~inn[other]&~inn[base['trap']],
            other:rings[other]&~rings[gt]&~inn[gt]&~inn[base['trap']]}
        flip_direction={gt:-1,other:1}
    for keys in [(gt,), (other,), (gt,other)]:
        w={k:support_weights(a,ds[k],cfg) for k in keys}
        divisor=np.sum(list(w.values()),axis=0)
        signed=sum(w[k]*flip_direction[k] for k in keys)
        # Domains are disjoint; split signs before applying per-pixel physical headroom.
        def action(d):
            old=a['chm']
            new=shifted(shifted(old,np.maximum(signed,0),d),np.maximum(-signed,0),-d)
            changed=np.isfinite(old)&(np.abs(new-old)>.005)
            if not changed.any() or np.any(changed&(divisor<=0)):
                return None
            delta=np.abs(new[changed]-old[changed]);n=int(changed.sum())
            sat=changed&(old>=bounds[0])&(old<=bounds[1])&((new<bounds[0])|(new>bounds[1]))
            if sat.sum()/n>cfg['max_new_saturated_fraction']:
                return None
            dest=replace(case,tiles={'only':dict(a,chm=new)})
            dec,_=measure(dest,digits)
            if not dec:
                return None
            return dest,dec,{'only':dict(mask=changed,delta=d,pixels=n,total_abs_m=float(delta.sum()),mean_abs_m=float(delta.mean()),
                                        max_abs_m=float(delta.max()),valid_fraction=n/int(np.isfinite(old).sum()),new_saturated_px=int(sat.sum()))}

        cap=cfg['max_abs_m']
        for amp in (0.5,1.,1.5,2.,3.,4.,5.,cap):
            if amp>cap:
                continue
            f=action(amp)
            if not f or f[1]['gt']!=other:
                continue
            for p_amp in sorted((.35,.6,1.,1.5,2.,2.5,3.,4.,5.,cap),key=lambda x:abs(x-amp)):
                p=action(-p_amp)
                if p and p[1]['gt']==gt and matched(f[2],p[2],cfg):
                    return f,p
    return None


def vegetation_domain(tile, land_cover, task):
    """Select coherent vegetation patches on the fixed measurement grid."""
    _, mask, _ = RULES.mean_and_mask(tile, land_cover, task)
    density = ndimage.gaussian_filter(
        mask.astype(np.float32), sigma=NATURAL['density_sigma_px'], mode='nearest'
    )
    proposed = density >= NATURAL['density_threshold']
    components, count = ndimage.label(proposed, np.ones((3, 3), dtype=np.int8))
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    accepted = sizes >= NATURAL['min_component_pixels']
    accepted[0] = False
    region = accepted[components]
    radius = NATURAL['support_default_buffer_px']
    if radius:
        axis = np.arange(-radius, radius + 1)
        disk = axis[:, None]**2 + axis[None, :]**2 <= radius**2
        region = ndimage.binary_dilation(region, structure=disk)
    return region & (tile['valid'] == 1) & np.isfinite(tile['chm'])


def natural_chip_edit(case, base, options):
    domains = {
        key: vegetation_domain(tile, case.classes[key], case.task)
        for key, tile in case.tiles.items()
    }
    return chip_edit(case, base, options, edit_domains=domains)


def natural_osp_edit(case, base, mode, options):
    vegetation = vegetation_domain(case.tiles['only'], 'forest', 'L5-1')

    def weights(tile, domain, config):
        distance = ndimage.distance_transform_edt(~domain)
        fade = np.minimum(distance / config['feather_px'], 1)
        return support(tile, vegetation, config) * (0.5 * (1 + np.cos(np.pi * fade)))

    return osp_edit(case, base, mode, options, support_weights=weights)


def osp_centers(tile,rng,competitive,options):
    rin=OSP['r_in']; sep=2*rin+OSP['M_sep']
    valid,water=water_signals(tile)
    axis=np.arange(-rin,rin+1); circle=(axis[:,None]**2+axis[None,:]**2<=rin*rin)
    den=fftconvolve(valid,circle,mode='same')
    wf=np.divide(fftconvolve(water,circle,mode='same'),den,out=np.ones(den.shape),where=den>0)
    cov=np.minimum(den,fftconvolve(np.isfinite(tile['chm']),circle,mode='same'))/circle.sum()
    grid=options['sampling']['candidate_grid_px'];margin=max(rin+2,127-sep)
    coords=[(i,j) for i in range(margin,256-margin,grid) for j in range(margin,256-margin,grid) if cov[i,j]>=.95-1e-9]
    dry=[k for k in coords if wf[k]<=WATER['P_water_ok']+1e-9]
    traps=[k for k in coords if wf[k]>=WATER['P_water_trap']-1e-9]
    if not dry or not traps:
        return
    second=dry if competitive else traps
    seen=set()
    def distant(a,b): return (a[0]-b[0])**2+(a[1]-b[1])**2>=sep**2
    for _ in range(options['sampling']['osp_attempts_per_scene']*5):
        spots=[rng.choice(dry),rng.choice(second),rng.choice(traps)]
        if not all(distant(a,b) for a,b in combinations(spots,2)):
            continue
        key=frozenset(spots)
        if key in seen:
            continue
        seen.add(key)
        rng.shuffle(spots)
        yield dict(zip('ABC',spots))
        if len(seen)>=options['sampling']['osp_attempts_per_scene']:
            break


def reorder(case,mapping):
    if case.task=='L5-3':
        return replace(case,centers={k:case.centers[mapping[k]] for k in 'ABC'})
    return replace(case,tiles={k:case.tiles[mapping[k]] for k in KEYS[case.task]},
                   classes={k:case.classes[mapping[k]] for k in KEYS[case.task]},
                   origin='existing_reordered' if case.original_id and any(k!=v for k,v in mapping.items()) else case.origin)


def balance(case,base,edited,used,digits,desired=None):
    keys=KEYS[case.task]
    def score(order):
        idx={i:k for i,k in zip(order,keys)}
        win=idx[base['gt']]
        if edited:
            dest=idx[edited[0][1]['gt']]
            return (used['base',win],used['flip',dest],used['direction',win+dest],order!=tuple(keys))
        return (win!=desired,used['base',win],order!=tuple(keys))
    orig=tuple(keys)
    picked=min(permutations(keys),key=score)
    mp=dict(zip(keys,picked))
    out=reorder(case,mp)
    revised,_=measure(out,digits)
    assert revised is not None
    if not edited:
        return out,revised,None
    result=[]
    for e,d,log in edited:
        e=reorder(e,mp)
        new,_=measure(e,digits)
        assert new is not None
        metrics=log if case.task=='L5-3' else {k:log[v] for k,v in mp.items() if v in log}
        result.append((e,new,metrics))
    return out,revised,result
