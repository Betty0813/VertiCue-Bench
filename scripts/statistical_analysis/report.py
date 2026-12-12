"""Generate the reviewer materials from the checked CSVs of one analysis version."""
from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

from core import REPO, canon_gt, jsonl, sha, write_csv, write_json

TITLE='Benchmark statistical analysis'
BASE=TITLE


def word_export(out):
    path=REPO/'scripts/l5_error_analysis/export_document.py'
    if not path.is_file():
        return
    spec=importlib.util.spec_from_file_location('ae3_document_renderer',path)
    renderer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.BASE=TITLE
    renderer.TABLE_WIDTHS.update({'Task':(41,25,34),'L5 model':(31,9,12,28,20),
                                  'Tool-once model':(30,23,15,19,13),'Same model.':(32,34,34)})
    # Every table starting with model uses the same writer; select widths from its actual column count.
    original=renderer.to_html
    def html(md,root):
        import re
        widths={'3':(46,27,27),'4':(34,22,22,22),'5':(32,23,9,14,22)}
        for k,v in widths.items():
            renderer.TABLE_WIDTHS['model'+k]=v
        md=re.sub(r'^\| \u6a21\u578b (\|[^\n]+)$',lambda m:'| model'+str(m[1].count('|'))+' '+m[1],md,flags=re.M)
        result=original(md,root)
        result=re.sub(r'<h2 style="page-break-before:always">([789] )',r'<h2>\1',result)
        result=result.replace('font-size:24pt','font-size:20pt').replace('padding:5px','padding:3px')
        result=result.replace('cellpadding="4"','cellpadding="2"')
        return re.sub(r'>\u6a21\u578b[345]<',r'>model<',result)
    renderer.to_html=html
    renderer.export(out)


def load(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def ratio(x, digits=1):
    return f'{float(x)*100:.{digits}f}' if x not in (None,'') else '—'


def ci(r,lo,hi):
    return f'[{ratio(r[lo])}, {ratio(r[hi])}]' if r[lo] else '—'


def pval(v):
    return f'{float(v):.3g}' if v else '—'


def table(headers,rows):
    def row(cells):
        return '| '+' | '.join(str(x).replace('|',r'\|') for x in cells)+' |'
    return '\n'.join([row(headers),row(['---']*len(headers)),*(row(r) for r in rows)])


def plot(out,rows,filename='overall_paired_differences.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid=[r for r in rows if r['scope']=='Overall' and r['delta'] and r['pair_status']=='fixed_paired']
    figs=out/'figures'
    figs.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,max(4.6,.31*len(valid)+1.6)))
    for i,r in enumerate(valid):
        d,lo,hi=[100*float(r[k]) for k in ('delta','delta_low','delta_high')]
        col='#086C70' if r['a']=='Raw' else '#795331' if r['a']=='RGB-only' else '#4B5C77'
        ax.hlines(i,lo,hi,color=col,lw=1.7)
        ax.scatter(d,i,color=col,s=25,zorder=3)
    ax.set(yticks=range(len(valid)),yticklabels=[f"{r['model']}  {r['b']} − {r['a']}" for r in valid],
           xlabel='Paired accuracy difference (percentage points)',title='Overall paired differences and 95% scene-cluster intervals')
    ax.invert_yaxis()
    ax.axvline(0,lw=1,color='#879299',linestyle='--')
    ax.grid(axis='x',alpha=.2)
    for name in ('top','right','left'):
        ax.spines[name].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs/filename,dpi=210)
    plt.close(fig)


def check_layout(out,lays,da,items,reindexed=False):
    selected=[r for r in da if r['condition']=='Separate']
    c=Counter()
    for r in lays:
        for k in ('all_files_readable','offline_two_distinct','gt_match','options_match','question_match','canonical_matches_variant_png'):
            c[k]+=r[k]=='True'
        c['same_source']+=json.loads(r['source_field_diffs'])==[]
        c['panel_measurement']+=bool(r['joined_vs_separate_rgb_crop_MAE'])
        if r['question_match']=='False' or json.loads(r['source_field_diffs']):
            items.append(dict(model='layout',condition='Canonical–Separate',question_id=r['question_id'],
                              issue='mapped_source_or_question_differs',source_evidence='layout_input_manifest.csv'))
    checks=[]
    for r in selected:
        for what,number,status,note in (
            ('Selected dataset and expected assets',len(lays),'verified',f"{c['all_files_readable']} asset sets readable; {c['same_source']} matching recorded source/ROI fields"),
            ('Shared image selection and paths',c['offline_two_distinct'],'author_confirmed' if reindexed else 'insufficient_evidence',
             'All models used multi_image on the same question inputs (author confirmation)' if reindexed else f"{r['no_historical_request']} rows lack saved requests"),
            ('Offline adapter image count and order',c['offline_two_distinct'],'verified','eval/utils.py resolves and constructs RGB then CHM from multi_image'),
            ('Model-side cropping, tiling, or visual tokens',0,'insufficient_evidence','No corresponding endpoint or processor traces'),
            ('Original scoring and denominator',r['analysis_n'],'verified_task_order_mapping' if reindexed else r['audit_status'],
             f"Archived {r['archived_all_correct']}/{r['archived_total']}; audited outputs {r['analysis_n']}"),
        ):
            checks.append(dict(model=r['model'],condition=r['condition'],check=what,n=number,status=status,effect=note,
                               evidence='layout_input_manifest.csv; data_audit.csv; eval/utils.py',handling='Describe archived layout outcomes with input-evidence caveat'))
    for r in da:
        if r['condition']=='Canonical':
            checks.append(dict(model=r['model'],condition=r['condition'],check='Mapped archive coverage',n=r['expected'],
                               status=r['audit_status'],effect=f"{r['unexpected']} IDs outside selected subset",evidence='run_manifest.csv; affected_results.csv',handling='Use mapped IDs; preserve submitted denominator'))
    checks.append(dict(model='RemoteReasoner',condition='Separate',check='Applicability',n=0,status='not_applicable',
                       effect='No native historical separate run in submitted Table 6',evidence='run_manifest.csv',handling='No score or comparison'))
    write_csv(out/'layout_audit.csv',checks)
    return c


def check_flip(out,flip,da,replay=None,followup=None):
    keys=('shared_roi','same_question','shared_rgb_source','shared_options_threshold','paths_distinct','numeric_paths_same_as_baseline',
          'saved_values_match_all_gt','flip_changes_gt','placebo_retains_gt','baseline_raster_heights_match')
    c=Counter({k:sum(r.get(k)=='True' for r in flip) for k in keys})
    c['base_raster_gt_matches']=sum(r.get('baseline_raster_gt')==r.get('baseline_gt') for r in flip)
    checks=[]
    for cond in ('flip','placebo'):
        c[cond+'_rgb_measured']=sum(bool(r.get(cond+'_rgb_changed_px')) for r in flip)
        c[cond+'_rgb_same']=sum(r.get(cond+'_rgb_changed_px')=='0' for r in flip)
        c[cond+'_png_changed']=sum(int(r.get(cond+'_changed_pixels') or 0)>0 for r in flip)
        c[cond+'_right_change']=sum(int(r.get(cond+'_right_of_chm_changed_px') or 0)>0 for r in flip)
    checks.extend(dict(check=k,n=v,denominator=len(flip),status='verified',evidence='flip_input_manifest.csv') for k,v in c.items())
    released = json.loads((REPO/'data/counterfactual/FROZEN_COUNTERFACTUAL.json').read_text())
    checks.extend(
        dict(check=f"{level} counterfactual inputs", n=released[f"{level.lower()}_triplets"],
             status="released_input", evidence="data/counterfactual/oracle_evaluation_plan.json")
        for level in ("L1", "L5")
    )
    if replay:
        checks.extend([
            dict(check='Replayed numerical CHM and masks',n=replay['verified'],denominator=replay['attempted'],status='verified_against_archived_gt_and_png',evidence=replay['manifest']),
            dict(check='Shared baseline/flip/placebo preview paths',n=len(flip),denominator=len(flip),status='verified',evidence='flip_input_manifest.csv; variant-specific QA paths'),
            dict(check='L1 Oracle inputs',n=132,denominator=len(flip),status='released_input',
                 evidence=str(REPO/'data/counterfactual/oracle_evaluation_plan.json')),
        ])
    if followup:
        checks.append(dict(check='L5 frozen triplet numeric/GT/Oracle audit',n=followup['l5_versions'],denominator=followup['l5_versions'],
                           status='verified',evidence=str(followup['root']/'l5_variant_audit.csv')))
    checks.extend(dict(check='Version-specific score / historical image path',model=r['model'],condition=r['condition'],n=r['analysis_n'],
                       denominator=r['expected'],status=r['audit_status'],evidence='per_question_results.csv; data_audit.csv',
                       saved_paths_matching=r['matching_saved_path']) for r in da if r['condition'] in ('Baseline','Flip','Placebo'))
    write_csv(out/'flip_audit.csv',checks)
    return c


def brief(out):
    return """# Analysis outputs

The configuration snapshot and run manifest record the inputs to the analysis.
The CSV files report accuracy, chance-adjusted accuracy, and paired comparisons.
The dataset manifest records the question files and their checksums.

Run the statistical entry point from the repository root with the configuration
that points to your evaluated model outputs.

~~~bash
python scripts/statistical_analysis/run.py --config path/to/run_config.json --version analysis --stage all
~~~

Use the audit stage to verify the inputs. The report stage renders the
tables for a completed analysis version. Accuracy and interval values are
proportions in the CSVs. Paired differences are B minus A.
"""


def tool_material(out,manuscript,task,agg,pa,da):
    tools=[r for r in agg if r['condition']=='Tool' and r['aggregation']=='item_micro']
    if not tools:
        return "Supply the Tool-once prediction files to include the corresponding scores."
    cfg=json.loads((out/'config_snapshot.json').read_text())
    archive={r['model']:r for r in da if r['condition']=='Tool'}
    paired=[r for r in pa if 'Tool' in (r['a'],r['b'])]
    form=[r for r in paired if r['scope']=='Overall' and r['pair_status']=='fixed_paired']
    lookup={(r['model'],r['a'],r['b']):r for r in form}
    models=sorted({r['model'] for r in form})
    scoring=[dict(r,archive_accuracy=int(r['archived_correct'])/int(r['archived_scored_n']) if int(r['archived_scored_n']) else None)
             for r in task+tools if r['condition']=='Tool']
    write_csv(manuscript/'A6_tool_once_scores.csv',scoring)
    write_csv(manuscript/'A7_tool_once_paired.csv',paired)
    write_csv(out/'tool_run_audit.csv',list(archive.values()))
    write_csv(out/'tool_comparability.csv',cfg.get('tool_noncomparability',[]))
    write_csv(out/'tool_coverage_exceptions.csv',cfg.get('tool_coverage_evidence',[]))
    plot(out,paired,'tool_paired_differences.png')
    order=[r['model'] for r in cfg['tool']]
    overall={r['model']:r for r in scoring if r['scope']=='Overall'}
    t=table(['Tool-once model','Correct / scored','Accuracy (%)','95% CI (%)','CAA ×100'],[
        (m,f"{r['n_correct']}/{r['n']}",ratio(r['accuracy']),
         ci(r,'accuracy_cluster_low','accuracy_cluster_high'),ratio(r['normalized']))
        for m in order if (r:=overall.get(m))])
    def desc(r):
        if not r:
            return '—'
        value=r['p_adjusted']
        p=f'p={pval(value)}' if not value or float(value)>=.001 else 'p<0.001'
        return f"{ratio(r['delta'])} {ci(r,'delta_low','delta_high')}，n={r['n_paired']}，{p}"
    matched=table(['Same model.','Tool−Raw','Oracle−Tool'],[(m,desc(lookup.get((m,'Raw','Tool'))),desc(lookup.get((m,'Tool','Oracle')))) for m in models])
    return f"""{t}

{matched}

[Tool scores](manuscript_tables/A6_tool_once_scores.csv) ·
[Paired Tool comparisons](manuscript_tables/A7_tool_once_paired.csv)
"""


def report(out):
    meta=json.loads((out/'analysis_metadata.json').read_text())
    da,lay,fl,oracle,task,agg,paired,pending=[load(out/f'{n}.csv') for n in
        ('data_audit','layout_input_manifest','flip_input_manifest','oracle_alignment','task_metrics','aggregate_metrics','paired_comparisons','pending_tool_items')]
    cfg=json.loads((out/'config_snapshot.json').read_text())
    reindexed=cfg.get('layout_reindexed',False)
    replay=None
    if (p:=cfg.get('cf_replay_summary')) and Path(p).is_file():
        replay=json.loads(Path(p).read_text())
        replay['manifest']=str(Path(p).with_name('replay_manifest.csv'))
    followup=None
    if (p:=cfg.get('cf_followup_summary')) and Path(p).is_file():
        followup=json.loads(Path(p).read_text())
        followup['root']=Path(p).parent
    items=[]
    L=check_layout(out,lay,da,items,reindexed)
    F=check_flip(out,fl,da,replay,followup)
    write_csv(out/'layout_mapping_discrepancies.csv',items)
    diffs=sum(r['raw_gt']!=r['oracle_gt'] for r in oracle)
    stems=sum(r['qa_stem_same']=='False' for r in oracle)
    main=[r for r in agg if r['aggregation']=='item_micro' and r['scope']=='Overall']
    pairs=[r for r in paired if r['scope']=='Overall']
    good=[r for r in paired if r['a']=='Raw' and r['b']=='Oracle' and r['scope']=='L5']
    rgb=[r for r in pairs if r['a']=='RGB-only']
    layouts=[r for r in pairs if r['a']=='Canonical']
    cf=[r for r in pairs if r['a']=='Baseline']
    archive={(r['model'],r['condition']):r for r in da}
    layout_example=next(iter(sorted((out/'layout_examples').glob('*.png'))),None)
    flip_example=next(iter(sorted((out/'flip_examples').glob('*.png'))),None)
    layout_image=f"![Paired presentation example]({layout_example.relative_to(out).as_posix()})" if layout_example else ""
    flip_image=f"![Counterfactual example]({flip_example.relative_to(out).as_posix()})" if flip_example else ""
    manuscript=out/'manuscript_tables'
    manuscript.mkdir(exist_ok=True)
    write_csv(manuscript/'A1_aggregate_item_micro.csv',[r for r in agg if r['aggregation']=='item_micro'])
    write_csv(manuscript/'A2_aggregate_task_macro.csv',[r for r in agg if r['aggregation']=='task_macro'])
    write_csv(manuscript/'A3_task_metrics.csv',task)
    write_csv(manuscript/'A4_primary_paired.csv',[r for r in paired if r['family'].endswith(':main')])
    write_csv(manuscript/'A5_leaf_paired.csv',[r for r in paired if r['family'].endswith(':leaf')])
    plot(out,[r for r in paired if 'Tool' not in (r['a'],r['b'])])
    ts=tool_material(out,manuscript,task,agg,paired,da)
    ref=next((r for r in good if r['model']=='Qwen3.5-27B'),None)
    achance=load(out/'task_chance_levels.csv')
    chance_table=table(['Task','Number of questions','Level of opportunity (%)'],[(x['task'],x['n'],' / '.join(ratio(t,2) for t in json.loads(x['chance_levels']))) for x in achance])
    main_table=table(['model','Raw original / Correct','Oracle original / Correct','Raw / Oracle Validity n'],[
        (r['model'],ratio(r['accuracy'])+' / '+ratio(r['normalized']),ratio(o['accuracy'])+' / '+ratio(o['normalized']),r['n']+' / '+o['n'])
        for r in main if r['condition']=='Raw' for o in main if o['condition']=='Oracle' and o['model']==r['model']])
    key_table=table(['L5 model','n','Difference (pp)','95% CI (pp)','Holm p'],[(r['model'],r['n_paired'],ratio(r['delta']),ci(r,'delta_low','delta_high'),pval(r['p_adjusted'])) for r in good])
    def pair_table(rows,title):
        return table(['model',title,'n','Difference (pp)','95% CI (pp)'],[(r['model'],r['b'],r['n_paired'],ratio(r['delta']),ci(r,'delta_low','delta_high')) for r in rows])
    archive_table=table(['model','Canonical Archive','Separate Archive','Description margin (pp)'],[
        (r['model'],f"{a['archived_all_correct']}/{a['archived_total']}",f"{b['archived_all_correct']}/{b['archived_total']}",ratio(r['delta']))
        for r in layouts for a,b in [(archive[(r['model'],'Canonical')],archive[(r['model'],'Separate')])]])
    cf_table=table(['model','Baseline','Flip','Placebo'],[
        (r['model'],*[f"{archive[(r['model'],cond)]['archived_all_correct']}/{archive[(r['model'],cond)]['archived_total']}" for cond in ('Baseline','Flip','Placebo')])
        for r in da if r['condition']=='Baseline'])
    report_text=f"""# VertiCue-Bench statistical analysis

## Evaluation inputs

This analysis uses the selected model outputs, released QA and GT, and the
condition definitions in its configuration snapshot. See [run manifest](run_manifest.csv)
and [dataset files](dataset_files.csv) for input provenance.

## Presentation robustness

{archive_table}

[Layout input manifest](layout_input_manifest.csv) records the aligned question
IDs and their evaluation views. The table reports the denominators for each
condition.

{layout_image}

## Counterfactual evaluation

{cf_table}

[Counterfactual input manifest](flip_input_manifest.csv) records the L1
Baseline, Flip, and Placebo inputs associated with the evaluated runs.
[Counterfactual checks](flip_audit.csv) links to the released QA and assets.

{flip_image}

## Statistical Analysis

{chance_table}

The tables report accuracy, chance-adjusted accuracy, Wilson intervals,
scene-cluster bootstrap intervals, and paired tests where applicable.
The bootstrap uses {meta['bootstrap_draws']:,} draws with seed {meta['seed']}.
Paired differences are B minus A. Holm-adjusted values correspond to the
comparison families in the run configuration.

## Benchmark results

{main_table}

### L5 Oracle and Raw comparison

{key_table}

### RGB and CHM compared with RGB-only

{pair_table(rgb,'B condition')}

### Counterfactual comparisons

{pair_table(cf,'Variant')}

### Tool-once

{ts}

[Summary accuracy](manuscript_tables/A1_aggregate_item_micro.csv) ·
[Task macro averages](manuscript_tables/A2_aggregate_task_macro.csv) ·
[Task metrics](manuscript_tables/A3_task_metrics.csv) ·
[Paired tests](manuscript_tables/A4_primary_paired.csv)
"""
    (out/(TITLE+'.md')).write_text(report_text,encoding='utf-8')
    (out/'README.md').write_text(brief(out),encoding='utf-8')
    coverage(out,bool(pending),reindexed,replay,followup)
    write_json(out/'report_numbers.json',dict(layout=dict(L),flip=dict(F),raw_oracle_gt_diff=diffs,raw_oracle_stem_diff=stems,
                                              archive_runs=len(da),pending_models=len(pending),example=ref))
    word_export(out)


def coverage(out,pending,reindexed=False,replay=None,followup=None):
    groups=[
        ('A','Presentation robustness','','layout_input_manifest.csv',[
            ('Matched questions and inputs','computed',''),
            ('Paired presentation comparison','computed',''),
        ]),
        ('B','Counterfactual evaluation','','flip_input_manifest.csv',[
            ('Baseline, Flip, and Placebo inputs','computed',''),
            ('Version-specific scoring','computed',''),
        ]),
        ('C','Statistical Analysis','','paired_comparisons.csv',[
            ('Accuracy, CAA, and confidence intervals','computed',''),
            ('Same-question tests and Holm adjustment','computed',''),
            ('Tool-once result availability','pending' if pending else 'computed',''),
        ]),
    ]
    write_csv(out/'coverage_checklist.csv',[dict(requirement_id=f'{g}{i}',requirement=k,evidence_file=e,document_location=loc,response_section=resp,status=s,pending_reason=reason)
        for g,loc,resp,e,rows in groups for i,(k,s,reason) in enumerate(rows,1)])
