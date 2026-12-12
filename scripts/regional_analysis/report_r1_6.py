"""Write the R1-6 analysis and bilingual response from the computed tables."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[2]
LABELS={'11':'water','21':'Construction of land','41':'forest','52':'shrubland','71':'Grassland','82':'Farming land','90':'Wetlands'}
EPA='https://your-api-endpoint.example/v1'
CONTRASTS=(('RGB-only','Raw'),('Raw','Tool'),('Tool','Oracle'))


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def tbl(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def pp(x,signed=False):
    return f'{100*float(x):+.1f}' if signed else f'{100*float(x):.1f}'


def describe(rows,col):
    vals=[float(r[col]) for r in rows if r.get(col) not in ('',None)]
    if not vals:
        return '—'
    return f'{pp(median(vals),True)}（{sum(x>0 for x in vals)}/{len(vals)} Yes.）'


def ci(row,lo='cluster_ci_low',hi='cluster_ci_high'):
    return f"[{pp(row[lo])}, {pp(row[hi])}]" if row[lo] else '—'


def report(out):
    cfg=json.loads((out/'config_snapshot.json').read_text())
    s=json.loads((out/'analysis_summary.json').read_text())
    eco,land,eq,support=[read(out/f'{x}.csv') for x in ('ecoregion_results','land_cover_results','micro_vs_equal_land_cover','group_task_support')]
    groups=s['groups']
    n=s['n_questions']
    ae3=ROOT/cfg['ae3_output']
    config=Path(s['config'])

    def link(name,label=None):
        return f'[{label or name}]({out/name})'

    def pair(rows,a,b,scope='Overall'):
        return [r for r in rows if r.get('a')==a and r.get('b')==b and r['scope']==scope]

    def acc(rows,c,scope='Overall'):
        return [r for r in rows if r['condition']==c and r['scope']==scope and r['estimate']]

    eco_size=tbl(['Code','EPA Level III Name','Number of questions','Percentage'],[(g,cfg['ecoregions'][g]['en'],k,f'{k/n:.1%}') for g,k in groups['ecoregion'].items() if g in cfg['ecoregions']])
    lc_size=tbl(['Land','Number of questions','Percentage','Sample hint'],[(LABELS.get(g,g),k,f'{k/n:.1%}','Small sample' if k<cfg['small_stratum_n'] else '') for g,k in sorted(groups['land_cover'].items(),key=lambda x:-x[1])])
    summary=tbl(['Match Difference','range','Sample weighting','All effective category rights','Original Appendix IV, Land Class Equivalent'],[
        (f'{b}−{a}',scope,*[describe(pair(eq,a,b,scope),k) for k in ('estimate','equal','major_sensitivity')])
        for a,b in CONTRASTS for scope in ('Overall','L1-L4','L5')])
    ecop=tbl(['Ecozone','range','Raw−RGB-only','Tool−Raw','Oracle−Tool'],[
        (g,scope,*[describe(pair([r for r in eco if r['group_code']==g and int(r['n'])>=cfg['small_stratum_n']],a,b,scope),'estimate') for a,b in CONTRASTS])
        for g in cfg['ecoregions'] for scope in ('Overall','L5')])
    lcp=tbl(['Land','range','Raw−RGB-only','Tool−Raw','Oracle−Tool'],[
        (LABELS[g],scope,*[describe(pair([r for r in land if r['group_code']==g and int(r['n'])>=cfg['small_stratum_n']],a,b,scope),'estimate') for a,b in CONTRASTS])
        for g in cfg['major_landcover_codes'] for scope in ('Overall','L5')])
    support_map={(r['group_type'],r['group_code'],r['scope']):int(r['n']) for r in support}
    leaf=tbl(['Submission','Number of questions and composition of geographical groups','Ecozone 6 / 8 / 85','Raw Median Accuracy','Raw−RGB-only','Tool−Raw','Oracle−Tool'],[
        (f'{task} · {label}',str(sum(ln.values()))+'；'+'、'.join(f'{LABELS.get(g,g)} {k}' for g,k in ln.items()),
         ' / '.join(str(support_map[('ecoregion',g,task)]) for g in cfg['ecoregions']),
         pp(median(float(x['estimate']) for x in acc(eq,'Raw',task)))+'%',
         *[describe(pair(eq,a,b,task),'estimate') for a,b in CONTRASTS])
        for task,label in (('L5-1','SGF'),('L5-2','CMD'),('L5-3','OSP'))
        for ln in [{g:support_map[('land_cover',g,task)] for g in groups['land_cover'] if support_map.get(('land_cover',g,task),0)}]])
    overall=tbl(['model','Condition','Validity n','Sample weighted accuracy rate','Accuracy of land rights, etc.','Equal rights 95% CI','Four Earth-like sensitivity'],[
        (r['model'],c,r['n'],pp(r['estimate'])+'%',pp(r['equal'])+'%',ci(r,'equal_ci_low','equal_ci_high'),pp(r['major_sensitivity'])+'%')
        for c in cfg['conditions'] for r in acc(eq,c)])
    multic=s['multicandidate']
    multi=tbl(['Task','Number of multi-source questions','Trans-Earth Category','Trans-ecological zone','Main Source Diagram'],[
        (task,k,s['cross_landcover'].get(task,0),s['cross_ecoregion'].get(task,0),
         {'L4-3':'Input RGB The corresponding truth. CHM','L5-1':'Freezing GT Source chart of the option','L5-2':'Freezing GT Corresponding up／Next Options Source Diagram'}.get(task,'GT Record master chart')) for task,k in multic.items()])

    rawrgb_low=pair(eq,'RGB-only','Raw','L1-L4')
    rawrgb_l5=pair(eq,'RGB-only','Raw','L5')
    rawrgb=pair(eq,'RGB-only','Raw')
    toolraw=pair(eq,'Raw','Tool')
    oracle=pair(eq,'Tool','Oracle')
    def median_val(rows,col):return median(float(r[col]) for r in rows if r[col])
    def pos(rows,col):return sum(float(r[col])>0 for r in rows if r[col])
    def group_pos(rows,a,b,scope):
        rs=[r for r in pair(rows,a,b,scope) if int(r['n'])>=cfg['small_stratum_n']]
        return sum(float(x['estimate'])>0 for x in rs),len(rs)
    er_pos,er_n=group_pos(eco,'Tool','Oracle','Overall')
    er_l5,er_l5n=group_pos(eco,'Tool','Oracle','L5')
    cl_pos,cl_n=group_pos(land,'Tool','Oracle','Overall')
    class_example=next(r for r in toolraw if r['model']=='Qwen3.5-27B')
    gemini=next(r for r in toolraw if r['model']=='Gemini-3-Flash')
    gemini_rare=[r for r in pair(land,'Raw','Tool') if r['model']=='Gemini-3-Flash' and r['group_code'] in ('21','90') and r['estimate']]
    rare_effects='、'.join(f"{LABELS[r['group_code']]} {pp(r['estimate'],True)}（n={r['n']}）" for r in gemini_rare)
    central_n=support_map['ecoregion','85','L5']
    osp_85=support_map['ecoregion','85','L5-3']
    sgf=pair(eq,'Tool','Oracle','L5-1')
    cmd=pair(eq,'Tool','Oracle','L5-2')
    osp=pair(eq,'Tool','Oracle','L5-3')
    minrep=min(int(r['bootstrap_complete']) for r in eq if r['scope']=='Overall' and r.get('equal'))
    class_l5_n=groups['land_cover']['52']
    n_unassigned=max(groups['land_cover'].get('UNASSIGNED',0),groups['ecoregion'].get('UNASSIGNED',0))
    missing_tool=set(r['model'] for r in eq if r['condition']=='Raw')-set(r['model'] for r in eq if r['condition']=='Tool')
    code=' '.join(str(x) for x in [
        'OPENBLAS_NUM_THREADS=1','python','-B',ROOT/'scripts/regional_analysis/run.py',
        '--config',config,'--ae3-output',ae3,'--version',out.name+'_repro'])
    no_tool='、'.join(sorted(missing_tool))
    english=(f"We thank the reviewer for raising the concern about shrubland prevalence and geographical coverage. "
             f"We added a within-benchmark analysis of the {n:,} original questions using the source metadata. "
             f"The three EPA Level III strata (6, 8 and 85) contain {groups['ecoregion']['6']}, {groups['ecoregion']['8']} and {groups['ecoregion']['85']} questions, respectively. "
             f"The seven land-cover strata include {class_l5_n} shrubland questions ({class_l5_n/n:.1%}). "
             "We assigned each question once to its predefined reference image, preserving the grouping used in Fig. 3b. "
             "We flagged mixed-source questions and kept the same question sets, strata and weights for each paired comparison. "
             f"We report stratum sizes, 95% source-scene cluster intervals and equal-land-cover averages. For the overall Tool-to-Oracle contrast, "
             f"the equal-land-cover estimate was positive for {pos(oracle,'equal')}/{len(oracle)} models, and the observed contrast was positive in "
             f"{er_pos}/{er_n} model-by-ecoregion cells with at least {cfg['small_stratum_n']} paired questions. "
             f"For RGB+CHM minus RGB-only, the median paired effect across the six models was {pp(median_val(rawrgb_low,'estimate'),True)} percentage points on L1–L4 "
             f"(RGB-only-eligible tasks) and {pp(median_val(rawrgb_l5,'estimate'),True)} on L5. The overall median Tool-minus-Raw difference was "
             f"{pp(median_val(toolraw,'estimate'),True)} points with item weighting and {pp(median_val(toolraw,'equal'),True)} with equal weighting of all observed classes. "
             "The all-class estimate is sensitive to rare classes, including one wetland item. "
             f"The L5 Tool-to-Oracle gap was largest on SGF among the three subtasks (median {pp(median_val(sgf,'estimate'),True)} points). "
             "The geographic scope is the three adjacent ecoregions represented in the original benchmark. "
             "Proposed location: the within-benchmark robustness subsection and its supplementary tables [numbering to be assigned].")
    chinese=(f"Thanks to the reviewers, we have pointed to the problem of bush ratios and geographical coverage. We have the available data by raw metadata. {n:,} The question was supplemented by a layered analysis.。EPA Level-III eco-regions 6、8、85 Organisation "
             f"{groups['ecoregion']['6']}、{groups['ecoregion']['8']} and {groups['ecoregion']['85']} Title，7 There’s a bush in the land. {class_l5_n} Title（{class_l5_n/n:.1%}）。"
             "Follow the graph for each of the questions 3b , the predefined primary map is grouped, multi-source questions are counted once and cross-group marks are kept. The conditions are more similar to those of the same theme, group, and weight.。"
             f"We report the sample sizes, the source sequences. 95% Overall, the achievements of the right to land and other categories. Oracle−Tool After the title of the land，{pos(oracle,'equal')}/{len(oracle)} Model Difference Positive，"
             f"At least. {cfg['small_stratum_n']} Ecozones with parallel themes×Model，{er_pos}/{er_n} Positive value for margin。Raw−RGB-only the median number of the cross-model difference in L1–L4 Subject to the applicable mandate "
             f"{pp(median_val(rawrgb_low,'estimate'),True)} % of percentage points in L5 Yes. {pp(median_val(rawrgb_l5,'estimate'),True)} Percentage。"
             f"Overall Tool−Raw the middle difference weighted by {pp(median_val(toolraw,'estimate'),True)} Percentage points, all land categories after rights "
             f"{pp(median_val(toolraw,'equal'),True)} Percentage points. Wetland is a single issue, and the equivalent results are sensitive to rare categories.。"
             f"L5 It’s... Oracle−Tool The gap is concentrated SGF，In the difference between {pp(median_val(sgf,'estimate'),True)} Percentage。"
             "The geographical conclusions apply to the three adjacent ecological areas covered by the original baseline.。")
    report_text=f"""# VertiCue-Bench land-cover and ecoregion analysis

## 1 Data and Grouping

This analysis groups {n:,} main-benchmark questions by land cover and
ecoregion. The conditions include Raw, RGB-only, Tool-once, and Oracle where
model results are available.

Question IDs are matched to released spatial references and the source-pair
index in docs/metadata/files.csv. Each question is counted once using its
assigned primary source. Multi-source questions retain their candidate
source metadata.

{multi}

{eco_size}

{lc_size}

The three ecoregions are adjacent parts of the main benchmark's Southern California source coverage. Source locations and land-cover labels can be verified from the metadata under docs/metadata.

## 2 Statistical calibre

Each model, condition, group, task and level reports the number of planned questions, valid questions, match, accuracy and interval. AE-3。Gemini and Qwen3.5-27B Each one of them is missing.，Qwen3.5-9B Two empty answers are still miscalculated. Matching requires two sides of the question, the question.、GT、The answer is in the same space and all points are given.。RGB-only Exclusion of application L4。Reuse AE-3 The scenes, the task weights.、{s['bootstrap_draws']:,} Secondary repetitions and seeds {s['seed']}。{s['n_distinct_source_chm']:,} Zhang Different Source CHM By Shared Source Relationship {s['n_scenes']} A set of scenes. To make the earth rare.×The task combination is supported in each round, generating separate mean values for each set of scenes 1 The index weights. All the questions, all the conditions, all the groups share the weights. The single accuracy rates only provide the level of the questions. Wilson Reference interval, single pairing gap between scenes and slots。

The sample weights are the overall accuracy of the valid question. The geographical category is the same comparison, where the accuracy of the problem categories is calculated and the weights are equal. The accuracy rate, the margin, and the respective number of available questions are used. The missing grids are left empty. The difference between the actual task formation and the observed task weights within the groups also includes the composition of the task. Priority is given to the result of the task or hierarchy. The。

Less {cfg['small_stratum_n']} Title is a small sample. {minrep:,} Secondary effective repeat. 1 The right to a title, which also occupies a category of weight when waiting, is fixed in the sample. The seven categories are conditional on the support of the existing sample. D.2 Rights sensitivity analysis for four main features (water bodies, forests, bushes and grasslands)。 {link('group_task_support.csv','Group×Original Queries for Missions')} {link('micro_vs_equal_land_cover.csv','Group weights and effective scenes.')}

## 3 Results and diagnostics

The following cells are the median of the correlation between models (percentage points) and the number of models with the positive difference. The median is a descriptive summary.。CSV Gives pairs of each model n、Accuracy, margin and scenario on both sides 95% Interval。

{summary}

- **Raw−RGB-only**。L1–L4 The median of the matching margin for the applicable task is {pp(median_val(rawrgb_low,'estimate'),True)} Percentage，L5 Yes. {pp(median_val(rawrgb_l5,'estimate'),True)}。After overall reduction of the bush, the median difference in land class is {pp(median_val(rawrgb,'equal'),True)} A percentage point. L5 Submission Visible Effects Division, as detailed in the table below。
- **Tool−Raw**。When overall problem weighted {pos(toolraw,'estimate')}/{len(toolraw)} The model is positive. All land class is positive. {pos(toolraw,'equal')}/{len(toolraw)} One. Four earths and so on return. {pos(toolraw,'major_sensitivity')}/{len(toolraw)} One.。Gemini The overall difference between the three calibers is, in turn, {pp(gemini['estimate'],True)}、{pp(gemini['equal'],True)}、{pp(gemini['major_sensitivity'],True)} The difference between the small sample group is {rare_effects}。Qwen3.5-27B and all geographical groups, respectively {pp(class_example['estimate'],True)} and {pp(class_example['equal'],True)} Percentage。
- **Oracle−Tool**。After total land category {pos(oracle,'equal')}/{len(oracle)} The model is still positive. At least. {cfg['small_stratum_n']} The squares of the choreography, in general. {er_pos}/{er_n} Model×Ecoregions and {cl_pos}/{cl_n} Model×The class is positive.。L5 Yes. {er_l5}/{er_l5n} Model×Eco-regions are right.。85 There’s a section. {central_n} Way L5，of which {osp_85} Yes. OSP，The area. L5 The margin should be read in conjunction with the composition of the mission。 {link('ecoregion_results.csv','Ecozones by Outcome')} {link('land_cover_results.csv','Geographical results by category')}

### Ecoregion margin

{ecop}

### Main class differential

{lcp}

The last two summaries are at least in each cell {cfg['small_stratum_n']} Model of the choreography. The lower number and space are still intact in the results CSV。

### SGF、CMD、OSP

{leaf}

SGF and CMD The main source categories are forests, bushes,，OSP The geographical composition of the area is different.。Oracle−Tool The difference between the three submissions is one. {pp(median_val(sgf,'estimate'),True)}、{pp(median_val(cmd,'estimate'),True)} and {pp(median_val(osp,'estimate'),True)} The difference is mainly based on the percentage. SGF。RGB+CHM Relative RGB-only It’s... L5 The biggest drop in the middle is OSP。The group comparison within the three sub-tasks is based on the range of support for the corresponding cluster。

### Original total and geographical rights accuracy rate

{overall}

## 4 Content to be added to the paper

- Data build §4.6 Supplementary theme main source chart regrouped、7 Land-type and 3 One. EPA Number of questions for the level-III eco-region. 3b The same rule applies to the calculations.。
- Adding sub-sections of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub-levels of sub- Raw−RGB-only、Tool−Raw、Oracle−Tool，And show the total land rights. L5 Three subtasks.。
- The supplementary material contains the full task, hierarchy, pairing denominator and confidence interval of three master tables.。

## 5 R1-6 Rule 1 Pointback

**Reviewer comment**

> 6. Generalizability of the findings. The benchmark relies on a single underlying RGB–CHM data source, with shrubland accounting for approximately 60% of the instances. Additional class-wise and geographical analyses, preferably including an independent dataset, would help establish whether the identified limitations generalize beyond the current benchmark.

**English**

{english}

**Chinese Contrast**

{chinese}

## 6 Overwrite reconciliation and recurrence

- Three. EPA Ecozones, in situ categories, weighting of weights and samples, and three diagnostic comparisons have been calculated. {s['ae3_reconciled_accuracy_rows']} Line Accuracy、{s['ae3_reconciled_pair_rows']} Line pair result and AE-3 The count and point estimate are reconciled。
- New editions available Tool It’s... 7 The models are all connected. Small samples and empty combinations of support are kept in the master table.，L5 Show Alone SGF、CMD、OSP。
- Three master tables are... {link('ecoregion_results.csv','Eco-Segment Group')}、{link('land_cover_results.csv','Group of Earth')} and {link('micro_vs_equal_land_cover.csv','General and land-based rights')}。CSV Values stored in proportion。 {link('source_manifest.csv','Enter and code Hashi')} {link('config_snapshot.json','Analyse Configuration')}
- If the update is followed Tool And then, `--ae3-output` Point to the corresponding verified AE-3 The result directory is also available using a new version of the name. R1-6 The other part.。

```bash
{code}
```
"""
    (out/'R1-6_Original data location and ecological group statistics.md').write_text(report_text,encoding='utf-8')
