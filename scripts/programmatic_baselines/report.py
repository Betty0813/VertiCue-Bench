"""Compare program submissions with the matched Raw and Tool results."""
import argparse
import csv
import hashlib
import importlib
import json
import math
import sys
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
MODEL = 'Qwen3.5-9B'
METHODS = ('Raw', 'Tool', 'SP-CHM', 'PGU-Check')
RUN_DIRS = {'SP-CHM': 'sp_chm', 'PGU-Check': 'pgu_check'}
L5_NAMES = {'L5-1': 'SGF', 'L5-2': 'CMD', 'L5-3': 'OSP'}
MEASURES = ('model_requests', 'code_executions', 'chm_queries', 'input_tokens', 'output_tokens',
            'total_tokens', 'elapsed_seconds')
PENDING = {'infrastructure_error', 'infra_error_pending', 'not_started'}


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def references(directory, questions, scorer):
    source = {r['condition']: r for r in csv_rows(directory / 'run_manifest.csv')
              if r['model'] == MODEL and r['condition'] in METHODS[:2]}
    if source.keys() != set(METHODS[:2]) or source['Tool']['protocol'] != 'tool_once_task_geometry':
        raise ValueError('Reference directory lacks Qwen3.5-9B Raw and matching single-query Tool results.')
    for condition, manifest in source.items():
        if scorer.fingerprint(Path(manifest['path'])) != manifest['sha256']:
            raise ValueError(f'{condition} predictions changed since the Reference directory was frozen.')
    rows = {c: {} for c in source}
    for row in csv_rows(directory / 'per_question_results.csv'):
        c, qid = row['condition'], row['question_id']
        if row['model_id'] != MODEL or c not in rows:
            continue
        q = questions[c][qid]
        if qid in rows[c] or row['task'] != q['task'] or row['gt'] != q['gt'] or row['run_id'] != source[c]['run_id']:
            raise ValueError(f'Archived reference mismatch: {c}/{qid}')
        y = None if row['unified_correct'] == '' else int(row['unified_correct'])
        if y not in (None, 0, 1):
            raise ValueError(f'Invalid archived correctness: {c}/{qid}')
        rows[c][qid] = dict(question_id=qid, task=q['task'], gt=q['gt'], chance=q['chance'],
                            scene_group=row['scene_group'], unified_correct=y, output_status=row['output_status'],
                            parsed_answer=row['parsed_answer'], prediction_path=row['prediction_path'],
                            archived_correct={'True': True, 'False': False}.get(row['archived_correct']),
                            chm_queries=(int(row['archived_tool_calls']) if row['archived_tool_calls'] else
                                        0 if c == 'Raw' else None))
    for c in rows:
        if rows[c].keys() != questions[c].keys():
            raise ValueError(f'Incomplete per-question reference: {c}')
    return rows, source


def numeric(value, name, qid):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid {name}: {qid}')
    return value


def score_submission(raw, question, scorer):
    result = scorer.score({'raw': raw}, question)
    if result[0] != 'invalid_answer' or question['question_type'] != 'unique_multiple_choice':
        return result
    # The scorer already recognizes "letter. exact option text". Try each displayed
    # letter with that same mapping and accept only a unique match.
    from core import mapping
    matches = [key for key in question['answer_space'] if mapping(f'{key}. {raw}', question) == key]
    if len(matches) != 1:
        return result
    status, answer, score, _ = scorer.score({'raw': matches[0]}, question)
    return status, answer, score, 'unique_displayed_option'


def usable_measurements(trace):
    statistics = ('point_height', 'mean', 'median', 'std', 'p10', 'p90', 'min', 'max', 'var')
    return sum(bool(value.get('success')) and any(
        type(value.get(k)) in (float, int) and math.isfinite(value[k]) for k in statistics)
        for value in (entry.get('result') or {} for entry in trace))


def score_new(directory, questions, groups, scorer, method):
    rows = {}
    for p in sorted(directory.glob('*.json')):
        r = read_json(p)
        qid = r['question_id']
        if qid in rows or qid not in questions or p.stem != qid:
            raise ValueError(f'Unexpected or duplicate question: {p}')
        q = questions[qid]
        if r['task'] != q['task'] or r['method'] != RUN_DIRS[method]:
            raise ValueError(f'Task or method mismatch: {p}')
        state = r['status']
        if state in PENDING - {'not_started'}:
            status, answer, score, reason = 'infra_error_pending', None, None, r.get('error')
        elif state == 'submitted':
            raw = r['final_answer']
            status, answer, score, reason = score_submission(raw, q, scorer)
            if score is None:
                status, score = 'invalid_answer', 0
        elif state in {'program_failure', 'submission_failure', 'length_truncated'}:
            status, answer, score, reason = state, None, 0, state
        else:
            raise ValueError(f'Unknown execution status {state}: {p}')
        costs = {k: numeric(r.get(k), k, qid) for k in MEASURES}
        if costs['input_tokens'] is not None and costs['output_tokens'] is not None:
            costs['total_tokens'] = costs['input_tokens'] + costs['output_tokens']
        paths = Counter(e.get('parse_path') for e in r.get('trajectory', []) if e.get('event_type')=='llm_call')
        # Older 'steps' was the number of attempted model requests. No legacy
        # field measured actual Python executions.
        if 'model_requests' not in r:
            costs['model_requests'] = numeric(r.get('steps'), 'steps', qid)
        if 'chm_queries' not in r:
            costs['chm_queries'] = numeric(r.get('tool_calls'), 'tool_calls', qid)
        if costs['chm_queries'] != len(r['tool_trace']) or costs['chm_queries'] > 12:
            raise ValueError(f'Tool budget or trace mismatch: {p}')
        if costs['model_requests'] is None or costs['model_requests'] > (1 if method == 'SP-CHM' else 5):
            raise ValueError(f'Round budget mismatch: {p}')
        if costs['code_executions'] is not None and costs['code_executions'] > costs['model_requests']:
            raise ValueError(f'Execution count exceeds model requests: {p}')
        rows[qid] = dict(question_id=qid, task=q['task'], gt=q['gt'], chance=q['chance'],
                         scene_group=groups[qid], unified_correct=score, parsed_answer=answer,
                         archived_correct=None, output_status=status, execution_status=state,
                         parse_reason=reason, prediction_path=str(p), attempt_index=r.get('attempt_index',1),
                         length_truncated_responses=paths['length_truncated'], format_failure_responses=paths['format_failure'],
                         usable_measurements=usable_measurements(r['tool_trace']), **costs)
    for qid in questions.keys() - rows.keys():
        rows[qid] = dict(question_id=qid, task=questions[qid]['task'], execution_status='not_started',
                         output_status='not_started', unified_correct=None, parsed_answer=None, attempt_index=0)
    return rows


def write_completion(out, runs, core):
    out.mkdir(parents=True, exist_ok=True)
    counts = []
    for method, rows in runs.items():
        states = Counter(r['execution_status'] for r in rows.values())
        n = len(rows)
        submitted = states['submitted']
        completed = [r for r in rows.values() if r['execution_status'] not in PENDING]
        terminal = len(completed)
        valid = sum(r['parsed_answer'] is not None for r in completed)
        correct = sum(r['unified_correct']==1 for r in completed)
        used = sum(r['chm_queries'] > 0 for r in completed)
        totals = {}
        for key in MEASURES[:-1]:
            observed = [r[key] for r in completed if r.get(key) is not None]
            totals['sum_'+key] = sum(observed) if observed else None
            totals['n_'+key] = len(observed)
        counts.append(dict(method=method, expected=n, completed=terminal, completion_rate=terminal/n,
                           submitted=submitted, valid_submissions=valid,
                           valid_submission_rate_among_completed=valid/terminal if terminal else None,
                           questions_using_chm=used, tool_use_rate_among_completed=used/terminal if terminal else None,
                           submissions_without_query=sum(r['execution_status']=='submitted' and r['chm_queries']==0 for r in completed),
                           submissions_without_valid_measurement=sum(r['execution_status']=='submitted'
                               and r['usable_measurements']==0 for r in completed),
                           invalid_submissions=sum(r['output_status']=='invalid_answer' for r in rows.values()),
                           program_failures=states['program_failure'], submission_failures=states['submission_failure'],
                           length_truncated_terminal=states['length_truncated'],
                           length_truncated_responses=sum(r['length_truncated_responses'] for r in completed),
                           completed_questions_with_length_truncation=sum(r['length_truncated_responses']>0 for r in completed),
                           format_failure_responses=sum(r['format_failure_responses'] for r in completed),
                           infrastructure_pending=states['infrastructure_error'] + states['infra_error_pending'],
                           not_started=states['not_started'],
                           infrastructure_retries=sum(max(0,r['attempt_index']-1) for r in rows.values()),
                           correct_among_completed=correct, accuracy_among_completed=correct/terminal if terminal else None,
                           **totals))
    core.write_csv(out/'completion.csv', counts)
    return counts


def cost_rows(data, core):
    result = []
    for c in METHODS:
        rows = data[MODEL, c]
        for scope, tasks in core.scope_tasks({r['task'] for r in rows.values()}):
            selected = [r for r in rows.values() if r['task'] in tasks]
            new = c in RUN_DIRS
            executions = Counter(r.get('execution_status') for r in selected)
            invalid = sum(r['output_status'] == 'invalid_answer' for r in selected)
            failures = executions['program_failure'] + executions['submission_failure']
            used = sum(r['chm_queries']>0 for r in selected if r.get('chm_queries') is not None)
            item = dict(condition=c, scope=scope, n=len(selected), tool_budget=0 if c=='Raw' else 1 if c=='Tool' else 12,
                        program_failures=executions['program_failure'] if new else None,
                        submission_failures=executions['submission_failure'] if new else None,
                        execution_or_submission_failure_rate=failures/len(selected) if new else None,
                        invalid_submitted_answers=invalid if new else None,
                        valid_submission_rate=sum(r['parsed_answer'] is not None for r in selected)/len(selected) if new else None,
                        questions_using_chm=used if new else None, tool_use_rate=used/len(selected) if new else None,
                        submissions_without_valid_measurement=sum(r['execution_status']=='submitted' and r['usable_measurements']==0
                            for r in selected) if new else None,
                        length_truncated_terminal=executions['length_truncated'] if new else None,
                        length_truncated_responses=sum(r['length_truncated_responses'] for r in selected) if new else None,
                        infrastructure_retries=sum(r['attempt_index']-1 for r in selected) if new else None)
            for key in MEASURES:
                values = [r[key] for r in selected if r.get(key) is not None]
                item['n_' + key] = len(values)
                item['sum_' + key] = sum(values) if values else None
                item['mean_' + key] = sum(values) / len(values) if values else None
            result.append(item)
    return result


def write_attempt_costs(run_root, runs, completion, core):
    """Account for archived infrastructure attempts separately from scored final attempts."""
    output = []
    for summary in completion:
        method = summary['method']
        failed = []
        for qid, row in runs[method].items():
            if row['attempt_index'] < 2 and row['execution_status'] not in PENDING - {'not_started'}:
                continue
            files = sorted((run_root/RUN_DIRS[method]/'attempts'/qid).glob('*.json'))
            for f in files or [Path(row['prediction_path'])]:
                attempt = read_json(f)
                if attempt['status'] in PENDING - {'not_started'}:
                    failed.append(attempt)
        item = dict(method=method, completed=summary['completed'], infrastructure_attempts=len(failed))
        for key in ('model_requests','code_executions','chm_queries','input_tokens','output_tokens'):
            values = [r[key] for r in failed if r.get(key) is not None]
            item['infra_observed_'+key] = sum(values)
            item['infra_unknown_'+key] = len(failed)-len(values)
            item['all_observed_'+key] = (summary['sum_'+key] or 0) + sum(values)
            item['all_unknown_'+key] = summary['completed']-summary['n_'+key]+len(failed)-len(values)
        item['all_observed_total_tokens'] = item['all_observed_input_tokens'] + item['all_observed_output_tokens']
        output.append(item)
    core.write_csv(run_root/'report'/'attempt_costs.csv',output)


def smoke_report(run_root, questions, scorer, core):
    ids = read_json(Path(__file__).parent / 'configs/common.json')['smoke_ids']
    selected = {qid: questions[qid] for qid in ids}
    levels = {q['task'].split('-')[0] for q in selected.values()}
    if len(selected) != 6 or levels != {'L1', 'L2', 'L3', 'L4', 'L5'} or not any(q['task']=='L1-2' for q in selected.values()):
        raise ValueError('The six frozen smoke items must include L1-2 and cover all five levels.')
    output = []
    runs, evidence = {}, []
    for method, sub in RUN_DIRS.items():
        directory = run_root / sub
        if (directory / 'config_snapshot.json').exists():
            snapshot = read_json(directory / 'config_snapshot.json')
            if snapshot['scope'] != 'smoke' or snapshot['settings']['smoke_ids'] != ids:
                raise ValueError(f'Smoke scope or fixed question identifiers differ: {directory}')
        elif (directory/'records').exists():
            raise ValueError(f'Missing smoke configuration snapshot: {directory}')
        scored = score_new(directory / 'records', selected, dict.fromkeys(ids), scorer, method)
        runs[method] = scored
        for qid in ids:
            row = scored[qid]
            parsed = row['parsed_answer'] is not None
            state = row['execution_status']
            record = read_json(Path(row['prediction_path'])) if state!='not_started' else {}
            events = record.get('trajectory', [])
            requests = [e for e in events if e.get('event_type')=='model_request']
            paths = Counter(e['parse_path'] for e in events if e.get('event_type')=='llm_call' and 'parse_path' in e)
            first = requests[0] if requests else {}
            preview = REPO / selected[qid]['images']['previews']
            sha = hashlib.sha256(preview.read_bytes()).hexdigest() if first else None
            images_ok = bool(first) and [im.get('sha256') for im in first['last_user_images']] == [sha]
            usable = usable_measurements(record.get('tool_trace', []))
            executions = {e['step_index']:e for e in events if e.get('event_type')=='execution'}
            for req in requests[1:]:
                previous_stdout = executions.get(req['step_index']-1, {}).get('stdout','')
                next_input = req['last_user_text']
                matched = [line for line in previous_stdout.splitlines()
                           if line.strip() and not line.startswith('[SHOW:') and line in next_input]
                evidence.append(dict(method=method, question_id=qid, next_step_index=req['step_index'],
                                     previous_stdout=previous_stdout, next_request_user_text=next_input,
                                     matching_stdout_lines=matched, record_path=row['prediction_path']))
            output.append(dict(method=method, question_id=qid, task=row['task'],
                               execution_status=state, correct=row['unified_correct'], answer=row['parsed_answer'],
                               expected_answer_format=selected[qid]['question_type'],
                               parseable_submission=parsed,
                               scoring_disposition=row['output_status'],
                               submitted_text=record.get('final_answer'), answer_parse_reason=row.get('parse_reason'),
                               official_parses=paths['official'] if paths else None,
                               compatible_parses=paths['single_python_block'] if paths else None,
                               format_failures=paths['format_failure'] if paths else None,
                               length_truncated_responses=paths['length_truncated'] if paths else None,
                               question_matches=first.get('last_user_text')==selected[qid]['question'],
                               original_preview_matches=images_ok, usable_measurements=usable,
                               recorded_requests=len(requests), attempt_index=row['attempt_index'],
                               **{key:row.get(key) for key in MEASURES}))
    report_dir = run_root / 'report'
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / 'smoke_scoring.csv'
    core.write_csv(path, output)
    write_completion(report_dir, runs, core)
    core.write_json(report_dir/'smoke_feedback.json', evidence)
    print(path)


def render(out, metrics, costs):
    text = ["# Programmatic reasoning results", "",
            "Accuracy pools questions within each level and across all five levels.", "",
            "| Method | L1 | L2 | L3 | L4 | L5 | Overall | Scored |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        rows = {r["scope"]: r for r in metrics if r["condition"] == method and r["aggregation"] == "item_micro"}
        scores = [rows[k]["accuracy"] for k in ("L1", "L2", "L3", "L4", "L5", "Overall")]
        text.append(f"| {method} | " + " | ".join(f"{v:.2%}" if v is not None else "—" for v in scores)
                    + f" | {rows['Overall']['n']} |")
    text += ["", "## Execution reliability", ""]
    for row in costs:
        if row["scope"] == "Overall" and row["condition"] in RUN_DIRS:
            text.append(f"- {row['condition']} submitted valid answers on {row['valid_submission_rate']:.2%} of "
                        f"{row['n']} questions.")
    text += ["", "See paired.csv for differences and adjusted tests, cost.csv for resource use, "
             "and scores.csv for per-question outcomes."]
    (out / "programmatic_results.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='Check parser integration on the smoke runs only.')
    parser.add_argument('--run-root',type=Path,help='Override the scope directory containing both method runs.')
    parser.add_argument('--reference-dir','--ae3-archive', type=Path, default=REPO / 'outputs/statistical_analysis/main_comparison')
    args=parser.parse_args()
    if args.run_root is None:
        args.run_root=REPO/'outputs/programmatic_baselines'/('smoke' if args.smoke else 'full')
    sys.path.insert(0,str(REPO/'scripts/statistical_analysis'))
    scorer=importlib.import_module('run')
    core=importlib.import_module('core')
    audits=importlib.import_module('audits')
    raw,_,_=audits.load(audits.QA/'VertiCueBench/raw',audits.GT)
    if args.smoke:
        smoke_report(args.run_root, raw, scorer, core)
        return
    cfg = read_json(Path(__file__).parent / "configs/common.json")
    n_expected = cfg["expected_samples"]
    t_expected = cfg["expected_tasks"]
    if (len(raw) != n_expected
            or len({q["task"] for q in raw.values()}) != t_expected):
        raise ValueError(
            f"Expected {n_expected} questions across {t_expected} tasks."
        )
    questions={c: raw for c in METHODS}
    groups=core.groups(raw)
    snapshots,runs={},{}
    for c,sub in RUN_DIRS.items():
        directory=args.run_root/sub
        if (directory/'config_snapshot.json').exists():
            snapshot=read_json(directory/'config_snapshot.json')
            if snapshot['scope']!='full' or snapshot['settings']['model']!='Qwen/Qwen3.5-9B':
                raise ValueError(f'{c} is not the requested full formal Qwen3.5-9B run.')
            for key in ("expected_samples", "expected_tasks", "tool_budget", "temperature", "presence_penalty",
                        "max_tokens", "image_field", "input_dir"):
                if snapshot["settings"].get(key) != cfg[key]:
                    raise ValueError(f"{c} run differs from the released configuration on {key}.")
            snapshots[c]=snapshot
        elif (directory/'records').exists():
            raise ValueError(f'Missing full configuration snapshot: {directory}')
        runs[c]=score_new(directory/'records',raw,groups,scorer,c)
    out=args.run_root/'report'
    counts=write_completion(out,runs,core)
    write_attempt_costs(args.run_root,runs,counts,core)
    if any(r['completed'] != r['expected'] for r in counts):
        for r in counts:
            print(f"{r['method']}: completed {r['completed']}/{r['expected']} "
                  f"({r['completion_rate']:.1%}), infrastructure pending {r['infrastructure_pending']}, "
                  f"not started {r['not_started']}.")
        print(f"Partial run: completion only. {out/'completion.csv'}")
        return
    data,source=references(args.reference_dir,questions,scorer)
    for method, records in data.items():
        for qid, r in records.items():
            if r["scene_group"] != groups[qid] or r["unified_correct"] is None:
                raise ValueError(f"Incomplete or mismatched reference for {method}/{qid}")
    data.update(runs)
    versions={c:m['version'] for c,m in source.items()}
    versions.update({c:'structured-program' for c in runs})
    meta=read_json(args.reference_dir/'analysis_metadata.json')
    for key in ('checkpoint','model','tool_budget','temperature','presence_penalty','max_tokens','input_dir','image_field'):
        if snapshots['SP-CHM']['settings'][key]!=snapshots['PGU-Check']['settings'][key]:
            raise ValueError(f'Formal method configurations disagree on {key}.')
    boot={'main':core.Bootstrap(raw,meta['bootstrap_draws'],meta['seed'])}
    data={(MODEL,c):v for c,v in data.items()}
    leaf,agg=scorer.summary_metrics(data,boot,{(MODEL,c):v for c,v in versions.items()})
    metrics=leaf+agg
    for row in metrics:
        if row['condition'] in RUN_DIRS:
            row['evidence']='new_full_experiment'
    families=[dict(a=a,b=b,models=[MODEL],name=f'{a}-{b}',groups=['leaf','main']) for a,b in
              [('SP-CHM','PGU-Check'),('Raw','SP-CHM'),('Tool','SP-CHM')]]
    paired=scorer.paired_metrics({'families':families},data,boot,questions)
    costs=cost_rows(data,core)
    for filename,rows in [('accuracy.csv',metrics),('paired.csv',paired),('cost.csv',costs)]:
        core.write_csv(out/filename,rows)
    core.write_csv(out/'scores.csv',[dict(condition=c,**r) for (_,c),rows in data.items() for r in rows.values()])
    core.write_json(out/'sources.json',{'archive':str(args.reference_dir),'reference_runs':source,'new_runs':snapshots,
                                       'seed':meta['seed'],'draws':meta['bootstrap_draws'],'scoring':meta['scoring']})
    render(out,metrics,costs)
    print(out/'programmatic_results.md')


if __name__=='__main__':
    main()
