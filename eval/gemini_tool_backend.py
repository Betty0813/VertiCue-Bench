"""Targeted Gemini Tool-once repair; original evaluators and GPT data stay intact."""
import argparse
from collections import Counter
import concurrent.futures
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from urllib.parse import urlsplit

BASE = (__import__("pathlib").Path(__file__).resolve().parents[1] / 'eval')
ROOT = BASE / 'eval_results_full_tool_once'
MODEL = 'gemini-3.5-flash'
OUT = ROOT / MODEL
WORK = ROOT / '_maintenance/gemini_repair_20261125'
PROTOCOL = 'gemini-tool-once-final-v3-native-none'
PILOT_IDS = ['l1_3_35', 'l3_3_82', 'l5_1_67']
WRITE_LOCK = threading.Lock()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def record_event(value):
    value = {'time': datetime.now().isoformat(timespec='seconds'), **value}
    with WRITE_LOCK:
        print(json.dumps(value, ensure_ascii=False), flush=True)
        with (WORK / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + '\n')


def load_qa():
    result = {}
    for file in sorted((BASE / 'eval_data/VertiCueBench/oracle').glob('QA_*.jsonl')):
        for line in file.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                assert row['question_id'] not in result
                result[row['question_id']] = row
    assert len(result) == 1534
    return result


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    manifest_file = WORK / 'manifest.json'
    if manifest_file.exists():
        record_event({'event': 'prepared_already', 'manifest': str(manifest_file)})
        return
    qa = load_qa()
    files = sorted(OUT.glob('L*/*.json'))
    rows = {json.loads(file.read_text())['question_id']: (file, json.loads(file.read_text())) for file in files}
    empty = {qid for qid, (_, row) in rows.items() if not (row.get('raw') or '').strip()}
    missing = set(qa) - set(rows)
    assert len(rows) == 1526 and len(empty) == 126 and len(missing) == 8
    gpt = {str(file.relative_to(ROOT)): digest(file.read_bytes()) for file in sorted((ROOT / 'gpt-5-mini').glob('L*/*.json'))}
    assert len(gpt) == 1534
    healthy = {str(file.relative_to(ROOT)): digest(file.read_bytes()) for qid, (file, _) in rows.items() if qid not in empty}
    assert len(healthy) == 1400
    targets = []
    for qid in sorted(empty | missing):
        entry = {'question_id': qid, 'task': qa[qid]['task'], 'reason': 'empty' if qid in empty else 'missing'}
        if qid in rows:
            source, row = rows[qid]
            backup = WORK / 'backup' / row['task'] / source.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, backup)
            assert digest(source.read_bytes()) == digest(backup.read_bytes())
            entry.update(original_sha256=digest(source.read_bytes()), original_score=row['score'], backup=str(backup))
        targets.append(entry)
    manifest = {'prepared_at': datetime.now().isoformat(), 'model': MODEL, 'input': str(BASE / 'eval_data/VertiCueBench/oracle'),
                'output': str(OUT), 'protocol_version': PROTOCOL, 'target_count': 134, 'empty_count_before': 126,
                'missing_count_before': 8, 'targets': targets, 'gpt_hashes': gpt, 'healthy_gemini_hashes': healthy,
                'original_source_hashes': {name: digest((BASE / name).read_bytes()) for name in
                                           ['evaluate.py', 'utils_tool_once_unified.py', 'merge_eval_results.py']}}
    write_json(manifest_file, manifest)
    # Empty answers are invalid regardless of a grader's earlier yes/no response.
    corrections = []
    for qid in sorted(empty):
        source, row = rows[qid]
        old = row['score']
        row['score'] = {'correct': False, 'method': 'invalid_empty_response', 'parsed_answer': None}
        write_json(source, row)
        corrections.append({'question_id': qid, 'old_score': old, 'new_score': row['score']})
    write_json(WORK / 'empty_score_corrections.json', corrections)
    record_event({'event': 'prepared', 'empty_backups': len(empty), 'missing': len(missing),
                  'healthy_gemini_protected': len(healthy), 'gpt_protected': len(gpt)})




def selected_items(original, ids):
    wanted = set(ids)
    items = {}
    for file in sorted((BASE / 'eval_data/VertiCueBench/oracle').glob('QA_*.jsonl')):
        for item in original.load_qa_with_images(str(file), 'previews', read_bytes=False)['items']:
            if item['question_id'] in wanted:
                items[item['question_id']] = item
    assert set(items) == wanted
    return items


def serialize_message(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    return json.loads(json.dumps(vars(value), default=vars))


def safe_error(error, client):
    message = str(error)
    key = getattr(client, 'api_key', '')
    return message.replace(key, '<REDACTED>') if key else message


def call_capture(client, parameters, audit, path, stage, attempt):
    entry = {'stage': stage, 'attempt': attempt, 'started_at': datetime.now().isoformat(),
             'request': {'model': parameters['model'], 'tool_choice': parameters.get('tool_choice'),
                         'messages_sha256': digest(json.dumps(parameters['messages'], sort_keys=True,
                                                              ensure_ascii=False, default=serialize_message).encode()),
                         'tools': [t['function']['name'] for t in parameters.get('tools', [])],
                         'parallel_tool_calls': parameters.get('parallel_tool_calls'),
                         'temperature': parameters.get('temperature'), 'presence_penalty': parameters.get('presence_penalty')}}
    audit['responses'].append(entry)
    write_json(path, audit)
    start = time.monotonic()
    try:
        raw = client.chat.completions.with_raw_response.create(**parameters)
        response = raw.parse()
        entry['http_status'] = raw.http_response.status_code
        entry['request_id'] = raw.http_response.headers.get('x-request-id')
        entry['raw_response'] = raw.http_response.json()
        choice = response.choices[0] if response.choices else None
        message = choice.message if choice else None
        entry.update(seconds=time.monotonic() - start, finish_reason=getattr(choice, 'finish_reason', None),
                     content_nonempty=bool((getattr(message, 'content', None) or '').strip()),
                     returned_tool_calls=len(getattr(message, 'tool_calls', None) or []), status='received')
        write_json(path, audit)
        return response, entry
    except Exception as error:
        entry.update(status='request_error', seconds=time.monotonic() - start,
                     error_type=type(error).__name__, error=safe_error(error, client))
        write_json(path, audit)
        raise


def response_summary(entry):
    return {k: entry.get(k) for k in ['stage', 'attempt', 'finish_reason', 'content_nonempty', 'returned_tool_calls', 'seconds', 'status', 'error']}


def native_final_payload(messages, tools, parameters):
    """Map the same conversation to Gemini's native tool-control protocol."""
    assert len(tools) == 1
    system, user, assistant, tool_result, final = messages
    assistant = serialize_message(assistant) if not isinstance(assistant, dict) else assistant
    parts = []
    for part in user['content']:
        if part['type'] == 'text':
            parts.append({'text': part['text']})
        elif part['type'] == 'image_url':
            prefix, data = part['image_url']['url'].split(',', 1)
            assert prefix.startswith('data:') and prefix.endswith(';base64')
            parts.append({'inlineData': {'mimeType': prefix[5:-7], 'data': data}})
        else:
            raise ValueError('Unsupported original prompt part: ' + part['type'])
    model_parts = []
    if assistant.get('reasoning_content'):
        model_parts.append({'text': assistant['reasoning_content'], 'thought': True})
    if assistant.get('content'):
        model_parts.append({'text': assistant['content']})
    calls = assistant['tool_calls']
    assert len(calls) == 1 and calls[0]['id'] == tool_result['tool_call_id']
    call = calls[0]
    function_part = {'functionCall': {'name': call['function']['name'],
                                      'args': json.loads(call['function']['arguments'] or '{}')}}
    signature = ((call.get('extra_content') or {}).get('google') or {}).get('thought_signature')
    if not signature:
        signatures = [d['thoughtSignature'] for d in assistant.get('reasoning_details') or [] if d.get('thoughtSignature')]
        assert len(signatures) <= 1, 'Multiple thought signatures need an explicit part mapping'
        signature = signatures[0] if signatures else None
    if signature:
        function_part['thoughtSignature'] = signature
    model_parts.append(function_part)
    return {'systemInstruction': {'parts': [{'text': system['content']}]},
            'contents': [{'role': 'user', 'parts': parts}, {'role': 'model', 'parts': model_parts},
                         {'role': 'user', 'parts': [{'functionResponse': {'name': call['function']['name'],
                                                                        'response': json.loads(tool_result['content'])}}]},
                         {'role': 'user', 'parts': [{'text': final['content']}]}],
            'tools': [{'functionDeclarations': [tools[0]['function']]}],
            'toolConfig': {'functionCallingConfig': {'mode': 'NONE'}},
            'generationConfig': {'temperature': parameters['temperature'],
                                 'presencePenalty': parameters['presence_penalty']}}


def native_post(client, url, body):
    import httpx
    with httpx.Client(timeout=client.timeout) as native:
        return native.post(url, headers={'x-goog-api-key': client.api_key, 'content-type': 'application/json'}, json=body)


def native_answer(body):
    candidates = body.get('candidates') or []
    assert candidates, 'No native final response candidate'
    choice = candidates[0]
    parts = (choice.get('content') or {}).get('parts') or []
    assert not any(p.get('functionCall') for p in parts), 'Native final unexpectedly requests another tool'
    text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
    assert text.strip(), 'Native final contains no answer text'
    assert choice.get('finishReason') == 'STOP', 'Abnormal native final finish_reason'
    return text


def native_capture(client, body, audit, path, attempt):
    host = urlsplit(str(client.base_url))
    assert host.scheme == 'https' and host.hostname == 'api.inferera.com', 'Unexpected API destination'
    url = f'https://{host.netloc}/gemini/v1beta/models/{MODEL}:generateContent'
    entry = {'stage': 'final_native', 'attempt': attempt, 'started_at': datetime.now().isoformat(),
             'request': {'model': MODEL, 'protocol': 'gemini-native', 'url': url, 'tool_mode': 'NONE',
                         'body_sha256': digest(json.dumps(body, sort_keys=True).encode()),
                         'tools': [d['name'] for t in body.get('tools', []) for d in t['functionDeclarations']],
                         'temperature': body['generationConfig']['temperature'],
                         'presence_penalty': body['generationConfig']['presencePenalty']}}
    audit['responses'].append(entry)
    write_json(path, audit)
    start = time.monotonic()
    try:
        raw = native_post(client, url, body)
        entry.update(seconds=time.monotonic() - start, http_status=raw.status_code,
                     request_id=raw.headers.get('x-request-id'), status='received')
        result = raw.json()
        entry['raw_response'] = result
        choice = (result.get('candidates') or [{}])[0]
        parts = (choice.get('content') or {}).get('parts') or []
        entry.update(finish_reason=choice.get('finishReason'),
                     content_nonempty=any(bool((p.get('text') or '').strip()) for p in parts if not p.get('thought')),
                     returned_tool_calls=sum(bool(p.get('functionCall')) for p in parts))
        write_json(path, audit)
        raw.raise_for_status()
        return result, entry
    except Exception as error:
        entry.update(status='request_error', seconds=time.monotonic() - start,
                     error_type=type(error).__name__, error=safe_error(error, client))
        write_json(path, audit)
        raise


def run_item(item, original, evaluator, client, pilot=False):
    qid = item['question_id']
    audit_path = WORK / ('pilot' if pilot else 'response_audit') / item['task'] / (qid + '.json')
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {
        'question_id': qid, 'model': MODEL, 'responses': []}
    assert audit['question_id'] == qid and audit['model'] == MODEL
    audit['protocol_version'] = PROTOCOL
    tools = original._build_tools_for_record(item)
    assert len(tools) == 1
    name = tools[0]['function']['name']
    parameters = {'model': MODEL, 'temperature': 0.0, 'presence_penalty': 1.5}
    messages = [{'role': 'system', 'content': evaluator.system_prompt_with_tools},
                {'role': 'user', 'content': original.build_user_prompt(item, use_oracle=False, image_first=False)}]
    saved = [e for e in audit['responses'] if e['stage'] == 'tool' and e.get('validation') == 'ok']
    first_message = saved[-1]['raw_response']['choices'][0]['message'] if saved else None
    if first_message is None:
        assert not audit.get('executed_tool_calls'), 'Cannot re-query after a saved tool execution'
        for attempt in range(1, 3):
            try:
                first, entry = call_capture(client, {**parameters, 'messages': messages, 'tools': tools,
                                                    'tool_choice': 'required', 'parallel_tool_calls': False},
                                            audit, audit_path, 'tool', attempt)
                first_message = serialize_message(first.choices[0].message)
                calls = first_message.get('tool_calls') or []
                assert calls, 'Required tool call is absent'
                assert calls[0]['function']['name'] == name, 'Unexpected task tool'
                arguments = json.loads(calls[0]['function'].get('arguments') or '{}')
                assert isinstance(arguments, dict), 'Tool arguments are not an object'
                entry['validation'] = 'ok'
                write_json(audit_path, audit)
                break
            except Exception as error:
                if audit['responses']:
                    audit['responses'][-1]['validation_error'] = safe_error(error, client)
                    write_json(audit_path, audit)
                if attempt == 2:
                    raise
    audit['first_response_tool_call_count'] = len(first_message['tool_calls'])
    first_message = {**first_message, 'tool_calls': first_message['tool_calls'][:1]}
    call = first_message['tool_calls'][0]
    assert call['function']['name'] == name
    arguments = json.loads(call['function']['arguments'] or '{}')
    arguments['question_id'] = qid
    if audit.get('executed_tool_calls'):
        tool_log = audit['executed_tool_calls']
        assert len(tool_log) == 1 and tool_log[0]['name'] == name and tool_log[0]['args'] == arguments
        result = tool_log[0]['result']
    else:
        try:
            result = original._TOOL_FUNCTIONS[name](**arguments)
        except Exception as error:
            result = {'error': str(error), 'tool': name, 'args': arguments}
        tool_log = [{'name': name, 'args': arguments, 'result': result}]
        audit['executed_tool_calls'] = tool_log
        write_json(audit_path, audit)
    messages = messages + [first_message,
                           {'role': 'tool', 'tool_call_id': call['id'],
                            'content': json.dumps(result)},
                           {'role': 'user', 'content': original._FINAL_ANSWER_AFTER_TOOLS_PROMPT}]
    if pilot and not any(e['stage'] == 'legacy_final' for e in audit['responses']):
        try:
            _, legacy = call_capture(client, {**parameters, 'messages': messages}, audit, audit_path, 'legacy_final', 1)
            record_event({'event': 'pilot_legacy', 'question_id': qid, **response_summary(legacy)})
        except Exception as error:
            record_event({'event': 'pilot_legacy_error', 'question_id': qid, 'error': safe_error(error, client)})
    body = native_final_payload(messages, tools, parameters)
    no_definitions = {key: value for key, value in body.items() if key != 'tools'}
    bodies = [body, no_definitions]
    body_hashes = {digest(json.dumps(value, sort_keys=True).encode()) for value in bodies}
    final_text = None
    # Resume an already captured successful final without another paid request.
    for entry in reversed(audit['responses']):
        if entry.get('request', {}).get('body_sha256') in body_hashes and entry.get('http_status') == 200:
            try:
                final_text = native_answer(entry['raw_response'])
                entry['used_as_final'] = True
                break
            except AssertionError:
                pass
    attempts = []
    if final_text is None:
        for value in bodies:
            value_hash = digest(json.dumps(value, sort_keys=True).encode())
            used_attempts = sum(e.get('request', {}).get('body_sha256') == value_hash and e.get('status') == 'received'
                                for e in audit['responses'])
            attempts.extend((value, attempt) for attempt in range(used_attempts + 1, 3))
    for index, (body, attempt) in enumerate(attempts):
        try:
            response, entry = native_capture(client, body, audit, audit_path, attempt)
            final_text = native_answer(response)
            entry['validation'] = 'ok'
            entry['used_as_final'] = True
            write_json(audit_path, audit)
            break
        except Exception as error:
            if audit['responses']:
                audit['responses'][-1]['validation_error'] = safe_error(error, client)
                write_json(audit_path, audit)
            if index == len(attempts) - 1:
                raise
    assert final_text and len(tool_log) == 1
    usage = Counter()
    diagnostic_usage = Counter()
    for entry in audit['responses']:
        is_inference = entry['stage'] in {'tool', 'final_native'} or entry.get('used_as_final')
        target = usage if is_inference else diagnostic_usage
        reported = (entry.get('raw_response') or {}).get('usage') or {}
        native_usage = (entry.get('raw_response') or {}).get('usageMetadata') or {}
        if native_usage:
            reported = {'prompt_tokens': native_usage.get('promptTokenCount', 0),
                        'completion_tokens': (native_usage.get('candidatesTokenCount', 0) or 0)
                                             + (native_usage.get('thoughtsTokenCount', 0) or 0),
                        'total_tokens': native_usage.get('totalTokenCount', 0)}
        for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']:
            target[key] += reported.get(key, 0) or 0
    audit['status'] = 'ok'
    write_json(audit_path, audit)
    prediction = {'question_id': qid, 'task': item['task'], 'gt': item['gt'], 'raw': final_text,
                  'tool_calls': tool_log, 'usage': dict(usage),
                  'responses': [x for x in audit['responses'] if x['stage'] in {'tool', 'final_native'} or x.get('used_as_final')],
                  'inference_status': 'ok', 'protocol_version': PROTOCOL,
                  'repair_run': WORK.name, 'response_audit': str(audit_path),
                  'score': {'correct': None, 'method': 'pending_local_review',
                            'parsed_answer': original.parse_answer_from_output(final_text)}}
    if diagnostic_usage:
        prediction['diagnostic_extra_usage'] = dict(diagnostic_usage)
    return prediction, audit


def pilot():
    manifest = json.loads((WORK / 'manifest.json').read_text())
    assert set(PILOT_IDS).issubset({x['question_id'] for x in manifest['targets']})
    original, evaluator, client = runtime()
    items = selected_items(original, PILOT_IDS)
    results = []
    for qid in PILOT_IDS:
        staged = WORK / 'staged' / items[qid]['task'] / (qid + '.json')
        if valid_repair(staged):
            prediction = json.loads(staged.read_text())
            audit = json.loads(Path(prediction['response_audit']).read_text())
        else:
            prediction, audit = run_item(items[qid], original, evaluator, client, pilot=True)
            write_json(staged, prediction)
        summaries = [response_summary(x) for x in audit['responses']]
        result = {'question_id': qid, 'raw_nonempty': bool(prediction['raw'].strip()),
                  'tool_calls': len(prediction['tool_calls']), 'responses': summaries}
        results.append(result)
        record_event({'event': 'pilot_fixed', **result})
    write_json(WORK / 'pilot_summary.json', results)


def valid_repair(path):
    if not path.is_file():
        return False
    row = json.loads(path.read_text())
    return (row.get('repair_run') == WORK.name and row.get('protocol_version') == PROTOCOL
            and row.get('inference_status') == 'ok' and bool((row.get('raw') or '').strip())
            and len(row.get('tool_calls') or []) == 1)


def run():
    manifest = json.loads((WORK / 'manifest.json').read_text())
    pilots = json.loads((WORK / 'pilot_summary.json').read_text())
    assert len(pilots) == 3 and all(x['raw_nonempty'] and x['tool_calls'] == 1 for x in pilots)
    for target in manifest['targets']:
        path = OUT / target['task'] / (target['question_id'] + '.json')
        staged = WORK / 'staged' / target['task'] / path.name
        if not valid_repair(path) and valid_repair(staged):
            write_json(path, json.loads(staged.read_text()))
    remaining = [x for x in manifest['targets'] if not valid_repair(OUT / x['task'] / (x['question_id'] + '.json'))]
    original, evaluator, client = runtime()
    items = selected_items(original, [x['question_id'] for x in remaining])
    record_event({'event': 'repair_start', 'total_targets': 134, 'pilot_results_reused': 134 - len(remaining),
                  'remaining': len(remaining), 'workers': 12})
    done = 134 - len(remaining)
    errors = []
    def process(target):
        qid = target['question_id']
        prediction, _ = run_item(items[qid], original, evaluator, client)
        assert qid in {x['question_id'] for x in manifest['targets']}
        write_json(OUT / target['task'] / (qid + '.json'), prediction)
        return qid
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(process, target): target for target in remaining}
        for future in concurrent.futures.as_completed(futures):
            target = futures[future]
            try:
                qid = future.result()
                record_event({'event': 'repaired', 'question_id': qid})
            except Exception as error:
                entry = {'question_id': target['question_id'], 'error': safe_error(error, client)}
                errors.append(entry)
                record_event({'event': 'repair_error', **entry})
            done += 1
            if done % 10 == 0 or done == 134:
                record_event({'event': 'progress', 'processed': done, 'targets': 134, 'errors': len(errors)})
    write_json(WORK / 'repair_errors.json', errors)
    assert not errors, f'{len(errors)} repairs remain unsuccessful; see repair_errors.json'
    record_event({'event': 'inference_repair_complete', 'valid_targets': 134, 'next': 'local score audit and merge'})


