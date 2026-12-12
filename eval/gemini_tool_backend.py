"""Gemini Tool-once adapter for evaluation through a compatible API gateway."""

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote, urlsplit

PROTOCOL = "gemini-tool-once-final-v3-native-none"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding="utf-8")
    temporary.replace(path)


def serialize_message(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    return json.loads(json.dumps(vars(value), default=vars))


def safe_error(error, key):
    message = str(error)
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
                     error_type=type(error).__name__, error=safe_error(error, getattr(client, 'api_key', '')))
        write_json(path, audit)
        raise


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
    generation = {
        'temperature': parameters['temperature'],
        'presencePenalty': parameters['presence_penalty'],
    }
    if parameters.get('max_tokens') is not None:
        generation['maxOutputTokens'] = parameters['max_tokens']
    return {'systemInstruction': {'parts': [{'text': system['content']}]},
            'contents': [{'role': 'user', 'parts': parts}, {'role': 'model', 'parts': model_parts},
                         {'role': 'user', 'parts': [{'functionResponse': {'name': call['function']['name'],
                                                                        'response': json.loads(tool_result['content'])}}]},
                         {'role': 'user', 'parts': [{'text': final['content']}]}],
            'tools': [{'functionDeclarations': [tools[0]['function']]}],
            'toolConfig': {'functionCallingConfig': {'mode': 'NONE'}},
            'generationConfig': generation}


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

def native_model_url(client, model, native_base_url):
    chat = urlsplit(str(client.base_url))
    base = urlsplit(native_base_url) if native_base_url else chat._replace(
        path="/gemini/v1beta", query="", fragment=""
    )
    if (base.scheme not in {"http", "https"} or not base.hostname
            or base.username or base.password or base.query or base.fragment):
        raise ValueError("Provide a Gemini native API base URL ending in its API version.")
    return f"{base.geturl().rstrip('/')}/models/{quote(model, safe='')}:generateContent"


def native_capture(client, url, key, model, body, audit, path, attempt):
    import httpx

    entry = {
        "stage": "final_native",
        "attempt": attempt,
        "started_at": datetime.now().isoformat(),
        "request": {
            "model": model, "protocol": "gemini-native", "tool_mode": "NONE",
            "body_sha256": digest(json.dumps(body, sort_keys=True).encode()),
        },
    }
    audit["responses"].append(entry)
    start = time.monotonic()
    try:
        with httpx.Client(timeout=client.timeout) as native:
            response = native.post(url, headers={"x-goog-api-key": key}, json=body)
        entry.update(http_status=response.status_code,
                     request_id=response.headers.get("x-request-id"),
                     seconds=time.monotonic() - start)
        response.raise_for_status()
        entry["raw_response"] = response.json()
        text = native_answer(entry["raw_response"])
        entry["status"] = "received"
        entry["validation"] = "ok"
        return text
    except Exception as error:
        entry.update(status="request_error", seconds=time.monotonic() - start,
                     error_type=type(error).__name__, error=safe_error(error, key))
        raise
    finally:
        write_json(path, audit)


def run_item(item, protocol, client, *, model, system_prompt, audit_path,
             temperature=0.0, image_first=False, max_tokens=None,
             native_base_url=None, native_api_key=None):
    """Execute one CHM query and finish with native Gemini tool calling disabled."""
    qid = item["question_id"]
    tools = protocol._build_tools_for_record(item)
    if len(tools) != 1:
        raise ValueError(f"{qid}: expected one task-specific CHM tool")
    name = tools[0]["function"]["name"]
    parameters = {"model": model, "temperature": temperature, "presence_penalty": 1.5}
    if max_tokens is not None:
        parameters["max_tokens"] = max_tokens
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": protocol.build_user_prompt(
            item, use_oracle=False, image_first=image_first
        )},
    ]
    url = native_model_url(client, model, native_base_url)
    if not native_api_key and urlsplit(url).netloc != urlsplit(str(client.base_url)).netloc:
        raise ValueError("Set GEMINI_NATIVE_API_KEY when using a separate native API host.")
    key = native_api_key or client.api_key
    request_id = digest(json.dumps(
        [qid, parameters, messages, tools, url], sort_keys=True
    ).encode())
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("input_sha256") != request_id:
            raise ValueError(f"{qid}: cached request differs. Choose a separate output directory.")
    else:
        audit = {"question_id": qid, "model": model, "protocol_version": PROTOCOL,
                 "input_sha256": request_id, "responses": []}

    first_message = next((
        entry["raw_response"]["choices"][0]["message"]
        for entry in reversed(audit["responses"])
        if entry["stage"] == "tool" and entry.get("validation") == "ok"
    ), None)
    if first_message is None:
        for attempt in range(1, 3):
            try:
                first, entry = call_capture(
                    client, {**parameters, "messages": messages, "tools": tools,
                             "tool_choice": "required", "parallel_tool_calls": False},
                    audit, audit_path, "tool", attempt,
                )
                first_message = serialize_message(first.choices[0].message)
                calls = first_message.get("tool_calls") or []
                if not calls or calls[0]["function"]["name"] != name:
                    raise ValueError("The response did not call the task-specific CHM tool.")
                args = json.loads(calls[0]["function"].get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                entry["validation"] = "ok"
                write_json(audit_path, audit)
                break
            except Exception as error:
                audit["responses"][-1]["validation_error"] = safe_error(error, client.api_key)
                write_json(audit_path, audit)
                if attempt == 2:
                    raise

    call = first_message["tool_calls"][0]
    first_message = {**first_message, "tool_calls": [call]}
    args = json.loads(call["function"].get("arguments") or "{}")
    args["question_id"] = qid
    tool_log = audit.get("executed_tool_calls")
    if tool_log is None:
        try:
            result = protocol._TOOL_FUNCTIONS[name](**args)
        except Exception as error:
            result = {"error": str(error), "tool": name, "args": args}
        tool_log = [{"name": name, "args": args, "result": result}]
        audit["executed_tool_calls"] = tool_log
        write_json(audit_path, audit)
    else:
        result = tool_log[0]["result"]

    messages += [
        first_message,
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)},
        {"role": "user", "content": protocol._FINAL_ANSWER_AFTER_TOOLS_PROMPT},
    ]
    body = native_final_payload(messages, tools, parameters)
    alternate = {k: v for k, v in body.items() if k != "tools"}
    final = next((
        entry for entry in reversed(audit["responses"])
        if entry["stage"] == "final_native" and entry.get("validation") == "ok"
    ), None)
    if final is None:
        for candidate in (body, alternate):
            for attempt in range(1, 3):
                try:
                    final_text = native_capture(
                        client, url, key, model, candidate, audit, audit_path, attempt
                    )
                    final = audit["responses"][-1]
                    break
                except Exception:
                    if candidate is alternate and attempt == 2:
                        raise
            if final is not None:
                break
    else:
        final_text = native_answer(final["raw_response"])

    usage = Counter()
    for entry in audit["responses"]:
        received = entry.get("raw_response", {})
        reported = received.get("usage") or {}
        if entry is final:
            native = received.get("usageMetadata") or {}
            reported = {
                "prompt_tokens": native.get("promptTokenCount"),
                "completion_tokens": (native.get("candidatesTokenCount") or 0)
                                     + (native.get("thoughtsTokenCount") or 0),
                "total_tokens": native.get("totalTokenCount"),
            }
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[field] += reported.get(field) or 0
    audit["status"] = "ok"
    write_json(audit_path, audit)
    return {
        "raw": final_text, "tool_calls": tool_log, "usage": dict(usage),
        "responses": audit["responses"], "inference_status": "ok",
        "protocol_version": PROTOCOL, "response_audit": str(audit_path),
    }
