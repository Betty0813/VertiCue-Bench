"""24B/27B tool protocol repair; retain native model tokenizers and task tools."""

import json
import os
from pathlib import Path
import re
import threading

import utils as original

PROTOCOL_VERSION = "large-tool-once-v2"
_TOKENIZERS = {}
_TOKENIZER_LOCK = threading.Lock()


class ToolProtocolError(RuntimeError):
    pass


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _decode_tokens(ids):
    if not isinstance(ids, list):
        return None
    tokenizer_path = os.environ.get("LOCAL_TOKENIZER_DIR")
    if not tokenizer_path:
        raise ToolProtocolError("LOCAL_TOKENIZER_DIR is required to verify rendered tools")
    with _TOKENIZER_LOCK:
        cached = _TOKENIZERS.get(tokenizer_path)
        if cached is None:
            root = Path(tokenizer_path)
            if (root / "tokenizer.json").is_file():
                from tokenizers import Tokenizer
                cached = ("huggingface", Tokenizer.from_file(str(root / "tokenizer.json")))
            elif (root / "tekken.json").is_file():
                from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
                native = MistralTokenizer.from_file(str(root / "tekken.json"))
                cached = ("mistral", native.instruct_tokenizer.tokenizer)
            else:
                raise ToolProtocolError(f"No supported tokenizer files under {root}")
            _TOKENIZERS[tokenizer_path] = cached
    backend, tokenizer = cached
    if backend == "mistral":
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        return tokenizer.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
    return tokenizer.decode(ids, skip_special_tokens=False)


def _capture_response(response, stage, tool):
    body = response.model_dump(mode="json")
    if not response.choices:
        return {"stage": stage, "raw_response": body, "error": "No response choices"}
    choice = response.choices[0]
    prompt = _decode_tokens(getattr(response, "prompt_token_ids", None))
    generated = _decode_tokens(getattr(choice, "token_ids", None))
    name = tool["function"]["name"]
    description = tool["function"]["description"].split(".")[0]
    visible = bool(prompt and name in prompt and description in prompt)
    compact_prompt = re.sub(r"(?:<IMG_CONTEXT>){4,}", "[image tokens omitted]", prompt or "")
    return {
        "stage": stage,
        "finish_reason": choice.finish_reason,
        "tool_definition_visible": visible,
        "rendered_prompt": compact_prompt,
        "generated_text": generated,
        "raw_response": body,
    }


def run_inference(item, client=None, model="Qwen35_27B", system_prompt=None,
                  temperature=0.0, stream=False, use_tools=False, max_iter=1,
                  use_oracle=False, image_first=False, max_tokens=None):
    if not use_tools or max_iter != 1 or stream:
        raise ValueError("This entry requires tools, exactly one tool round, and non-streaming calls")
    if client is None:
        raise ValueError("The original evaluator must supply the model client")
    tools = original._build_tools_for_record(item)
    if len(tools) != 1:
        raise ToolProtocolError("Each task must expose exactly one tool")
    tool = tools[0]
    name = tool["function"]["name"]
    content = original.build_user_prompt(item, use_oracle, image_first=image_first)
    initial_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    kwargs = {"temperature": temperature, "presence_penalty": 1.5,
              "extra_body": {"return_token_ids": True}}
    if max_tokens is not None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        kwargs["max_tokens"] = max_tokens
    audit_root = Path(os.environ["TOOL_AUDIT_DIR"])
    audit_path = audit_root / item["task"] / f'{item["question_id"]}.json'
    audit = {"question_id": item["question_id"], "model": model,
             "protocol_version": PROTOCOL_VERSION, "responses": []}
    usage = {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def request_checked(stage_name, messages, choice, validate):
        # Retry only the failed API stage. Never execute the data tool twice.
        for attempt in range(1, 3):
            record = {"stage": stage_name, "attempt": attempt}
            audit["responses"].append(record)
            try:
                response = client.chat.completions.create(
                    model=model, messages=messages, tools=tools,
                    tool_choice=choice, parallel_tool_calls=False, **kwargs)
                record["raw_response"] = response.model_dump(mode="json")
                _write_json(audit_path, audit)
                record.update(_capture_response(response, stage_name, tool))
                if response.usage:
                    for key in usage:
                        usage[key] += getattr(response.usage, key, 0) or 0
                if not record.get("tool_definition_visible"):
                    raise ToolProtocolError("The rendered model prompt is missing its tool definition")
                value = validate(response)
                record["status"] = "ok"
                _write_json(audit_path, audit)
                return response, value
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                audit["status"] = "error"
                _write_json(audit_path, audit)
                if attempt == 2:
                    raise ToolProtocolError(f'{item["question_id"]}: {exc}; audit: {audit_path}') from exc

    def validate_tool(response):
        calls = response.choices[0].message.tool_calls or []
        if len(calls) != 1 or calls[0].function.name != name:
            raise ToolProtocolError("The API did not return exactly the task's one tool call")
        try:
            arguments = json.loads(calls[0].function.arguments)
        except (ValueError, TypeError) as exc:
            raise ToolProtocolError("Truncated or invalid tool argument JSON") from exc
        if not isinstance(arguments, dict):
            raise ToolProtocolError("Tool arguments must be a JSON object")
        return arguments

    response, arguments = request_checked(
        "tool", initial_messages,
        {"type": "function", "function": {"name": name}}, validate_tool)
    arguments["question_id"] = item["question_id"]
    function = original._TOOL_FUNCTIONS.get(name)
    if function is None:
        raise ToolProtocolError(f"Unknown tool: {name}")
    try:
        result = function(**arguments)
    except Exception as exc:
        result = {"error": str(exc), "tool": name, "args": arguments}
    tool_log = [{"name": name, "args": arguments, "result": result}]
    audit["executed_tool_calls"] = tool_log
    _write_json(audit_path, audit)
    assistant = response.choices[0].message.model_dump(exclude_none=True)
    messages = initial_messages + [assistant, {
        "role": "tool", "tool_call_id": response.choices[0].message.tool_calls[0].id,
        "content": json.dumps(result, ensure_ascii=False),
    }, {"role": "user", "content": original._FINAL_ANSWER_AFTER_TOOLS_PROMPT}]

    def validate_final(response):
        raw = response.choices[0].message.content or ""
        if not raw.strip():
            raise ToolProtocolError("Final answer is empty")
        if response.choices[0].message.tool_calls:
            raise ToolProtocolError("Final-answer request unexpectedly returned a tool call")
        return raw

    final, raw = request_checked("final", messages, "none", validate_final)
    audit["status"] = "ok"
    _write_json(audit_path, audit)
    return {"question_id": item["question_id"], "task": item["task"],
            "gt": item.get("gt"), "raw": raw, "tool_calls": tool_log,
            "usage": usage, "responses": audit["responses"],
            "inference_status": "ok", "protocol_version": PROTOCOL_VERSION}


def save_result(result, score, output_dir):
    if result.get("inference_status") != "ok" or not result.get("raw", "").strip():
        raise ToolProtocolError("Refusing to save an empty response as a completed prediction")
    if len(result.get("tool_calls") or []) != 1:
        raise ToolProtocolError("Refusing to save a prediction without exactly one executed tool")
    path = Path(output_dir) / result["task"] / f'{result["question_id"]}.json'
    _write_json(path, {**result, "score": score})
    return str(path)
