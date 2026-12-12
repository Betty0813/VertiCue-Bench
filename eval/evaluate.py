"""Evaluate a VertiCue-Bench QA directory with one configurable entry point.

Local OpenAI-compatible model: use --backend local and set LOCAL_BASE_URL.
Hosted API model: use --backend api and set EVAL_API_KEY and EVAL_BASE_URL.
Use --mode tool for one task-specific CHM query, or --mode oracle with Oracle QA.
For native RemoteReasoner or RSThinker, select --backend and set --model-path.
Use --dry-run to check inputs without loading a model or contacting an API.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from openai import OpenAI
import utils as protocol
from prompts import RAW_PROMPT, TOOL_PROMPT

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_URL = "https://your-api-endpoint.example/v1"
evaluate_answer = protocol.evaluate_answer

# Switch to a local model with --backend local --model SERVED_NAME.
# Add --mode tool for Tool-once, or --mode oracle with Oracle QA.


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="eval/eval_data/VertiCueBench/raw", type=Path)
    parser.add_argument("--output", default=ROOT / "outputs/evaluation", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--backend", choices=("local", "api", "remotereasoner", "rsthinker"), default="local")
    parser.add_argument("--model-path", type=Path, help="Native checkpoint or local tokenizer directory")
    parser.add_argument("--transport", choices=("chat", "responses"), default="chat")
    parser.add_argument("--mode", choices=("raw", "tool", "oracle", "rgb-only"), default="raw")
    parser.add_argument("--use_tools", action="store_true", help="Alias for --mode tool")
    parser.add_argument("--use_oracle", action="store_true", help="Alias for --mode oracle")
    parser.add_argument("--prompt", choices=("default", "generic_cot", "hc_cot"), default="default")
    parser.add_argument("--native-thinking", "--native_thinking", action="store_true")
    parser.add_argument("--tool-adapter", choices=("auto", "standard", "gemini", "internvl", "large"), default="auto")
    parser.add_argument("--gt-index", type=Path, help="Override the default main benchmark Tool registry")
    parser.add_argument("--image-field", "--image_field", default="previews")
    parser.add_argument("--image-first", "--image_first", action="store_true")
    parser.add_argument("--num-samples", "--num_samples", type=int)
    parser.add_argument("--num-samples-per-task", "--num_samples_per_task", type=int)
    parser.add_argument("--max-tokens", "--max_tokens", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    parser.add_argument("--judge-model", "--judge_model", default="o3-mini")
    parser.add_argument("--skip-existing", "--skip_existing", action="store_true")
    parser.add_argument("--no-chm-unique-tif-fallback", "--no_chm_unique_tif_fallback", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.use_tools and args.use_oracle:
        parser.error("Choose either Tool or Oracle.")
    if args.use_tools:
        args.mode = "tool"
    if args.use_oracle:
        args.mode = "oracle"
    if args.mode == "rgb-only":
        args.image_field = "rgb_only"
    if args.mode == "tool" and (args.transport != "chat" or args.backend in {"remotereasoner", "rsthinker"}):
        parser.error("Tool-once uses the Chat interface with a local or API model.")
    if args.prompt != "default" and (args.mode not in {"raw", "rgb-only"} or args.backend in {"remotereasoner", "rsthinker"}):
        parser.error("The CoT prompts use the local or API visual pipeline.")
    if args.workers < 1 or any(v is not None and v < 1 for v in (args.max_tokens, args.num_samples, args.num_samples_per_task)):
        parser.error("Worker, sample and token limits must be positive.")
    return args


def resolve_input(path):
    for candidate in (path, ROOT / path, ROOT / "eval" / path):
        if candidate.exists():
            return candidate.resolve()
    raise ValueError(f"QA input does not exist: {path}")


def source_files(path):
    path = resolve_input(path)
    files = sorted(path.glob("QA_*.jsonl")) if path.is_dir() else [path]
    if not files or any(not f.is_file() for f in files):
        raise ValueError(f"No QA files found under {path}")
    return files


def prepare_inputs(args):
    items = []
    for path in source_files(args.input):
        packed = protocol.load_qa_with_images(
            str(path), args.image_field, num_samples_per_task=args.num_samples_per_task,
            skip_missing=False, read_bytes=False)
        items.extend(packed["items"])
        if args.num_samples is not None and len(items) >= args.num_samples:
            items = items[:args.num_samples]
            break
    if args.image_field == "rgb_only":
        items = [item for item in items if not item["task"].startswith("L4-")]
    ids = set()
    for item in items:
        qid = item["question_id"]
        if item.get("load_errors"):
            raise ValueError(f"{qid}: {item['load_errors']}")
        if qid in ids or Path(qid).name != qid:
            raise ValueError(f"Duplicate or invalid question ID: {qid}")
        if args.mode == "oracle" and not item.get("oracle"):
            raise ValueError(f"Missing oracle_prompt: {qid}")
        ids.add(qid)
    if not items:
        raise ValueError("No usable QA records for the selected input and mode.")
    return items


def native_run(args):
    if args.model_path is None:
        raise ValueError("Provide --model-path for a native backend.")
    if args.backend == "remotereasoner":
        import native_remotereasoner as backend
    else:
        import native_rsthinker as backend
    request = [
        "evaluate.py", "--input", str(resolve_input(args.input)), "--output", str(args.output.resolve()),
        "--model_path", str(args.model_path), "--model_label", args.model, "--workers", str(args.workers),
        "--image_field", args.image_field, "--judge_model", args.judge_model, "--temperature", str(args.temperature),
    ]
    for label, value in (("--num_samples", args.num_samples), ("--num_samples_per_task", args.num_samples_per_task)):
        if value is not None:
            request.extend([label, str(value)])
    if args.max_tokens is not None:
        label = "--max_tokens" if args.backend == "remotereasoner" else "--max_new_tokens"
        request.extend([label, str(args.max_tokens)])
    if args.image_first and args.backend == "remotereasoner":
        request.append("--image_first")
    if args.mode == "oracle":
        request.append("--use_oracle")
    if args.skip_existing:
        request.append("--skip_existing")
    with patch.object(sys, "argv", request):
        return backend.main()


def clients(args):
    api_key = os.getenv("EVAL_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("AIHUBMIX_API_KEY") or "YOUR_API_KEY"
    api_url = os.getenv("EVAL_BASE_URL") or os.getenv("OPENAI_BASE_URL") or os.getenv("AIHUBMIX_BASE_URL") or PLACEHOLDER_URL
    if args.backend == "local":
        key = os.getenv("LOCAL_API_KEY", "YOUR_LOCAL_API_KEY")
        base = os.getenv("LOCAL_BASE_URL", "https://your-model-endpoint.example/v1")
    else:
        key, base = api_key, api_url
    model = OpenAI(api_key=key, base_url=base)
    judge = OpenAI(
        api_key=os.getenv("JUDGE_API_KEY") or os.getenv("AIHUBMIX_API_KEY") or api_key,
        base_url=os.getenv("JUDGE_BASE_URL") or os.getenv("AIHUBMIX_BASE_URL") or api_url,
    )
    if args.backend == "api" and args.model.lower().startswith("gpt-5"):
        effort = args.reasoning_effort or ("high" if "mini" in args.model.lower() else "low")
        if args.transport == "responses":
            create = model.responses.create
            def response_request(**kw):
                kw["reasoning"] = {"effort": effort}
                if args.max_tokens is not None:
                    kw["max_output_tokens"] = args.max_tokens
                return create(**kw)
            model.responses.create = response_request
        else:
            create = model.chat.completions.create
            def chat_request(**kw):
                kw.pop("temperature", None)
                kw.pop("presence_penalty", None)
                if "max_tokens" in kw:
                    kw["max_completion_tokens"] = kw.pop("max_tokens")
                kw["reasoning_effort"] = effort
                return create(**kw)
            model.chat.completions.create = chat_request
    return model, judge


def tool_backend(args):
    adapter = args.tool_adapter
    model = args.model.lower()
    if adapter == "auto":
        if model == "gemini-3-flash-preview":
            adapter = "gemini"
        elif "internvl" in model:
            adapter = "internvl"
        elif "27b" in model or "mistral" in model:
            adapter = "large"
        else:
            adapter = "standard"
    if args.model_path:
        os.environ["LOCAL_TOKENIZER_DIR"] = str(args.model_path)
    if adapter == "large":
        from large_tool_adapter import run_inference
        return run_inference
    if adapter == "internvl":
        from internvl_tool_adapter import run_inference
        return run_inference
    if adapter == "gemini":
        import gemini_tool_backend

        if args.model != "gemini-3-flash-preview":
            raise ValueError("The Gemini Tool adapter expects gemini-3-flash-preview.")
        audit_root = args.output.resolve() / args.model / "tool_audit" / "response_audit"

        def run_gemini(item, client, model, system_prompt, **kwargs):
            return gemini_tool_backend.run_item(
                item, protocol, client.with_options(max_retries=0),
                model=model, system_prompt=system_prompt,
                audit_path=audit_root / item["task"] / (item["question_id"] + ".json"),
                temperature=kwargs["temperature"], image_first=kwargs["image_first"],
                max_tokens=kwargs.get("max_tokens"),
                native_base_url=os.getenv("GEMINI_NATIVE_BASE_URL"),
                native_api_key=os.getenv("GEMINI_NATIVE_API_KEY"),
            )
        return run_gemini
    return protocol.run_inference


def run_model(args, items, model, judge):
    model_output = args.output.resolve() / args.model
    if args.gt_index:
        os.environ["VERTICUE_GT_INDEX"] = str(args.gt_index.resolve())
        os.environ["WILDBENCH_CHM_NO_UNIQUE_TIF_FALLBACK"] = "1"
    elif args.no_chm_unique_tif_fallback:
        os.environ["WILDBENCH_CHM_NO_UNIQUE_TIF_FALLBACK"] = "1"
    use_tools = args.mode == "tool"
    use_oracle = args.mode == "oracle"
    if use_tools:
        inference, prompt = tool_backend(args), TOOL_PROMPT
    else:
        inference = protocol.run_inference_close if args.transport == "responses" else protocol.run_inference
        prompt = RAW_PROMPT

    def one(item):
        target = model_output / item["task"] / (item["question_id"] + ".json")
        if args.skip_existing and target.is_file():
            return "skipped"
        if args.prompt != "default":
            from cot_protocol import PROMPTS, run_chat, run_responses
            cot_prompt = PROMPTS[args.prompt]
            if args.transport == "responses":
                result = run_responses(item, model, args.model, cot_prompt, args.native_thinking)
            else:
                result = run_chat(item, model, args.model, cot_prompt, args.native_thinking, args.max_tokens)
            result.update(cot_method=args.prompt, native_thinking=args.native_thinking,
                          system_prompt_sha256=hashlib.sha256(cot_prompt.encode()).hexdigest())
        else:
            controls = dict(temperature=args.temperature, use_tools=use_tools, use_oracle=use_oracle,
                            image_first=args.image_first)
            if args.transport == "chat":
                controls["max_tokens"] = args.max_tokens
            result = inference(item, model, args.model, prompt, **controls)
        result.update(question_id=item["question_id"],task=item["task"],gt=item["gt"])
        score = evaluate_answer(item, result["raw"], judge, args.judge_model)
        protocol.save_result(result, score, str(model_output))
        return "correct" if score.get("correct") else "incorrect"

    with ThreadPoolExecutor(max_workers=min(args.workers, len(items))) as pool:
        counts = {}
        for status in pool.map(one, items):
            counts[status] = counts.get(status, 0) + 1
    print(json.dumps(counts, sort_keys=True))


def main(argv=None):
    args = parse_args(argv)
    items = prepare_inputs(args)
    if args.dry_run:
        print(json.dumps(dict(backend=args.backend,model=args.model,mode=args.mode,items=len(items))))
        return
    if args.backend in {"remotereasoner", "rsthinker"}:
        return native_run(args)
    return run_model(args, items, *clients(args))


if __name__ == "__main__":
    main()
