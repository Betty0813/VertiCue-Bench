"""Evaluate RemoteReasoner through its native local interface."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import os
import sys
import threading
from typing import Any, Dict, List, Optional


if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


_EVAL_UTILS_PATH = os.path.join(os.path.dirname(__file__), "utils.py")
_EVAL_UTILS_SPEC = importlib.util.spec_from_file_location("wildbench_eval_utils", _EVAL_UTILS_PATH)
if _EVAL_UTILS_SPEC is None or _EVAL_UTILS_SPEC.loader is None:
    raise ImportError(f"Cannot load eval utils: {_EVAL_UTILS_PATH}")
_EVAL_UTILS = importlib.util.module_from_spec(_EVAL_UTILS_SPEC)
_EVAL_UTILS_SPEC.loader.exec_module(_EVAL_UTILS)

_eval_repo_root = _EVAL_UTILS._eval_repo_root
evaluate_answer = _EVAL_UTILS.evaluate_answer
get_jsonl_paths = _EVAL_UTILS.get_jsonl_paths
load_qa_with_images = _EVAL_UTILS.load_qa_with_images
save_result = _EVAL_UTILS.save_result


def _remote_reasoner_repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "RemoteReasoner"))


_RR_ROOT = _remote_reasoner_repo_root()
if _RR_ROOT not in sys.path:
    sys.path.insert(0, _RR_ROOT)


SYSTEM_PROMPT = """You are an expert in the field of remote sensing.

Please output your answer inside <answer> and </answer> tags. For example: 
<answer>
The final answer. For multiple-choice questions, output only the final option identifier (e.g., A/B/C/D); for true/false questions, output only “T” or “F”; for ranking questions, output only the final ranking and separate items with commas (e.g., A,B,C,D).
</answer>
"""

try:
    import openai

    judge_client = openai.OpenAI(
        api_key=os.environ.get("AIHUBMIX_API_KEY", "YOUR_API_KEY"),
        base_url=os.environ.get("AIHUBMIX_BASE_URL", "https://your-api-endpoint.example/v1"),
    )
except ImportError:
    judge_client = None

_infer_lock = threading.Lock()


def default_model_path() -> str:
    return os.path.join(
        _eval_repo_root(),
        "RS_model",
        "RemoteReasoner",
        "checkpoints",
        "RemoteReasoner-7B-merged-bf16",
    )


def build_remotereasoner_user_content_oracle(
    item: Dict[str, Any],
    *,
    use_oracle: bool = False,
    image_first: bool = False,
) -> List[Dict[str, Any]]:
    """Format the question, image and supplied measurements for RemoteReasoner."""
    q = item.get("question") or ""
    if use_oracle:
        q = q + "\n" + (item.get("oracle") or "")
    text_block = {"type": "text", "text": q}
    image_blocks: List[Dict[str, Any]] = []
    paths_or_dict = item.get("image_paths") or {}
    if isinstance(paths_or_dict, dict):
        for _, abs_p in paths_or_dict.items():
            if abs_p:
                image_blocks.append({"type": "image", "image": str(abs_p)})
    elif isinstance(paths_or_dict, list):
        for p in paths_or_dict:
            if p:
                image_blocks.append({"type": "image", "image": str(p)})
    if image_first:
        return image_blocks + [text_block]
    return [text_block] + image_blocks


def load_qa(
    qa_path: str,
    image_field: str = "previews",
    num_samples: Optional[int] = None,
    num_samples_per_task: Optional[int] = None,
    read_bytes: bool = True,
) -> List[Dict[str, Any]]:
    jsonl_paths = get_jsonl_paths(qa_path)
    results: List[Dict[str, Any]] = []
    source_image_field = "multi_image" if image_field == "rgb_only" else image_field
    for jsonl_path in jsonl_paths:
        packed = load_qa_with_images(
            jsonl_path,
            source_image_field,
            num_samples=num_samples,
            num_samples_per_task=num_samples_per_task,
            read_bytes=read_bytes,
        )
        items = packed["items"]
        if image_field == "rgb_only":
            filtered_items: List[Dict[str, Any]] = []
            for item in items:
                path_map = item.get("image_paths") or {}
                rgb_path = path_map.get("rgb") if isinstance(path_map, dict) else None
                if not rgb_path:
                    continue
                item["image_paths"] = {"rgb": rgb_path}
                filtered_items.append(item)
            items = filtered_items
        print(f"Loaded {len(items)} samples from {jsonl_path}")
        results.extend(items)
    return results


def init_remotereasoner_engine(
    model_path: str,
    device: int = 0,
    *,
    max_pixels: Optional[int] = None,
):
    """Initialize the local RemoteReasoner checkpoint."""
    from swift.llm import BaseArguments, PtEngine, safe_snapshot_download

    resolved = safe_snapshot_download(model_path)
    args_info = BaseArguments.from_pretrained(resolved)
    args_info.device_map = device

    if max_pixels is not None and max_pixels > 0:
        args_info.max_pixels = max_pixels
    model, processor = args_info.get_model_processor()
    template = args_info.get_template(processor)
    engine = PtEngine.from_model_template(model, template)
    return engine


def run_remotereasoner_inference(
    item: Dict[str, Any],
    engine: Any,
    request_config: Any,
    *,
    use_infer_lock: bool = True,
    use_oracle: bool = False,
    image_first: bool = False,
) -> Dict[str, Any]:
    """Generate an answer using the native RemoteReasoner interface."""
    user_content = build_remotereasoner_user_content_oracle(
        item, use_oracle=use_oracle, image_first=image_first
    )
    infer_req = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }

    def _forward() -> str:
        resp_list = engine.infer([infer_req], request_config)
        resp = resp_list[0]
        if not resp.choices:
            return ""
        msg = resp.choices[0].message
        raw = getattr(msg, "content", "") or ""
        if not isinstance(raw, str):
            raw = str(raw)
        return raw

    if use_infer_lock:
        with _infer_lock:
            raw = _forward()
    else:
        raw = _forward()

    return {
        "question_id": item.get("question_id"),
        "task": item.get("task"),
        "gt": item.get("gt"),
        "raw": raw,
        "usage": None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Local checkpoint directory.",
    )
    parser.add_argument(
        "--model_label",
        type=str,
        default="",
        help="Model identifier used in result paths.",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="o3-mini",
        help="Model used for optional online judging.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="eval_data/VertiCueBench/raw",
        help="Directory containing task QA files.",
    )
    parser.add_argument(
        "--image_field",
        type=str,
        default="previews",
        help="Image representation to read from each record.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Limit the total number of questions.",
    )
    parser.add_argument(
        "--num_samples_per_task",
        type=int,
        default=None,
        help="Limit the number of questions per task.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_results_remotereasoner",
        help="Output path.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip previously saved predictions.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=1,
        help="Device for local inference.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=128,
        help="Maximum number of generated tokens.",
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=518400,
        help=(
            "Image pixel budget."
        ),
    )
    parser.add_argument(
        "--cuda_empty_cache_each",
        action="store_true",
        help="Release cached CUDA allocations after each example.",
    )
    parser.add_argument(
        "--use_oracle",
        action="store_true",
        help="Include the supplied Oracle evidence.",
    )
    parser.add_argument(
        "--image_first",
        action="store_true",
        help="Place the image before the question.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    qa_path = args.input
    if not os.path.isabs(qa_path):
        qa_path = os.path.join(os.path.dirname(__file__), qa_path)

    mp = args.model_path or default_model_path()
    if not os.path.isdir(mp):
        raise FileNotFoundError(f"model_path Directory does not exist or is not: {mp}")

    QA = load_qa(
        qa_path,
        image_field=args.image_field,
        num_samples=args.num_samples,
        num_samples_per_task=args.num_samples_per_task,
        read_bytes=False,
    )

    output_dir = os.path.join(args.output, args.model_label)

    if args.skip_existing:
        def _result_exists(item: Dict[str, Any]) -> bool:
            qid = str(item.get("question_id") or "unknown")
            task = str(item.get("task") or "unknown")
            return os.path.exists(os.path.join(output_dir, task, f"{qid}.json"))

        before = len(QA)
        QA = [item for item in QA if not _result_exists(item)]
        print(f"skip_existing: Skip {before - len(QA)} The article has been concluded, the rest {len(QA)} Article")

    total = len(QA)
    print(f"Evaluating {total} samples with {args.workers} workers using {mp}")

    from swift.llm import RequestConfig

    request_config = RequestConfig(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    max_pixels = None if args.max_pixels <= 0 else args.max_pixels
    print(
        f"Loading RemoteReasoner LLM (PtEngine) … max_pixels={max_pixels or 'unlimited'} "
        f"(set --max_pixels 0 for no resize)"
    )
    engine = init_remotereasoner_engine(mp, device=args.device, max_pixels=max_pixels)

    use_lock = args.workers > 1

    def _process_item(item: Dict[str, Any]) -> Dict[str, Any]:
        try:
            result = run_remotereasoner_inference(
                item,
                engine,
                request_config,
                use_infer_lock=use_lock,
                use_oracle=args.use_oracle,
                image_first=args.image_first,
            )
            score = evaluate_answer(
                item,
                result["raw"],
                judge_client,
                args.judge_model,
            )
            save_result(result, score, output_dir)
            if args.cuda_empty_cache_each:
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            return {
                "question_id": item.get("question_id"),
                "success": True,
                "correct": score.get("correct"),
                "method": score.get("method"),
            }
        except Exception as exc:
            return {
                "question_id": item.get("question_id"),
                "success": False,
                "error": str(exc),
            }

    done = 0
    correct = 0
    failed = 0
    lock = threading.Lock()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_process_item, item): item for item in QA}
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            with lock:
                done += 1
                if res["success"]:
                    if res.get("correct"):
                        correct += 1
                else:
                    failed += 1
                    print(f"[FAIL] {res['question_id']}: {res.get('error')}")
                if done % 10 == 0 or done == total:
                    denom = done - failed
                    acc = correct / denom if denom > 0 else 0.0
                    print(
                        f"[{done}/{total}] correct={correct} failed={failed} acc={acc:.3f}"
                    )

    denom = total - failed
    if denom > 0:
        print(f"\n completed: total={total} correct={correct} failed={failed} acc={correct / denom:.3f}")
    else:
        print(f"\n completed: total={total} failed={failed}")
