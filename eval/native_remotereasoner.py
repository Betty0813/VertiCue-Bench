"""
WildBench Evaluation: Local loading RemoteReasoner（ms-swift PtEngine + Qwen2.5-VL），Data from eval_data/VertiCueBench/raw。

System prompt and native_remotereasoner.py Medium system_prompt Fields are identical；messages Yes. system + user（and OpenAI Version evaluate.py Consistency in structure）。
user It’s... content Press RemoteReasoner / swift Multi-modular list construction: first text (topics only)），Post-image (with utils.build_user_prompt Same order.）。

Assessment logic versus native_remotereasoner.py Same：utils.evaluate_answer（Rule Match + judge - I’m not going to do it.）。

Logical alignment RemoteReasoner.RemoteReasoner：BaseArguments.from_pretrained + PtEngine.from_model_template，
RequestConfig and RemoteReasoner.py / infer.py Unanimous, only visible settings temperature=0（Evaluation requirements）。
To speed up the evaluation start, the script is loaded only LLM（Do Not Initialize SAM）。

Example: Small sample validation）：
    conda activate remotereasoner
    cd WildBench/eval
    python native_remotereasoner.py --input eval_data/VertiCueBench/raw --num_samples 2 --workers 1 --output eval_results_remotereasoner

Shortcomings (multigrams) / Priority reduction in high resolution --max_pixels，For example...：
    python native_remotereasoner.py --input ... --max_pixels 262144 --max_tokens 128
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import os
import sys
import threading
from typing import Any, Dict, List, Optional

# Mitigation PyTorch Disk visible (default opened without setting, to avoid a failure of a large continuous storage application）
if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# From eval/utils.py Import, avoid with RemoteReasoner/utils Blank Conflict。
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


# Will RemoteReasoner Add repository root directory path，♪ To import swift（Consistent with project mode of operation）
def _remote_reasoner_repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "RemoteReasoner"))


_RR_ROOT = _remote_reasoner_repo_root()
if _RR_ROOT not in sys.path:
    sys.path.insert(0, _RR_ROOT)

# ──────────────────────────────────────────────
# System prompt：and native_remotereasoner.py Exactly.
# ──────────────────────────────────────────────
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
    """
    and utils.build_user_prompt / evaluate.py Alignment：
    use_oracle=True Time oracle Text Overlayed question After。
    """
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
    """and RemoteReasoner._init_llm Unanimous: Load only PtEngine，Unloaded SAM。"""
    from swift.llm import BaseArguments, PtEngine, safe_snapshot_download

    resolved = safe_snapshot_download(model_path)
    args_info = BaseArguments.from_pretrained(resolved)
    args_info.device_map = device
    # Visual token The memory is mainly from image resolution.；max_tokens It only affects the generation stage, yes. OOM Limited help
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
    """single-line reasoning;returning fields with utils.run_inference Compatibility。"""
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
    parser = argparse.ArgumentParser(description="WildBench：RemoteReasoner Local reasoning + Rules/judge Evaluation")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="RemoteReasoner Merge weight directories (default)：<WildBench>/RS_model/RemoteReasoner/checkpoints/RemoteReasoner-7B-merged-bf16）",
    )
    parser.add_argument(
        "--model_label",
        type=str,
        default="",
        help="Output Subdirectorate Name",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="o3-mini",
        help="judge Model name used in the drive",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="eval_data/VertiCueBench/raw",
        help="QA jsonl or table of contents (relative) eval Directory or Absolute Path）",
    )
    parser.add_argument(
        "--image_field",
        type=str,
        default="previews",
        help="images Keys：previews / rgb / chm；or multi_image（rgb+chm）；or rgb_only（From multi_image Only take rgb）",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Maximum number of total bars loaded (small sample to trial)）",
    )
    parser.add_argument(
        "--num_samples_per_task",
        type=int,
        default=None,
        help="Each task Maximum number of articles retained",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_results_remotereasoner",
        help="Roots of Results",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel threads;singlecards PtEngine Recommendations 1（>1 And still, it’s based on chaining.）",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skipped results json Samples of the",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=1,
        help="GPU Number, with RemoteReasoner(args, device=0) Unanimously.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generate temperature, evaluation fixed as 0",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=128,
        help="Maximum Generation token（default 128；OOM ♪ When the main drops are --max_pixels）",
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=518400,
        help=(
            "Maximum pixels for multi-module template side images (wided)×High），Yes. swift resize To narrow down the map to save the visible.。"
            "default 518400≈720×720；L5-2 Double-charting can be dropped. 262144(512²) or 401408(632²)。"
            "Set 0 Expressed unlimited (easy) OOM）。"
        ),
    )
    parser.add_argument(
        "--cuda_empty_cache_each",
        action="store_true",
        help="After each sample’s reasoning, torch.cuda.empty_cache()，Debris mitigation (slowly)）",
    )
    parser.add_argument(
        "--use_oracle",
        action="store_true",
        help="Will oracle_prompt - I’ll take it. question（and evaluate.py Act in a uniform manner.）",
    )
    parser.add_argument(
        "--image_first",
        action="store_true",
        help="Enter the order of the picture to be in front of the picture, and the text to be later (default text to be in front)）",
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
    print(f"Total {total} Sample，workers={args.workers}，model_path={mp}")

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


