"""
WildBench Evaluation: Local loading RSThinker（Glm4vForConditionalGeneration），Data from eval_data/VertiCueBench/raw。

System prompt and GeoChat/geochat/conversation.py Medium conv_llava_v1.system Consistency，
If you need to change the instructions, please refer to the document and synchronize it in this script note。

User Message content Order: First text (topics)），Post-image (with utils.build_user_prompt Unanimously.；
RSThinker Official examples RSThinker_infer_chat_stream.py For first text of the diagram, replace here with text after the evaluation）。

Assessment logic versus native_rsthinker.py Same：utils.evaluate_answer（Rule Match + judge - I’m not going to do it.）。

Generate parameters and RSThinker Item RSThinker_infer_dataset.py / RSThinker_infer_chat_stream.py Unanimously.，
temperature Fixed As 0（do_sample=False，with projects temperature>0 The logic of sampling is the same.）。

Example:：
    conda activate rsthinker
    cd WildBench/eval
    python native_rsthinker.py --input eval_data/VertiCueBench/raw --model_path ../RS_model/RSThinker --image_field previews --output eval_results_rsthinker --workers 1 --skip_existing
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import threading
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoProcessor, Glm4vForConditionalGeneration

from utils import (
    _eval_repo_root,
    evaluate_answer,
    get_jsonl_paths,
    load_qa_with_images,
    save_result,
)

# ──────────────────────────────────────────────
# System prompt：and GeoChat/geochat/conversation.py → conv_llava_v1.system Alignment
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

# Multiline sharing same GPU Time-sequence reasoning
_infer_lock = threading.Lock()


def default_model_path() -> str:
    return os.path.join(_eval_repo_root(), "RS_model", "RSThinker")


def build_rsthinker_user_content(
    item: Dict[str, Any], use_oracle: bool = False
) -> List[Dict[str, Any]]:
    """
    Construct RSThinker processor Required user content List: First text，After image(s)。
    Image Order with item['image_paths'] and the entry order (in line with load_qa_with_images / multi_image Agreement）。
    """
    user_text = item.get("question", "") or ""
    if use_oracle:
        user_text = user_text + "\n" + (item.get("oracle") or "")
    content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
    paths_or_dict = item.get("image_paths") or {}
    if isinstance(paths_or_dict, dict):
        for _, abs_p in paths_or_dict.items():
            if abs_p:
                content.append({"type": "image", "url": str(abs_p)})
    elif isinstance(paths_or_dict, list):
        for p in paths_or_dict:
            if p:
                content.append({"type": "image", "url": str(p)})
    return content


def load_qa(
    qa_path: str,
    image_field: str = "previews",
    num_samples: Optional[int] = None,
    num_samples_per_task: Optional[int] = None,
    read_bytes: bool = True,
) -> List[Dict[str, Any]]:
    jsonl_paths = get_jsonl_paths(qa_path)
    results: List[Dict[str, Any]] = []
    for jsonl_path in jsonl_paths:
        packed = load_qa_with_images(
            jsonl_path,
            image_field,
            num_samples=num_samples,
            num_samples_per_task=num_samples_per_task,
            read_bytes=read_bytes,
        )
        print(f"Loaded {len(packed['items'])} samples from {jsonl_path}")
        results.extend(packed["items"])
    return results


def run_rsthinker_inference(
    item: Dict[str, Any],
    processor: Any,
    model: Any,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_new_tokens: int = 1024, # 8192 → 1024
    temperature: float = 0.0,
    repetition_penalty: float = 1.1,
    top_p: float = 0.00001,
    top_k: int = 1,
    use_infer_lock: bool = True,
    use_oracle: bool = False,
) -> Dict[str, Any]:
    """
    Local reasoning for single-line samples. Returns value field with utils.run_inference Compatibility, easy to reuse save_result。
    """
    user_content = build_rsthinker_user_content(item, use_oracle=use_oracle)
    # system ♪ Must be with user Same multi-model.「Widgets」lists;in pure str，processor It’s going to be character-elemented.，
    # And then do the character. part["type"]，Trigger TypeError: string indices must be integers。
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]

    def _forward() -> str:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        model.eval()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                do_sample=temperature > 0,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature if temperature > 0 else None,
            )
        in_len = inputs["input_ids"].shape[1]
        raw = processor.decode(output[0][in_len:-1], skip_special_tokens=False)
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
    parser = argparse.ArgumentParser(description="WildBench：RSThinker Local reasoning + Rules/judge Evaluation")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="RSThinker Weight Directory (default)：<WildBench>/RS_model/RSThinker）",
    )
    parser.add_argument(
        "--model_label",
        type=str,
        default="RSThinker",
        help="Output subdirectorate name (default) RSThinker）",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="o3-mini",
        help="judge Model name used in the drive（OpenAI Compatibility API）",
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
        help="images Keys：previews / rgb / chm；or multi_image（rgb+chm）",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Maximum load of total bar (small sample debug commonly used, e.g. 2）",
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
        default="eval_results_rsthinker",
        help="Roots of Results",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel threads; local card reasoning suggests keeping 1（>1 ♪ Still taken by chain GPU，Only for interface harmonization）",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skipped results json Samples of the",
    )
    parser.add_argument(
        "--use_oracle",
        action="store_true",
        help="Will oracle_prompt - I’ll take it. question（and RemoteReasoner It’s... oracle Logically speaking.）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="model device_map（default cuda:0，Consistent with project script）",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=8192,
        help="and RSThinker_infer_* Medium max_tokens Default Unanimous",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.1,
        help="Same as project source",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.00001,
        help="Same as project source",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=1,
        help="Same as project source",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="default 0（Greed decoding.）；Consistency with evaluation requirements",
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

    # Only needed image_paths，Do not need to read images into memory (with OpenAI base64 Process evaluate.py Different）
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

    print("Loading processor & model …")
    processor = AutoProcessor.from_pretrained(mp, use_fast=True)
    model = Glm4vForConditionalGeneration.from_pretrained(
        mp,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
    )

    use_lock = args.workers > 1

    def _process_item(item: Dict[str, Any]) -> Dict[str, Any]:
        try:
            result = run_rsthinker_inference(
                item,
                processor,
                model,
                system_prompt=SYSTEM_PROMPT,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                repetition_penalty=args.repetition_penalty,
                top_p=args.top_p,
                top_k=args.top_k,
                use_infer_lock=use_lock,
                use_oracle=args.use_oracle,
            )
            score = evaluate_answer(
                item,
                result["raw"],
                judge_client,
                args.judge_model,
            )
            save_result(result, score, output_dir)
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


