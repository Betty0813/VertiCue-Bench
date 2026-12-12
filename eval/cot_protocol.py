#!/usr/bin/env python3
"""VertiCue-Bench weak-CoT evaluator.

This evaluator is intentionally separate from the established Raw/Tool/Oracle
entry points.  It reuses their data loading, answer judging, and result format,
while changing only the system prompt selected by ``--method``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import threading
from typing import Any, Dict, Optional

import openai

from utils import (
    build_user_prompt,
    build_user_prompt_close,
    evaluate_answer,
    get_jsonl_paths,
    load_qa_with_images,
    save_result,
)


DIRECT_PROMPT = """You are an expert in the field of remote sensing.

Please output your answer inside <answer> and </answer> tags. For example: 
<answer>
The final answer. For multiple-choice questions, output only the final option identifier (e.g., A/B/C/D); for true/false questions, output only “T” or “F”; for ranking questions, output only the final ranking and separate items with commas (e.g., A,B,C,D).
</answer>
"""

GENERIC_COT_PROMPT = """You are an expert in the field of remote sensing.

Before providing the final answer, carefully examine the visual input and reason through the question step by step. Use only the visible evidence available in the input. Do not invent objects, regions, numerical values, or relationships that are not supported by the image or question. Use objective and concise language, and keep the reasoning process within 200 words.

Output the reasoning process inside <reasoning> and </reasoning> tags.

Then, output the final answer inside <answer> and </answer> tags. For multiple-choice questions, output only the final option identifier (e.g., A/B/C/D); for true/false questions, output only “T” or “F”; for ranking questions, output only the final ranking and separate items with commas (e.g., A,B,C,D).

The required output format is:

<reasoning>
The concise step-by-step reasoning process.
</reasoning>

<answer>
The final answer.
</answer>

WARNING: You must output ONLY in the specified format.
"""

HC_COT_PROMPT = """You are an expert in the field of remote sensing.

Before providing the final answer, carefully examine the visual input and perform structured reasoning. Use only the visible evidence available in the input. Do not invent objects, regions, numerical values, or relationships that are not supported by the image or question. Use objective and concise language, and keep the reasoning process within 200 words.

Organize the reasoning into the following sections:

Overview:
Identify the task and the relevant target, reference, candidate region, or spatial relationship.

Key Regions and Height Evidence:
Locate the relevant regions in the RGB image, align them with the corresponding CHM regions, and summarize the necessary height evidence using the visible annotations, spatial patterns, and height scale.

Spatial Reasoning:
Use the semantic and height evidence to derive the answer. Avoid relying solely on object-category stereotypes or assumed real-world heights.

Finally output: 
output the final answer inside <answer> and </answer> tags. For multiple-choice questions, output only the final option identifier (e.g., A/B/C/D); for true/false questions, output only “T” or “F”; for ranking questions, output only the final ranking and separate items with commas (e.g., A,B,C,D).

The required output format is:

<reasoning>
Overview: ...
Key Regions and Height Evidence: ...
Spatial Reasoning: ...
</reasoning>

<answer>
The final answer.
</answer>

WARNING: You must output ONLY in the specified format.
"""

PROMPTS = {
    "direct": DIRECT_PROMPT,
    "generic_cot": GENERIC_COT_PROMPT,
    "hc_cot": HC_COT_PROMPT,
}






def usage_dict(usage: Any) -> Optional[Dict[str, int]]:
    if not usage:
        return None
    values: Dict[str, int] = {}
    for name in ("input_tokens", "output_tokens", "prompt_tokens",
                 "completion_tokens", "total_tokens"):
        value = getattr(usage, name, None)
        if isinstance(value, int):
            values[name] = value
    return values or None


def run_chat(
    item: Dict[str, Any],
    client: Any,
    model: str,
    prompt: str,
    native_thinking: str,
    max_tokens: Optional[int],
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": build_user_prompt(item, False)},
        ],
        "temperature": 0.0,
        "presence_penalty": 1.5,
    }
    if max_tokens is not None:
        if max_tokens <= 0:
            raise ValueError("--max_tokens must be positive")
        kwargs["max_tokens"] = max_tokens
    kwargs["extra_body"] = {
        "chat_template_kwargs": {
            "enable_thinking": native_thinking == "on"
        }
    }

    response = client.chat.completions.create(**kwargs)
    message = response.choices[0].message
    raw = getattr(message, "content", "") or ""
    provider_reasoning = (
        getattr(message, "reasoning", None)
        or getattr(message, "reasoning_content", None)
    )
    return {
        "raw": raw,
        "provider_reasoning": provider_reasoning,
        "usage": usage_dict(getattr(response, "usage", None)),
        "native_thinking_detail": (
            "qwen_enable_thinking_true"
            if native_thinking == "on"
            else "qwen_enable_thinking_false"
        ),
    }


def run_responses(
    item: Dict[str, Any],
    client: Any,
    model: str,
    prompt: str,
    native_thinking: str,
) -> Dict[str, Any]:
    effort = "high" if native_thinking == "on" else "minimal"
    response = client.responses.create(
        model=model,
        instructions=prompt,
        reasoning={"effort": effort},
        text={"verbosity": "medium"},
        input=[{
            "role": "user",
            "content": build_user_prompt_close(item, False),
        }],
    )
    return {
        "raw": getattr(response, "output_text", "") or "",
        "provider_reasoning": None,
        "usage": usage_dict(getattr(response, "usage", None)),
        "native_thinking_detail": f"gpt_reasoning_effort_{effort}",
    }




