'''
and utils_tool_once.py The difference is, this script is increasing.GPT-5 Parameter compatibility of the initial model, not sent temperature and presence_penalty Two parameters to avoid the error of the interface because it does not support the parameters

'''
import argparse
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union
import base64
try:
    from openai import OpenAI
except ImportError:
    raise ImportError("run_inference Yes. openai Coop, please. pip install openai")
from tool_schema import _infer_task_from_qid, _subimage_enum_for_task, _coord_size_for_task

# Import CHM Tool Functions (Multicycles) tool-calling Use）
_CHM_ABS_PATH_PATCHED = False
# GT jsonl Always <repo>/chm/...，Actual data may be <repo>/data/chm/...；Available environment variables or set_chm_path_resolve_options Close。
_CHM_RESOLVE_USE_DATA_PREFIX: bool = os.environ.get(
    "WILDBENCH_CHM_NO_DATA_PREFIX", ""
).strip() not in ("1", "true", "True", "yes")
_CHM_RESOLVE_UNIQUE_TIF_IN_DIR: bool = os.environ.get(
    "WILDBENCH_CHM_NO_UNIQUE_TIF_FALLBACK", ""
).strip() not in ("1", "true", "True", "yes")


def set_chm_path_resolve_options(
    *,
    use_data_chm_prefix: Optional[bool] = None,
    use_unique_tif_in_dir: Optional[bool] = None,
) -> None:
    """
    Configure chm_tool Internal _abs_path parsing policy (in import) chm_tool Later. monkey-patch Entry into force）。

    - use_data_chm_prefix: Try to put the path in when the resolution results do not exist ``/chm/`` For ``/data/chm/``
      （And inside the warehouse. ``data/chm/...`` The layout is identical.）。
    - use_unique_tif_in_dir: If the target file does not exist and only one is under the directory ``.tif``，Use this file
      （Mitigation jsonl The file name in the file is not in line with the disk and is not in line file）。
    """
    global _CHM_RESOLVE_USE_DATA_PREFIX, _CHM_RESOLVE_UNIQUE_TIF_IN_DIR
    if use_data_chm_prefix is not None:
        _CHM_RESOLVE_USE_DATA_PREFIX = use_data_chm_prefix
    if use_unique_tif_in_dir is not None:
        _CHM_RESOLVE_UNIQUE_TIF_IN_DIR = use_unique_tif_in_dir


def _chm_path_with_data_prefix(abs_path: str) -> str:
    """``.../chm/REL`` -> ``.../data/chm/REL``；Contained ``.../data/chm/...`` No change。"""
    sep = os.sep
    if f"{sep}data{sep}chm{sep}" in abs_path:
        return abs_path
    needle = f"{sep}chm{sep}"
    if needle not in abs_path:
        return abs_path
    i = abs_path.find(needle)
    prefix = abs_path[:i]
    suffix = abs_path[i + len(needle) :]
    return prefix + sep + "data" + sep + "chm" + sep + suffix


def _chm_unique_tif_in_directory(dir_path: str) -> Optional[str]:
    if not dir_path or not os.path.isdir(dir_path):
        return None
    try:
        names = [n for n in os.listdir(dir_path) if n.lower().endswith(".tif")]
    except OSError:
        return None
    if len(names) != 1:
        return None
    return os.path.join(dir_path, names[0])


def _install_chm_abs_path_patch(chm_tool_mod: Any) -> None:
    global _CHM_ABS_PATH_PATCHED
    if _CHM_ABS_PATH_PATCHED:
        return
    _orig_abs = chm_tool_mod._abs_path

    def _abs_path_resolved(p: str) -> str:
        base = _orig_abs(p)
        base = os.path.normpath(base)
        if os.path.isfile(base):
            return base
        if not _CHM_RESOLVE_USE_DATA_PREFIX and not _CHM_RESOLVE_UNIQUE_TIF_IN_DIR:
            return base

        candidates: List[str] = []
        if _CHM_RESOLVE_USE_DATA_PREFIX:
            alt = os.path.normpath(_chm_path_with_data_prefix(base))
            if alt != base:
                candidates.append(alt)
        candidates.append(base)

        for c in candidates:
            if os.path.isfile(c):
                return c

        if _CHM_RESOLVE_UNIQUE_TIF_IN_DIR:
            seen_dirs: set[str] = set()
            for c in candidates:
                d = os.path.dirname(c)
                if d in seen_dirs:
                    continue
                seen_dirs.add(d)
                single = _chm_unique_tif_in_directory(d)
                if single and os.path.isfile(single):
                    return single

        return base

    chm_tool_mod._abs_path = _abs_path_resolved
    _CHM_ABS_PATH_PATCHED = True


try:
    import chm_tool as _chm_tool_mod

    get_chm_point_depth = _chm_tool_mod.get_chm_point_depth
    get_chm_box_depth = _chm_tool_mod.get_chm_box_depth
    get_chm_circle_depth = _chm_tool_mod.get_chm_circle_depth
    _TOOL_FUNCTIONS: Dict[str, Any] = {
        "get_chm_point_depth": get_chm_point_depth,
        "get_chm_box_depth": get_chm_box_depth,
        "get_chm_circle_depth": get_chm_circle_depth,
    }
    _install_chm_abs_path_patch(_chm_tool_mod)
except ImportError as e:
    print(f"Warning: chm_tool.py not found. Tool-calling will not execute actual tools. {e}")
    _TOOL_FUNCTIONS = {}

# ──────────────────────────────────────────────
# QA And the picture is loaded (with mcot_eval It’s... image_field / We agreed on the road.）
# ──────────────────────────────────────────────
def _eval_repo_root() -> str:
    """eval/utils_tool_once_unified.py -> wildbench Repository Root Directory。"""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def resolve_eval_path(path: str) -> str:
    """Relative path by warehouse root (with build_wildbench_qa / mcot_eval Unanimously.）。"""
    if not path or not isinstance(path, str):
        return path
    p = path.strip()
    if os.path.isabs(p):
        return p
    return os.path.join(_eval_repo_root(), p)


def _relative_image_paths_for_record(
    record: Dict[str, Any], image_field: str
) -> Optional[List[Tuple[str, str]]]:
    """
    Back [(Logical Keys, jsonl Inner Relative Path), ...]；Returns if missing or invalid field None。
    Logical Key: Single Chart As image_field；multi_image Yes. rgb / chm；
    rgb_only / rgb_only From multi_image Only take rgb（and remotereasoner_eval.load_qa Unanimously.）。
    """
    if image_field == "multi_image":
        mi = record.get("multi_image")
        if not isinstance(mi, dict):
            return None
        rgb_p, chm_p = mi.get("rgb"), mi.get("chm")
        if not rgb_p or not chm_p:
            return None
        return [("rgb", str(rgb_p)), ("chm", str(chm_p))]
    if image_field in ("rgb_only"):
        mi = record.get("multi_image")
        if not isinstance(mi, dict):
            return None
        rgb_p = mi.get("rgb")
        if not rgb_p:
            return None
        return [("rgb", str(rgb_p))]
    images = record.get("images")
    if not isinstance(images, dict):
        return None
    p = images.get(image_field)
    if not p:
        return None
    return [(image_field, str(p))]


def load_qa_with_images(
    qa_jsonl: str,
    image_field: str,
    *,
    num_samples: Optional[int] = None,
    num_samples_per_task: Optional[int] = None,
    skip_missing: bool = True,
    read_bytes: bool = True,
) -> Dict[str, Any]:
    """
    Read QA jsonl，Press image_field Parsing the image path and (optional) reading binary and wrapping it into one dict。

    Parameters:
        qa_jsonl: QA File Path (one per row) JSON，and mcot_eval --input Same）。
        image_field: images , and then click the key (e.g., previews、rgb）；or \"multi_image\" Organisation rgb+chm Two.；
            \"rgb_only\" / \"rgb_only\" From record.multi_image Load Only rgb（No need. chm）。
        num_samples: Before cutting N Article (in) per-task After the current）。
        num_samples_per_task: Each task Maximum number of articles retained。
        skip_missing: Whether to skip the article when missing or the reader fails; False Keep entry and write load_errors。
        read_bytes: False Fill Only image_paths，Do not read files（images Free dict）。

    Back:
        {
            \"qa_path\": str,
            \"image_field\": str,
            \"items\": [
                {
                    \"question_id\", \"task\", \"question\", \"gt\",
                    \"record\": Original Line dict,
                    \"image_paths\": { Logical Keys -> Absolute Path },
                    \"images\": { Logical Keys -> bytes }  # read_bytes time is the content, otherwise {},
                    \"load_errors\": None | { Logical Keys -> Error description },
                },
                ...
            ],
        }
    """
    with open(qa_jsonl, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if num_samples_per_task is not None:
        per_task_count: Dict[str, int] = defaultdict(int)
        filtered: List[Dict[str, Any]] = []
        for rec in records:
            task_name = str(rec.get("task") or "")
            if per_task_count[task_name] >= num_samples_per_task:
                continue
            filtered.append(rec)
            per_task_count[task_name] += 1
        records = filtered

    if num_samples is not None:
        records = records[: num_samples]

    items: List[Dict[str, Any]] = []
    for rec in records:
        pairs = _relative_image_paths_for_record(rec, image_field)
        if pairs is None:
            if skip_missing:
                continue
            pairs = []

        path_map: Dict[str, str] = {}
        blob_map: Dict[str, bytes] = {}
        err_map: Dict[str, str] = {}

        for key, rel in pairs:
            abs_p = resolve_eval_path(rel)
            path_map[key] = abs_p
            if not read_bytes:
                continue
            if not os.path.exists(abs_p):
                err_map[key] = f"missing: {abs_p}"
                continue
            try:
                with open(abs_p, "rb") as bf:
                    blob_map[key] = bf.read()
            except OSError as e:
                err_map[key] = str(e)

        if err_map and skip_missing:
            continue

        load_errors: Optional[Dict[str, str]] = err_map if err_map else None
        image_size = rec.get("image_size", None)
        roi_size = rec.get("roi_size", None)
        item = {
            "question_id": rec.get("question_id"),
            "task": rec.get("task"),
            "question": rec.get("question"),
            "gt": rec.get("gt"),
            "oracle": rec.get("oracle_prompt"),
            "image_size": image_size,
            "roi_size": roi_size,
            "record": rec,
            "image_paths": path_map,
            "images": blob_map if read_bytes else {},
            "load_errors": load_errors,
        }
        items.append(item)

    return {
        "qa_path": os.path.abspath(qa_jsonl),
        "image_field": image_field,
        "items": items,
    }

def get_jsonl_paths(input_path):
    """
    Read all of them if input is a folder jsonl，Address Makes a List；
    If it was one jsonl File path directly exports its list。
    """
    import os

    if os.path.isdir(input_path):
        jsonl_files = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.endswith(".jsonl")
        ]
        jsonl_files.sort()
        return jsonl_files
    elif os.path.isfile(input_path) and input_path.endswith(".jsonl"):
        return [input_path]
    else:
        raise ValueError(f"{input_path} It must be.jsonl File or contains jsonl Directory path for the directory")


def read_and_show_item(
    qa_jsonl_or_item: Union[str, Dict[str, Any]],
    image_field: str = "previews",
    index: int = 0,
    *,
    read_bytes: bool = True,
) -> Dict[str, Any]:
    """
    Show one. packed item。Two uses.：
    1) Pass. (qa_jsonl, image_field, index)：Read the first from the file index Bar and show；
    2) Pass. (item_dict)：Show loaded loads directly item（Like load_qa_with_images Back items[i]）。
    """
    if isinstance(qa_jsonl_or_item, dict):
        item = qa_jsonl_or_item
    else:
        packed = load_qa_with_images(
            qa_jsonl_or_item, image_field, num_samples=index + 1, read_bytes=read_bytes
        )
        items = packed["items"]
        if not items or len(items) <= index:
            print("No valid sample")
            return {}
        item = items[index]
    return _show_item(item)


def _show_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Internal: for loaded item Execute demo logic。"""
    qid = item.get("question_id", "?")
    task = item.get("task", "?")
    question = item.get("question", "")
    gt = item.get("gt", "")
    paths = item.get("image_paths", {})
    imgs = item.get("images", {})
    errs = item.get("load_errors")

    print("─" * 50)
    print(f"question_id: {qid}")
    print(f"task: {task}")
    print(f"question: {question[:80]}{'...' if len(question) > 80 else ''}")
    print(f"gt: {gt}")
    for k, p in paths.items():
        exists = "(Existence)" if os.path.exists(p) else "(missing)"
        print(f"image[{k}]: {p} {exists}")
    for k, blob in imgs.items():
        print(f"  -> {k}: {len(blob)} bytes")
    if errs:
        for k, msg in errs.items():
            print(f"load_error[{k}]: {msg}")
    print("─" * 50)
    return item

def build_user_prompt(
    item: Dict[str, Any],
    use_oracle: bool = False,
    *,
    image_first: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build the user content for LLM input (OpenAI-style content blocks).
    Enter pictures and question，The answer must be out in <answer> </answer> Tabing。
    Compatibility image_paths Format：
      - dict Single Chart：{'previews': path} → 1 One. image_url
      - dict Multifigures：{'rgb': path, 'chm': path} → 2 One. image_url
      - list：[path1, path2, ...] → Multiple image_url
    image_first：True Time and RemoteReasoner Unanimously, first image back; default first text back。
    """
    paths_or_dict = item.get("image_paths") or {}
    if isinstance(paths_or_dict, list):
        image_paths = [str(p) for p in paths_or_dict if p]
    elif isinstance(paths_or_dict, dict):
        image_paths = [str(p) for p in paths_or_dict.values() if p]
    else:
        image_paths = []

    if use_oracle:
        user_text = item.get("question", "") + "\n" + item.get("oracle", "")
    else:
        user_text = item.get("question", "")

    text_block: Dict[str, Any] = {"type": "text", "text": user_text}
    image_blocks: List[Dict[str, Any]] = []
    for p in image_paths:
        data_url = image_to_data_url(p)
        if data_url:
            image_blocks.append({"type": "image_url", "image_url": {"url": data_url}})
    if image_first:
        return image_blocks + [text_block]
    return [text_block] + image_blocks

def _mime_for_image_path(path: str) -> str:
    low = (path or "").lower()
    if low.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if low.endswith(".webp"):
        return "image/webp"
    if low.endswith(".gif"):
        return "image/gif"
    return "image/png"

def image_to_data_url(path: str) -> str:
    path = resolve_eval_path(path)
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    mime = _mime_for_image_path(path)
    return f"data:{mime};base64,{encoded}"

def build_user_prompt_close(
    item: Dict[str, Any],
    use_oracle: bool = False,
    *,
    image_first: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build the user content for LLM input (OpenAI-style content blocks).
    Enter pictures and question，The answer must be out in <answer> </answer> Tabing。
    Compatibility image_paths Format：
      - dict Single Chart：{'previews': path} → 1 One. image_url
      - dict Multifigures：{'rgb': path, 'chm': path} → 2 One. image_url
      - list：[path1, path2, ...] → Multiple image_url
    image_first：True Time and RemoteReasoner Unanimously, first image back; default first text back。
    """
    paths_or_dict = item.get("image_paths") or {}
    if isinstance(paths_or_dict, list):
        image_paths = [str(p) for p in paths_or_dict if p]
    elif isinstance(paths_or_dict, dict):
        image_paths = [str(p) for p in paths_or_dict.values() if p]
    else:
        image_paths = []

    if use_oracle:
        user_text = item.get("question", "") + "\n" + item.get("oracle", "")
    else:
        user_text = item.get("question", "")

    text_block: Dict[str, Any] = {"type": "input_text", "text": user_text}
    image_blocks: List[Dict[str, Any]] = []
    for p in image_paths:
        data_url = image_to_data_url(p)
        if data_url:
            image_blocks.append({"type": "input_image", "image_url": data_url})
    if image_first:
        return image_blocks + [text_block]
    return [text_block] + image_blocks

def _mime_for_image_path(path: str) -> str:
    low = (path or "").lower()
    if low.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if low.endswith(".webp"):
        return "image/webp"
    if low.endswith(".gif"):
        return "image/gif"
    return "image/png"

def image_to_data_url(path: str) -> str:
    path = resolve_eval_path(path)
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    mime = _mime_for_image_path(path)
    return f"data:{mime};base64,{encoded}"
# ──────────────────────────────────────────────
# Answer Match
# ──────────────────────────────────────────────

def _normalize_answer(text: str) -> str:
    """
    Unifiedly normalized answer string: go to space, resize, remove redundant markers。
    Sorting (coma separated) with comma, with only the unicoded items。
    """
    text = text.strip().upper()
    # Remove the tail quote./Period/Interference character with semicolons
    text = text.strip("\"'.,;。，；")
    # Compress internal redundant spaces
    text = re.sub(r"\s+", " ", text)
    return text


def match_answer(gt: str, pred: Optional[str]) -> bool:
    """
    To judge the answer to the forecast. pred Whether or not to the standard answer gt Match。

    Supported captions (auto-identify, without requiring explicit designation)）：
      - Single / Multiple：  gt="A"  or gt="A,B"
      - The question of judgment.：       gt="T" or gt="F"（And compatible. True/False/Yes/No）
      - Sorting Questions：       gt="C,A,D,B"（Order sensitive, comma separated.）

    Matching Policy：
      1. Normalize (despaces, capital, decouples)）
      2. If gt Comma (sort)/Multiple），Compare when breaking down the list; otherwise, you can directly compare the string
      3. Allow pred Include redundant prefixes/Postfix (e.g., "The answer is A"），But only if... gt It’s a single. token When extracting

    Back True / False。
    """
    if pred is None:
        return False

    gt_norm = _normalize_answer(str(gt))
    pred_norm = _normalize_answer(str(pred))

    # ── Comma separable (sort) / Multiple）──
    if "," in gt_norm:
        gt_items = [x.strip() for x in gt_norm.split(",")]
        pred_items = [x.strip() for x in pred_norm.split(",")]
        return gt_items == pred_items

    # ── Single token answer ──
    # Direct equal
    if gt_norm == pred_norm:
        return True

    # Adjudication
    true_aliases = {"T"}
    false_aliases = {"F"}
    if gt_norm in true_aliases and pred_norm in true_aliases:
        return True
    if gt_norm in false_aliases and pred_norm in false_aliases:
        return True

    return False


_JUDGE_SYSTEM = (
    "You are a strict answer evaluator. "
    "Given a question, the ground-truth answer, and a model's raw output, "
    "decide whether the model's answer is correct. "
    "Reply with ONLY 'yes' or 'no', nothing else."
)

_JUDGE_USER_TMPL = """Question: {question}

Ground-truth answer: {gt}

Model's raw output:
{raw}

Is the model's answer correct? Reply 'yes' or 'no' only."""


def judge_answer(
    question: str,
    gt: str,
    raw: str,
    judge_client: Any,
    judge_model: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> bool:
    """
    Use judge_model To judge whether the model’s original output is correct。

    Just... parse_answer_from_output(raw) Yes. None（I can’t parse <answer> Label）
    or match_answer Back False（Called as double insurance when parsing rules failed)。

    Parameters:
        question:     Title Text。
        gt:           Standard answer string。
        raw:          Original complete output of the model。
        judge_client: OpenAI Compatibility client（Like aihubmix / openai）。
        judge_model:  Name of the judge model used。
        temperature:  Sample temperature, default 0.0 To ensure stability.。

    Back:
        True It means the judgment is correct.，False It means you’re wrong.。
        You throw it up when you call the anomaly, and you swallow it.。
    """
    prompt = _JUDGE_USER_TMPL.format(question=question, gt=gt, raw=raw)
    resp = judge_client.chat.completions.create(
        model=judge_model,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_completion_tokens=512,
    )
    answer = ""
    if resp.choices and resp.choices[0].message:
        answer = (getattr(resp.choices[0].message, "content", "") or "").strip().lower()
    return answer.startswith("yes")


def evaluate_answer(
    item: Dict[str, Any],
    raw: str,
    judge_client: Optional[Any] = None,
    judge_model: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    """
    Double insurance assessment: match rules first, use them when failure judge_model - I’m not going to do it.。

    Parameters:
        item:         load_qa_with_images Returned Single item（Ham question / gt）。
        raw:          Model raw output string。
        judge_client: judge It’s for. OpenAI Compatibility client；Yes. None Time Skip judge - I’m not going to do it.。
        judge_model:  judge Model Name。

    Back:
        {
            "correct": bool,          # Is it ultimately correct?
            "method": str,            # "rule" | "judge" | "judge_error" | "no_judge_client" | "wrong"
            "parsed_answer": str|None,# The answer to the rule
        }
        method="judge_error" Organisation judge Call Out Out of the O.R.，correct At this time None。
    """
    gt = str(item.get("gt", ""))
    question = str(item.get("question", ""))

    parsed = parse_answer_from_output(raw)
    rule_match = match_answer(gt, parsed) if parsed is not None else False

    if rule_match:
        return {"correct": True, "method": "rule", "parsed_answer": parsed}

    # Rule matching failed → Try judge - I’m not going to do it.
    if judge_client is None:
        return {"correct": False, "method": "no_judge_client", "parsed_answer": parsed}

    try:
        judge_result = judge_answer(
            question=question,
            gt=gt,
            raw=raw,
            judge_client=judge_client,
            judge_model=judge_model,
        )
    except Exception as e:
        print(f"[evaluate_answer] judge Call Failed: {e}")
        return {"correct": None, "method": "judge_error", "parsed_answer": parsed}

    return {
        "correct": judge_result,
        "method": "judge" if judge_result else "wrong",
        "parsed_answer": parsed,
    }


# ──────────────────────────────────────────────
# Logic
# ──────────────────────────────────────────────

def parse_answer_from_output(text: str) -> Optional[str]:
    """
    Parsing from model output <answer>...</answer> Contents in Tab。
    Compatible labels or spaces in content, such as <answer >、< answer>、Space before and after content, etc.。
    Returns if not found None。
    """
    if not text or not isinstance(text, str):
        return None
    m = re.search(r"<answer\s*>([\s\S]*?)</answer\s*>", text.strip())
    return m.group(1).strip() if m else None


_FINAL_ANSWER_AFTER_TOOLS_PROMPT = (
    "Please provide your final answer now based on the tool results above. "
    "Do not use any tools. Put your answer inside <answer> and </answer> tags."
)


def _first_text_in_user_content_blocks(
    content: List[Dict[str, Any]], types: Tuple[str, ...]
) -> str:
    """For logs: from user content first text block in a block (compatible) image_first The first block is a diagram）。"""
    for b in content:
        if isinstance(b, dict) and b.get("type") in types:
            return str(b.get("text") or "")
    return ""


def run_inference(
    item: Dict[str, Any],
    client: Optional[Any] = None,
    model: str = "Qwen/Qwen3.5-9B",
    system_prompt: Optional[str] = None,
    temperature: float = 0.0,
    stream: bool = False,
    use_tools: bool = False,
    max_iter: int = 1,
    use_oracle: bool = False,
    image_first: bool = False,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    For individual item Conduct VLM Logic, support multi-figure input。

    Parameters:
        item: load_qa_with_images Back items[i]，Required question、image_paths Wait.。
        client: OpenAI Compatible chat client；If None Use default local vLLM。
        model: Model Name。
        system_prompt: System Hints；None Use default when。
        temperature: Sample temperature。
        stream: If True，& Current Print Model stdout。
        image_first: True Hour user Text is first chart (and RemoteReasoner Unanimously.）。
        max_tokens: Maximum output of single model responses token Count；None Indicates that the serviceend default value is used。

    Back:
        {
            "question_id": str,
            "raw": str,           # Model Original Output
            "parsed_answer": str | None,  # From <answer> Parsed answer
            "usage": dict | None,  # tokens Usage
        }
    """

    if client is None:
        client = OpenAI(api_key="YOUR_API_KEY", base_url="https://your-api-endpoint.example/v1")

    _DEFAULT_SYSTEM = (
        "You are a helpful vision-language assistant. "
        "Answer the question based on the given image(s). "
        "Output your final answer inside <answer> and </answer> tags."
    )

    sys_prompt = system_prompt if system_prompt is not None else _DEFAULT_SYSTEM

    content = build_user_prompt(item, use_oracle, image_first=image_first)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]

    if use_tools:
        tools = _build_tools_for_record(item)
    else:
        tools = None
    # print("sys_prompt:", sys_prompt)
    # print("user_text:", _first_text_in_user_content_blocks(content, ("text",)))

    raw = ""
    usage: Optional[Dict[str, Any]] = None
    tool_calls_log: List[Dict[str, Any]] = []
    total_tokens = 0
    completion_kwargs: Dict[str, Any] = {}
    if not str(model).lower().startswith("gpt-5"):
        completion_kwargs = {
            "temperature": temperature,
            "presence_penalty": 1.5,
        }
    if max_tokens is not None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        completion_kwargs["max_tokens"] = max_tokens

    forced_question_id = item.get("question_id")

    if use_tools:
        # If the loop is「None tool_calls」Advance break，then tools_finished_early=True；Or we’ll have to exhaust it for the wheel.。
        tools_finished_early = False
        for _ in range(1):
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="required",
                parallel_tool_calls=False,
                **completion_kwargs,
            )

            if hasattr(resp, "usage") and resp.usage:
                total_tokens += getattr(resp.usage, "total_tokens", 0) or 0

            assistant_message = resp.choices[0].message
            if getattr(assistant_message, "tool_calls", None):
                assistant_message.tool_calls = assistant_message.tool_calls[:1]
            messages.append(assistant_message)

            if not getattr(assistant_message, "tool_calls", None):
                raw = getattr(assistant_message, "content", "") or ""
                tools_finished_early = True
                break

            for tool_call in assistant_message.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments or "{}")

                if forced_question_id and func_name in {
                    "get_chm_point_depth",
                    "get_chm_box_depth",
                    "get_chm_circle_depth",
                }:
                    func_args["question_id"] = forced_question_id

                func = _TOOL_FUNCTIONS.get(func_name) if func_name == tools[0]["function"]["name"] else None
                try:
                    if not func:
                        result = {"error": "Tool not found", "tool": func_name}
                    else:
                        result = func(**func_args)
                except Exception as e:
                    result = {"error": str(e), "tool": func_name, "args": func_args}

                tool_calls_log.append({"name": func_name, "args": func_args, "result": result})
                messages.append(
                    {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)}
                )

        if not tools_finished_early:
            # After the tool rotation is exhausted, the disabled tool requests a final summary once more, avoiding returning empty assistant/tool_call。
            messages.append({"role": "user", "content": _FINAL_ANSWER_AFTER_TOOLS_PROMPT})
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                **completion_kwargs,
            )
            if hasattr(resp, "usage") and resp.usage:
                total_tokens += getattr(resp.usage, "total_tokens", 0) or 0

            if resp.choices and resp.choices[0].message:
                raw = getattr(resp.choices[0].message, "content", "") or ""
    else:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            **completion_kwargs,
        )

        if resp.choices and resp.choices[0].message:
            raw = getattr(resp.choices[0].message, "content", "") or ""
        if hasattr(resp, "usage") and resp.usage:
            total_tokens += getattr(resp.usage, "total_tokens", 0) or 0

    usage = {"total_tokens": total_tokens} if total_tokens else None

    return {
        "question_id": item.get("question_id"),
        "task": item.get("task"),
        "gt": item.get("gt"),
        "raw": raw,
        "tool_calls": tool_calls_log,
        "usage": usage,
    }


def _responses_item_type(item: Any) -> Optional[str]:
    if isinstance(item, dict):
        return item.get("type")
    return getattr(item, "type", None)


def _responses_parse_function_call(fc: Any) -> Tuple[str, str, Dict[str, Any]]:
    """From Responses API It’s... function_call Project Resolution name、call_id、arguments。"""
    if isinstance(fc, dict):
        name = str(fc.get("name") or "")
        call_id = str(fc.get("call_id") or "")
        args = json.loads(fc.get("arguments") or "{}")
    else:
        name = str(getattr(fc, "name", "") or "")
        call_id = str(getattr(fc, "call_id", "") or "")
        args = json.loads(getattr(fc, "arguments", "") or "{}")
    return name, call_id, args


def run_inference_close(
    item: Dict[str, Any],
    client: Optional[Any] = None,
    model: str = "Qwen/Qwen3.5-9B",
    system_prompt: Optional[str] = None,
    temperature: float = 0.0,
    stream: bool = False,
    use_tools: bool = False,
    max_iter: int = 1,
    use_oracle: bool = False,
    image_first: bool = False,
) -> Dict[str, Any]:
    """
    For individual item Conduct VLM Logic, support multi-figure input。

    Parameters:
        item: load_qa_with_images Back items[i]，Required question、image_paths Wait.。
        client: OpenAI Compatible chat client；If None Use default local vLLM。
        model: Model Name。
        system_prompt: System Hints；None Use default when。
        temperature: Sample temperature。
        stream: If True，& Current Print Model stdout。
        image_first: True Hour user Text is first chart (and RemoteReasoner Unanimously.）。

    Back:
        {
            "question_id": str,
            "raw": str,           # Model Original Output
            "parsed_answer": str | None,  # From <answer> Parsed answer
            "usage": dict | None,  # tokens Usage
        }
    """

    if client is None:
        client = OpenAI(api_key="YOUR_API_KEY", base_url="https://your-api-endpoint.example/v1")

    _DEFAULT_SYSTEM = (
        "You are a helpful vision-language assistant. "
        "Answer the question based on the given image(s). "
        "Output your final answer inside <answer> and </answer> tags."
    )

    sys_prompt = system_prompt if system_prompt is not None else _DEFAULT_SYSTEM

    user_content = build_user_prompt_close(item, use_oracle, image_first=image_first)

    # print("sys_prompt:", sys_prompt)
    # print("user_content:", _first_text_in_user_content_blocks(user_content, ("input_text", "text")),)

    if use_tools:
        tools = _build_tools_for_record(item)
    else:
        tools = None
    # print("sys_prompt:", sys_prompt)
    # print("user_text:", content[0]["text"])

    raw = ""
    usage: Optional[Dict[str, Any]] = None
    tool_calls_log: List[Dict[str, Any]] = []
    total_tokens = 0
    forced_question_id = item.get("question_id")

    if use_tools:
        input_list: List[Any] = [{"role": "user", "content": user_content}]
        resp: Optional[Any] = None
        for turn in range(max_iter):
            resp = client.responses.create(
                model=model,
                instructions=sys_prompt,
                tools=tools,
                tool_choice="required" if turn == 0 else "auto",
                reasoning={"effort": "high"},
                text={"verbosity": "medium"},
                input=input_list,
            )
            if hasattr(resp, "usage") and resp.usage:
                total_tokens += getattr(resp.usage, "total_tokens", 0) or 0

            output = getattr(resp, "output", None) or []
            calls = [it for it in output if _responses_item_type(it) == "function_call"]
            if not calls:
                raw = getattr(resp, "output_text", "") or ""
                break

            input_list.extend(output)
            for fc in calls:
                func_name, call_id, func_args = _responses_parse_function_call(fc)
                if forced_question_id and func_name in {
                    "get_chm_point_depth",
                    "get_chm_box_depth",
                    "get_chm_circle_depth",
                }:
                    func_args["question_id"] = forced_question_id

                func = _TOOL_FUNCTIONS.get(func_name)
                try:
                    if not func:
                        result = {"error": "Tool not found", "tool": func_name}
                    else:
                        result = func(**func_args)
                except Exception as e:
                    result = {"error": str(e), "tool": func_name, "args": func_args}

                tool_calls_log.append(
                    {"name": func_name, "args": func_args, "result": result}
                )
                input_list.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(result, ensure_ascii=False),
                    }
                )
        else:
            if resp is not None:
                raw = getattr(resp, "output_text", "") or ""

        usage = {"total_tokens": total_tokens} if total_tokens else None
    else:
        resp = client.responses.create(
            model=model,
            instructions=sys_prompt,
            reasoning={
                "effort": "high"
            },
            text={
                "verbosity": "medium",
            },
            input=[{"role": "user", "content": user_content}],
        )
        raw = getattr(resp, "output_text", "") or ""
        if hasattr(resp, "usage") and resp.usage:
            u = resp.usage
            usage = {
                "total_tokens": getattr(u, "total_tokens", 0) or 0,
            }

    return {
        "question_id": item.get("question_id"),
        "task": item.get("task"),
        "gt": item.get("gt"),
        "raw": raw,
        "tool_calls": tool_calls_log,
        "usage": usage,
    }
# ──────────────────────────────────────────────
# Save result
# ──────────────────────────────────────────────

def save_result(
    result: Dict[str, Any],
    score: Dict[str, Any],
    output_dir: str,
) -> str:
    """
    Saves the single reasoning and rating as JSON Documentation。

    Contents structure：
        <output_dir>/<task>/<question_id>.json

    Parameters:
        result:     run_inference return value, to contain question_id、task Paragraph。
        score:      evaluate_answer return value, including correct、method、parsed_answer。
        output_dir: Root Output Directory。

    Back:
        Absolute path to save files。
    """
    question_id = str(result.get("question_id") or "unknown")
    task = str(result.get("task") or "unknown")

    task_dir = os.path.join(output_dir, task)
    os.makedirs(task_dir, exist_ok=True)

    save_path = os.path.join(task_dir, f"{question_id}.json")

    payload = {**result, "score": score}
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return save_path


# ──────────────────────────────────────────────
# Tools
# ──────────────────────────────────────────────

def _build_tools_for_record(record: Dict[str, Any]) -> list[Dict[str, Any]]:
    """
    Based on current sample question_id and image_size/roi_size Dynamic Structure tools schema：
    - subimage_key It’s... enum Switch to Task Type
    - col/row/c0/r0/c1/r1 It’s... description , and write the upper boundary of the coordinates (e.g., <256）
    """
    qid = record.get("question_id") or record.get("id") or ""
    task_id = _infer_task_from_qid(qid)
    enum_values = _subimage_enum_for_task(task_id)
    coord_size = _coord_size_for_task(record)

    h = w = None
    if coord_size is not None:
        h, w = coord_size

    def _coord_desc(base: str, axis: str) -> str:
        if axis == "x" and w is not None:
            return f"{base} (must be >=0 and <= {w})"
        if axis == "y" and h is not None:
            return f"{base} (must be >=0 and <= {h})"
        return base

    def _bbox_coord_desc(base: str, axis: str) -> str:
        if axis == "x" and w is not None:
            return f"{base} (must be within [0, {w}] and c0 < c1)"
        if axis == "y" and h is not None:
            return f"{base} (must be within [0, {h}] and r0 < r1)"
        return base

    subimage_prop = {
        "type": "string",
        "enum": enum_values,
        "description": f"Which sub-image to query, One at a time. Allowed values: {', '.join(enum_values)}.",
    }

    tools: list[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "get_chm_point_depth",
                "description": (
                    "Read the CHM height (meters) at a single pixel point. "
                    "Coordinate system: origin at top-left; col/x increases to the right; row/y increases downward."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        # question_id Automatically injected by evaluation script，schema No more exposure.
                        "subimage_key": subimage_prop,
                        "col": {
                            "type": "number",
                            "description": _coord_desc("Pixel column (x)", "x"),
                        },
                        "row": {
                            "type": "number",
                            "description": _coord_desc("Pixel row (y)", "y"),
                        },
                    },
                    "required": ["subimage_key", "col", "row"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_chm_box_depth",
                "description": (
                    "Read CHM heights within an axis-aligned box ROI and return mean/median/std/p10/p90/max/min/var (meters). "
                    "Coordinate system: origin at top-left; col/x increases to the right; row/y increases downward."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subimage_key": subimage_prop,
                        "c0": {
                            "type": "number",
                            "description": _bbox_coord_desc("Top-left col (x0)", "x"),
                        },
                        "r0": {
                            "type": "number",
                            "description": _bbox_coord_desc("Top-left row (y0)", "y"),
                        },
                        "c1": {
                            "type": "number",
                            "description": _bbox_coord_desc("Bottom-right col (x1), exclusive", "x"),
                        },
                        "r1": {
                            "type": "number",
                            "description": _bbox_coord_desc("Bottom-right row (y1), exclusive", "y"),
                        },
                    },
                    "required": ["subimage_key", "c0", "r0", "c1", "r1"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_chm_circle_depth",
                "description": (
                    "Read CHM heights within a circular ROI and return mean/median/std/p10/p90/max/min/var (meters). "
                    "Coordinate system: origin at top-left; col/x increases to the right; row/y increases downward."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subimage_key": subimage_prop,
                        "col": {
                            "type": "number",
                            "description": _coord_desc("Center col (x)", "x"),
                        },
                        "row": {
                            "type": "number",
                            "description": _coord_desc("Center row (y)", "y"),
                        },
                        "radius": {
                            "type": "number",
                            "description": "Radius in pixels (>0)",
                        },
                    },
                    "required": ["subimage_key", "col", "row", "radius"],
                },
            },
        },
    ]

    # One theme returns only one type of tool
    if task_id.startswith("l1_"):
        return [tools[0]]
    if task_id.startswith("l5_3_"):
        return [tools[2]]
    return [tools[1]]
