import numpy as np
import rasterio
from rasterio.windows import Window
from typing import Dict, Any, List, Optional, Tuple
import json
import os
from scipy import ndimage
import re


CHM_NODATA = 65535


def _check_bounds(x: int, y: int, width: int, height: int):
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(
            f"Pixel ({x},{y}) out of bounds (width={width}, height={height})"
        )


def _bbox_to_window(roi, width, height):
    """
    roi format: [x, y, w, h]
    """
    x0, y0, w, h = roi

    if w <= 0 or h <= 0:
        raise ValueError("Invalid bbox: width and height must be > 0")

    x1 = x0 + w
    y1 = y0 + h

    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ValueError(
            f"BBox out of bounds: (x={x0}, y={y0}, w={w}, h={h}) "
            f"with image size (width={width}, height={height})"
        )

    return Window(x0, y0, w, h)


def _sample_polyline(points, width, height):
    pixels = []
    for (x, y) in points:
        _check_bounds(x, y, width, height)
        pixels.append((x, y))
    return pixels


def _sample_circle(center, radius, width, height):
    cx, cy = center
    _check_bounds(cx, cy, width, height)

    if radius <= 0:
        raise ValueError("Circle radius must be > 0")

    pixels = []
    r2 = radius * radius

    x_min = max(0, cx - radius)
    x_max = min(width - 1, cx + radius)
    y_min = max(0, cy - radius)
    y_max = min(height - 1, cy + radius)

    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                pixels.append((x, y))

    return pixels


def _compute_statistics(arr_meters):
    valid_mask = np.isfinite(arr_meters)
    valid_vals = arr_meters[valid_mask]

    stats = {
        "p90_height": None,
        "p75_height": None,
        "p25_height": None,
        "mean_height": None,
        "valid_pixel_count": 0,
    }

    if valid_vals.size > 0:
        stats["p90_height"] = float(np.percentile(valid_vals, 90))
        stats["p75_height"] = float(np.percentile(valid_vals, 75))
        stats["p25_height"] = float(np.percentile(valid_vals, 25))
        stats["mean_height"] = float(np.mean(valid_vals))
        stats["valid_pixel_count"] = int(valid_mask.sum())

    return stats


def get_chm_depth_info(
    chm_path: str,
    roi: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:

    result = {
        "file_path": chm_path,
        "success": False,
        "metadata": {},
        "statistics": {},
        "data": None,
    }

    try:
        with rasterio.open(chm_path) as ds:
            width = ds.width
            height = ds.height

            result["metadata"] = {
                "width": width,
                "height": height,
                "crs": str(ds.crs),
                "transform": [float(x) for x in ds.transform[:6]],
            }

            full_data = ds.read(1).astype(np.float32)

            # =============================
            # ✅ Uniform object ROI Parsing
            # =============================

            if roi is None:
                raw_data = full_data

            elif isinstance(roi, dict):

                roi_type = roi.get("type")
                coords = roi.get("coordinates")

                if roi_type == "point":
                    x, y = coords
                    _check_bounds(x, y, width, height)
                    raw_data = np.array([[full_data[y, x]]], dtype=np.float32)

                elif roi_type == "bbox":
                    x, y, w, h = coords
                    window = _bbox_to_window([x, y, w, h], width, height)
                    raw_data = ds.read(1, window=window).astype(np.float32)

                elif roi_type == "polyline":
                    pixels = _sample_polyline(coords, width, height)
                    raw_data = np.array(
                        [full_data[y, x] for x, y in pixels],
                        dtype=np.float32,
                    )

                elif roi_type == "circle":
                    center = coords
                    radius = roi.get("radius")

                    if radius is None:
                        raise ValueError("Circle ROI requires radius")

                    pixels = _sample_circle(center, radius, width, height)
                    raw_data = np.array(
                        [full_data[y, x] for x, y in pixels],
                        dtype=np.float32,
                    )

                else:
                    raise ValueError(f"Unsupported ROI type: {roi_type}")

            else:
                raise ValueError("Unsupported ROI format")

            # =============================
            # Unit conversion + NODATA Processing
            # =============================

            chm_meters = np.where(
                raw_data == CHM_NODATA,
                np.nan,
                raw_data / 100.0
            )

            stats = _compute_statistics(chm_meters)
            result["statistics"] = stats

            try:
                result["data"] = chm_meters.tolist()
            except Exception:
                result["data"] = {"shape": chm_meters.shape}

            result["success"] = True

    except Exception as e:
        result["error"] = str(e)
        result["success"] = False

    return result


# =============================================================================
# ROI Tools (points) / Box / Circle）
# - Dependencies only question_id + subimage_key + Coordinates
# - Internal Auto：question_id -> jsonl -> record -> chm_path/size -> Read/Statistics
# - Coordinate system: Top Left of Point，col/x Increase Right，row/y Increase Down
# =============================================================================

_JSONL_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}
_QA_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _repo_root() -> str:
    # eval/chm_tool.py -> repo root
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _abs_path(p: str) -> str:
    if not p:
        return p
    if os.path.isabs(p):
        return p
    if p.startswith(("data/chm/", "data/naip/")):
        source_root = os.getenv("VERTICUE_SOURCE_ROOT")
        if source_root:
            return os.path.join(source_root, p.removeprefix("data/"))
    return os.path.join(_repo_root(), p)


def _task_prefix(question_id: str) -> str:
    """
    e.g. l4_2_0 -> l4_2
    """
    parts = (question_id or "").split("_")
    if len(parts) < 2:
        raise ValueError(f"Invalid question_id: {question_id}")
    return "_".join(parts[:2])


_TASK_TO_JSONL_REL = {
    # L1
    "l1_1": "data/VertiCueBench/gt_l1/L1-1/gt_l1_1.jsonl",
    "l1_2": "data/VertiCueBench/gt_l1/L1-2/gt_l1_2.jsonl",
    "l1_3": "data/VertiCueBench/gt_l1/L1-3/gt_l1_3.jsonl",
    "l1_4": "data/VertiCueBench/gt_l1/L1-4/gt_l1_4.jsonl",
    # L2
    "l2_1": "data/VertiCueBench/gt_l2/L2-1/gt_l2_1.jsonl",
    "l2_2": "data/VertiCueBench/gt_l2/L2-2/gt_l2_2.jsonl",
    "l2_3": "data/VertiCueBench/gt_l2/L2-3/gt_l2_3.jsonl",
    "l2_4": "data/VertiCueBench/gt_l2/L2-4/gt_l2_4.jsonl",
    # L3
    "l3_1": "data/VertiCueBench/gt_l3/L3-1/gt_l3_1.jsonl",
    "l3_2": "data/VertiCueBench/gt_l3/L3-2/gt_l3_2.jsonl",
    "l3_3": "data/VertiCueBench/gt_l3/L3-3/gt_l3_3.jsonl",
    # L4
    "l4_1": "data/VertiCueBench/gt_l4/L4-1/gt_l4_1.jsonl",
    "l4_2": "data/VertiCueBench/gt_l4/L4-2/gt_l4_2.jsonl",
    "l4_3": "data/VertiCueBench/gt_l4/L4-3/gt_l4_3.jsonl",
    # L5
    "l5_1": "data/VertiCueBench/gt_l5/L5-1/gt_l5_1.jsonl",
    "l5_2": "data/VertiCueBench/gt_l5/L5-2/gt_l5_2.jsonl",
    "l5_3": "data/VertiCueBench/gt_l5/L5-3/gt_l5_3.jsonl",
}


def _jsonl_path_for_question_id(question_id: str) -> str:
    prefix = _task_prefix(question_id)
    rel = _TASK_TO_JSONL_REL.get(prefix)
    if not rel:
        raise ValueError(
            f"Unsupported task prefix: {prefix}. "
            f"Supported: {sorted(_TASK_TO_JSONL_REL.keys())}"
        )
    return os.path.join(_repo_root(), rel)


def _load_jsonl_index(jsonl_path: str) -> Dict[str, Dict[str, Any]]:
    """
    Cache: {jsonl_path: {id -> record}}
    """
    if jsonl_path in _JSONL_CACHE:
        return _JSONL_CACHE[jsonl_path]

    index: Dict[str, Dict[str, Any]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec_id = rec.get("id") or rec.get("question_id")
            if rec_id:
                index[str(rec_id)] = rec

    _JSONL_CACHE[jsonl_path] = index
    return index


def _get_record(question_id: str) -> Tuple[str, Dict[str, Any]]:
    jsonl_path = os.getenv("VERTICUE_GT_INDEX") or _jsonl_path_for_question_id(question_id)
    idx = _load_jsonl_index(jsonl_path)
    rec = idx.get(str(question_id))
    if not rec:
        raise ValueError(f"question_id not found in jsonl: {question_id} ({jsonl_path})")
    return jsonl_path, rec


def _qa_jsonl_path() -> str:
    # Fixed Use eval/eval_data/QA.jsonl（Default input for the current evaluation script）
    return os.path.join(_repo_root(), "eval", "eval_data", "QA.jsonl")


def _load_qa_index(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Cache: {qa_jsonl_path: {question_id -> qa_record}}
    """
    if path in _QA_CACHE:
        return _QA_CACHE[path]
    idx: Dict[str, Dict[str, Any]] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                qid = rec.get("question_id") or rec.get("id")
                if qid:
                    idx[str(qid)] = rec
    except Exception:
        idx = {}
    _QA_CACHE[path] = idx
    return idx


def _question_text_for_id(question_id: str) -> Optional[str]:
    qa_path = _qa_jsonl_path()
    idx = _load_qa_index(qa_path)
    rec = idx.get(str(question_id))
    if not rec:
        return None
    q = rec.get("question")
    return q if isinstance(q, str) else None


def _extract_threshold_m_from_question(question: Optional[str]) -> Optional[float]:
    """
    From QA It’s... question Draw threshold in text T（Unit: Me）。
    Compatibility with Current QA Typical writing of templates：
    - "h > 1 meters"
    - "height exceeds 10 meters"
    - "above 8 m"
    - "threshold of 10 meters"
    - "above the 3-meter cutoff"
    """
    if not question:
        return None

    q = question.replace("−", "-")

    # -----------------------------
    # English (QA Template Common Writing)
    # -----------------------------
    # "height > T m"
    m = re.search(r"\bheight\s*>\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|meter|meters)\b", q, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))

    # "h > T m"（A few Templates/Variable）
    m = re.search(r"\bh\s*>\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|meter|meters)\b", q, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))

    # "greater than T m/meters"
    m = re.search(r"\bgreater\s+than\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|meter|meters)\b", q, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))

    # "exceeds T meters"
    m = re.search(r"\bexceed(?:s|ing)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|meter|meters)\b", q, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))

    # "above T m/meters"
    m = re.search(r"\babove\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|meter|meters)\b", q, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))

    # "threshold of T meters"
    m = re.search(r"\bthreshold\s+of\s+([0-9]+(?:\.[0-9]+)?)\s*(?:m|meter|meters)\b", q, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))

    # "T-meter cutoff"
    m = re.search(r"\b([0-9]+(?:\.[0-9]+)?)\s*-\s*meter\s+cutoff\b", q, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))

    # -----------------------------
    # Chinese (QA Template Common Writing)
    # -----------------------------
    # "Height > T Mee."
    m = re.search(r"\u9ad8\u5ea6\s*>\s*([0-9]+(?:\.[0-9]+)?)\s*\u7c73", q)
    if m:
        return float(m.group(1))

    # "h>T Mee." / "h > T Mee."
    m = re.search(r"\bh\s*>\s*([0-9]+(?:\.[0-9]+)?)\s*\u7c73", q)
    if m:
        return float(m.group(1))

    # "Height greater than/Over/above T Mee."
    m = re.search(r"\u9ad8\u5ea6\s*(?:\u5927\u4e8e|\u8d85\u8fc7|\u9ad8\u4e8e)\s*([0-9]+(?:\.[0-9]+)?)\s*\u7c73", q)
    if m:
        return float(m.group(1))

    return None


def _as_wh(size_val: Any) -> Tuple[int, int]:
    if (
        isinstance(size_val, (list, tuple))
        and len(size_val) == 2
        and all(isinstance(x, (int, float)) for x in size_val)
    ):
        w, h = int(size_val[0]), int(size_val[1])
        return w, h
    raise ValueError(f"Invalid image_size/roi_size: {size_val}")


def _normalize_subimage_key(subimage_key: Optional[str]) -> str:
    key = (subimage_key or "only").strip()
    return key


def _resolve_chm_context(
    question_id: str, subimage_key: Optional[str]
) -> Dict[str, Any]:
    """
    Back:
      - chm_path: str
      - crop_size_wh: (W,H)  # Model input coordinates“Subchart/Crop Blocks”Size for border checks
      - translation_xy: (dx,dy)  # Will crop Coordinates -> CHM Equalisation of pixel coordinates
      - debug: dict
    """
    jsonl_path, rec = _get_record(question_id)
    key = _normalize_subimage_key(subimage_key)
    task = _task_prefix(question_id)

    debug: Dict[str, Any] = {"jsonl_path": jsonl_path, "task_prefix": task}

    # Default: Single Chart / whole-image
    if task in {"l1_1", "l1_2", "l1_3", "l1_4", "l2_1", "l2_2", "l2_3", "l2_4", "l3_1", "l3_2", "l3_3", "l5_3"}:
        if key not in {"only", ""}:
            raise ValueError(
                f"subimage_key must be 'only' for {task}. got={key}"
            )
        chm_path = _abs_path(rec["chm_path"])
        w, h = _as_wh(rec["image_size"])
        return {
            "chm_path": chm_path,
            "crop_size_wh": (w, h),
            "translation_xy": (0, 0),
            "debug": debug,
        }

    # L4-3: chm_path is dict {left,right}
    if task == "l4_3":
        if key not in {"left", "right"}:
            raise ValueError("subimage_key must be 'left' or 'right' for l4_3")
        chm_dict = rec.get("chm_path") or {}
        if not isinstance(chm_dict, dict) or key not in chm_dict:
            raise ValueError(f"Missing chm_path.{key} in record")
        chm_path = _abs_path(chm_dict[key])
        w, h = _as_wh(rec["image_size"])
        return {
            "chm_path": chm_path,
            "crop_size_wh": (w, h),
            "translation_xy": (0, 0),
            "debug": debug,
        }

    # L5-1: evidence_gt.per_option_paths.{A,B,C,D} + image_size（No one returns anchor）
    if task == "l5_1":
        if key not in {"A", "B", "C", "D"}:
            raise ValueError("subimage_key must be one of A/B/C/D for l5_1")
        paths = ((rec.get("evidence_gt") or {}).get("per_option_paths") or {}) or (
            (rec.get("anchor") or {}).get("per_option_paths") or {}
        )
        w, h = _as_wh(paths.get("image_size"))
        opt = paths.get(key) or {}
        chm_path = opt.get("chm_path")
        if not chm_path:
            raise ValueError(f"Missing per_option_paths.{key}.chm_path (evidence_gt or anchor)")
        return {
            "chm_path": _abs_path(chm_path),
            "crop_size_wh": (w, h),
            "translation_xy": (0, 0),
            "debug": debug,
        }

    # L5-2: evidence_gt.per_option_paths.{up,low} + image_size（No one returns anchor）
    if task == "l5_2":
        if key not in {"up", "low"}:
            raise ValueError("subimage_key must be 'up' or 'low' for l5_2")
        paths = ((rec.get("evidence_gt") or {}).get("per_option_paths") or {}) or (
            (rec.get("anchor") or {}).get("per_option_paths") or {}
        )
        w, h = _as_wh(paths.get("image_size"))
        opt = paths.get(key) or {}
        chm_path = opt.get("chm_path")
        if not chm_path:
            raise ValueError(f"Missing per_option_paths.{key}.chm_path (evidence_gt or anchor)")
        return {
            "chm_path": _abs_path(chm_path),
            "crop_size_wh": (w, h),
            "translation_xy": (0, 0),
            "debug": debug,
        }

    # L4-1: Models are on the whole picture. 256×256 Viewed on the Chart 4 One. ROI box, so：
    # - Tool coordinates directly using the intuitive coordinates（image_size），Scope bound to 0–H/W
    # - Still allowed through subimage_key Distinction“Which one are you looking at? ROI”，But no more cropping./Move CHM；
    #   ♪ That is always complete ♪ CHM Read depth up, with RGB Preview of the whole map coordinates。
    if task == "l4_1":
        chm_path = _abs_path(rec.get("chm_path"))
        if not chm_path:
            raise ValueError("Missing chm_path in record")
        img_size = rec.get("image_size") or rec.get("roi_size")
        w, h = _as_wh(img_size)

        # subimage_key As a result of“Current References ROI”, without prejudice to the coordinates system；
        # For the sake of RGB Preview alignment. translation_xy=(0,0)，Coordinates explain directly on the map.。
        if key not in {"only", "", "A", "B", "C", "D"}:
            raise ValueError("subimage_key must be only/A/B/C/D for l4_1")
        debug.update({"l4_coord_space": "full_image", "image_size": [w, h]})
        return {
            "chm_path": chm_path,
            "crop_size_wh": (w, h),
            "translation_xy": (0, 0),
            "debug": debug,
        }

    # L4-2: chm_boxes {A,B,C,D} on whole chm_path
    if task == "l4_2":
        if key not in {"A", "B", "C", "D"}:
            raise ValueError("subimage_key must be one of A/B/C/D for l4_2")
        chm_path = _abs_path(rec.get("chm_path"))
        if not chm_path:
            raise ValueError("Missing chm_path in record")
        roi_size = rec.get("roi_size")
        w, h = _as_wh(roi_size)
        boxes = rec.get("chm_boxes") or {}
        box = boxes.get(key)
        if not box:
            raise ValueError(f"Missing chm_boxes.{key} for l4_2")
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            raise ValueError(f"Invalid chm_boxes.{key} format: {box}")
        dx, dy = int(box[0]), int(box[1])
        debug.update({"box": list(box)})
        return {
            "chm_path": chm_path,
            "crop_size_wh": (w, h),
            "translation_xy": (dx, dy),
            "debug": debug,
        }

    raise ValueError(f"Unsupported task prefix: {task}")


def _to_meters(raw: np.ndarray) -> np.ndarray:
    raw = raw.astype(np.float32, copy=False)
    return np.where(raw == CHM_NODATA, np.nan, raw / 100.0)


def _stats_1d(vals_m: np.ndarray) -> Dict[str, Any]:
    valid = vals_m[np.isfinite(vals_m)]
    if valid.size == 0:
        return {
            "valid_pixel_count": 0,
            "mean_height_m": None,
            "median_height_m": None,
            "max_height_m": None,
            "min_height_m": None,
        }
    return {
        "valid_pixel_count": int(valid.size),
        "mean_height_m": float(np.mean(valid)),
        "median_height_m": float(np.median(valid)),
        "max_height_m": float(np.max(valid)),
        "min_height_m": float(np.min(valid)),
    }


def _nanpercentile_safe(x: np.ndarray, q: float) -> Optional[float]:
    v = x[np.isfinite(x)]
    if v.size == 0:
        return None
    return float(np.nanpercentile(v, q))


def _local_std_5x5(arr: np.ndarray) -> np.ndarray:
    """
    and gt_l3_build.py Corresponding 5x5 Local standard deviation (neglect) NaN）。
    Here. uniform_filter Almost achieved，NaN By 0 Use a valid mimemeter to fix the volume after participating in the volume。
    """
    a = arr.astype(np.float64)
    valid = np.isfinite(a)
    a0 = np.where(valid, a, 0.0)
    cnt = ndimage.uniform_filter(valid.astype(np.float64), size=5, mode="constant", cval=0.0) * 25.0
    s1 = ndimage.uniform_filter(a0, size=5, mode="constant", cval=0.0) * 25.0
    s2 = ndimage.uniform_filter(a0 * a0, size=5, mode="constant", cval=0.0) * 25.0
    mean = np.where(cnt > 0, s1 / cnt, np.nan)
    ex2 = np.where(cnt > 0, s2 / cnt, np.nan)
    var = ex2 - mean * mean
    var = np.maximum(var, 0.0)
    return np.sqrt(var).astype(np.float32)


def _local_max_5x5(arr: np.ndarray) -> np.ndarray:
    m = ndimage.maximum_filter(arr, size=5, mode="constant", cval=np.nan)
    valid = np.isfinite(arr)
    return (arr >= m) & valid & np.isfinite(m)


def _quadrant_means(x: np.ndarray) -> np.ndarray:
    """Split the arrays 4 Calculate the Quadratic Mean (neglect) after the quadrant NaN），Back [TL,TR,BL,BR]。"""
    H, W = x.shape
    rmid, cmid = H // 2, W // 2
    quads = [x[:rmid, :cmid], x[:rmid, cmid:], x[rmid:, :cmid], x[rmid:, cmid:]]
    out = []
    for q in quads:
        v = q[np.isfinite(q)]
        out.append(float(np.mean(v)) if v.size else 0.0)
    return np.array(out, dtype=np.float32)


def _downsample_to_16(x: np.ndarray) -> np.ndarray:
    """resize Present. 16x16（For pearson correlation）；NaN Reservations。"""
    if x.shape == (16, 16):
        return x.astype(np.float32)
    zoom_r = 16 / max(x.shape[0], 1)
    zoom_c = 16 / max(x.shape[1], 1)
    z = ndimage.zoom(np.where(np.isfinite(x), x, 0.0).astype(np.float32), (zoom_r, zoom_c), order=1)
    # Sync scaling effective mask, avoid NaN By 0 Contamination
    m = ndimage.zoom(np.isfinite(x).astype(np.float32), (zoom_r, zoom_c), order=0)
    z = np.where(m > 0.5, z, np.nan)
    if z.shape != (16, 16):
        z = z[:16, :16]
        if z.shape != (16, 16):
            pad = np.full((16, 16), np.nan, dtype=np.float32)
            pad[: z.shape[0], : z.shape[1]] = z
            z = pad
    return z.astype(np.float32)


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    va = a.reshape(-1)
    vb = b.reshape(-1)
    m = np.isfinite(va) & np.isfinite(vb)
    if int(m.sum()) < 4:
        return 0.0
    xa = va[m].astype(np.float64)
    xb = vb[m].astype(np.float64)
    xa -= xa.mean()
    xb -= xb.mean()
    den = float(np.sqrt(np.sum(xa * xa) * np.sum(xb * xb))) + 1e-12
    return float(np.sum(xa * xb) / den)


def _linear_slope_1d(y: np.ndarray) -> Optional[float]:
    """One dollar linear regression slope；y Medium NaN They’ll be ignored.。"""
    m = np.isfinite(y)
    if int(m.sum()) < 4:
        return None
    x = np.arange(y.size, dtype=np.float64)[m]
    yy = y[m].astype(np.float64)
    xm = x.mean()
    ym = yy.mean()
    den = np.sum((x - xm) ** 2) + 1e-12
    slope = float(np.sum((x - xm) * (yy - ym)) / den)
    return slope


def _centroid_of_mask(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return float(np.mean(ys)), float(np.mean(xs))


def _two_largest_components(binary: np.ndarray) -> Tuple[int, int, Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """
    8 Neighbourhood connectivity, return (dominant_size, runner_up_size, dominant_centroid_rc, runner_up_centroid_rc)
    centroid Yes. (row, col) Floating Point Coordinates (currently) box Coordinate System within）。
    """
    structure = np.ones((3, 3), dtype=int)
    labeled, n = ndimage.label(binary.astype(np.uint8), structure=structure)
    if n <= 0:
        return 0, 0, None, None
    comps: List[Tuple[int, Optional[Tuple[float, float]]]] = []
    for i in range(1, n + 1):
        m = labeled == i
        sz = int(m.sum())
        if sz <= 0:
            continue
        ctr = _centroid_of_mask(m)
        comps.append((sz, ctr))
    comps.sort(key=lambda t: -t[0])
    dom_sz, dom_ctr = comps[0]
    run_sz, run_ctr = comps[1] if len(comps) > 1 else (0, None)
    return dom_sz, run_sz, dom_ctr, run_ctr


def _dominant_peak_cluster_stats(peak_mask: np.ndarray, radius_px: int = 12, min_cluster_size: int = 5) -> Tuple[int, int, Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """
    Yeah. peak Dots for fixed radius cluster (and check)），Back：
      (dominant_cluster_size, runner_up_cluster_size, dominant_centroid_rc, runner_up_centroid_rc)
    centroid Yes. (row,col) Floating Point Coordinates (currently) box Coordinate System within）。
    """
    ys, xs = np.where(peak_mask)
    n = int(ys.size)
    if n < min_cluster_size:
        return 0, 0, None, None
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    r2 = float(radius_px * radius_px)
    for i in range(n):
        yi, xi = float(ys[i]), float(xs[i])
        for j in range(i + 1, n):
            dy = yi - float(ys[j])
            dx = xi - float(xs[j])
            if (dy * dy + dx * dx) <= r2:
                pi, pj = find(i), find(j)
                if pi != pj:
                    parent[pi] = pj

    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)

    comps: List[Tuple[int, Optional[Tuple[float, float]]]] = []
    for idxs in clusters.values():
        if len(idxs) < min_cluster_size:
            continue
        rows = ys[idxs].astype(np.float64)
        cols = xs[idxs].astype(np.float64)
        ctr = (float(rows.mean()), float(cols.mean()))
        comps.append((len(idxs), ctr))
    if not comps:
        return 0, 0, None, None
    comps.sort(key=lambda t: -t[0])
    dom_sz, dom_ctr = comps[0]
    run_sz, run_ctr = comps[1] if len(comps) > 1 else (0, None)
    return int(dom_sz), int(run_sz), dom_ctr, run_ctr


def _box_reference_context(question_id: str, ctx: Dict[str, Any], rec: Dict[str, Any]) -> Tuple[Optional[List[int]], np.ndarray, np.ndarray]:
    """
    Back (reference_box_in_full_coords_or_None, ref_h_m, ref_valid_mask)
    - If reference To whole picture：reference_box=None，ref_* For the whole picture CHM（Corresponding ctx It’s... chm_path）
    - If reference Box：reference_box=[c0,r0,c1,r1]（full coords），ref_* Crop for this box
    """
    prefix = _task_prefix(question_id)
    task = prefix  # l4_1, l4_2, ...
    # default reference Yes.“Current subimage_key Corresponding CHM Painting”（i.e., ctx It’s... crop）
    # Yeah. L4-1/L4-2 Assign by Document jsonl Inside query_box/roi。
    ref_box = None
    if task == "l4_1":
        ref_box = rec.get("query_box")
    elif task == "l4_2":
        ref_box = rec.get("roi")  # The new edition might be... list；The old version might be... {"A": box}
        if isinstance(ref_box, dict):
            ref_box = ref_box.get("A")
    # Return the whole picture if it does not exist
    if not (isinstance(ref_box, (list, tuple)) and len(ref_box) == 4):
        with rasterio.open(ctx["chm_path"]) as ds:
            raw = ds.read(1).astype(np.float32)
        hm = _to_meters(raw)
        v = np.isfinite(hm)
        return None, hm, v

    c0, r0, c1, r1 = [int(x) for x in ref_box]
    with rasterio.open(ctx["chm_path"]) as ds:
        raw = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    hm = _to_meters(raw)
    v = np.isfinite(hm)
    return [c0, r0, c1, r1], hm, v


def get_chm_point_depth(
    question_id: str,
    subimage_key: Optional[str],
    col: int,
    row: int,
) -> Dict[str, Any]:
    """
    A point depth reading tool: returns the specified pixel point CHM Height (metres)）。
    Coordinate system: Top Left of Point，col/x Increase Right，row/y Increase Down。
    """
    # docs/tool_reference.md：Point tool returns point_is_valid / point_height
    out: Dict[str, Any] = {"success": False}
    try:
        ctx = _resolve_chm_context(question_id, subimage_key)
        w, h = ctx["crop_size_wh"]
        dx, dy = ctx["translation_xy"]
        out.update(
            {
                "question_id": question_id,
                "subimage_key": _normalize_subimage_key(subimage_key),
                "chm_path_used": ctx["chm_path"],
                "image_size_used": [w, h],
                "applied_translation": [dx, dy],
                "debug": ctx["debug"],
            }
        )
        _check_bounds(int(col), int(row), w, h)
        col_full = int(col) + int(dx)
        row_full = int(row) + int(dy)

        with rasterio.open(ctx["chm_path"]) as ds:
            raw = ds.read(1, window=Window(col_full, row_full, 1, 1))
        m = _to_meters(raw)[0, 0]

        out.update(
            {
                "success": True,
                "point_is_valid": bool(np.isfinite(m)),
                "point_height": None if not np.isfinite(m) else float(m),
            }
        )
    except Exception as e:
        out["error"] = str(e)
    return out


def get_chm_box_depth(
    question_id: str,
    subimage_key: Optional[str],
    c0: int,
    r0: int,
    c1: int,
    r1: int,
) -> Dict[str, Any]:
    """
    Box ROI Deep Reader tool: Back ROI mean value (mean)、median (median)、Standard deviation (std)、P10、P90、Max (max)、Minimum (min)、variance (var)（Mee.）。
    Coordinate system: Top Left of Point，col/x Increase Right，row/y Increase Down。
    Enter the top left and bottom right coordinates of the box [c0,r0,c1,r1]，Request c1>c0 and r1>r0。
    """
    out: Dict[str, Any] = {"success": False}
    try:
        ctx = _resolve_chm_context(question_id, subimage_key)
        w_img, h_img = ctx["crop_size_wh"]
        dx, dy = ctx["translation_xy"]

        c0i, r0i, c1i, r1i = int(c0), int(r0), int(c1), int(r1)
        if not (c1i > c0i and r1i > r0i):
            raise ValueError("Invalid box: require c1>c0 and r1>r0")
        if c0i < 0 or r0i < 0 or c1i > w_img or r1i > h_img:
            raise ValueError(
                f"Box out of bounds in crop: [{c0i},{r0i},{c1i},{r1i}] with crop_size={w_img,h_img}"
            )

        c0f, r0f = c0i + int(dx), r0i + int(dy)
        wf, hf = (c1i - c0i), (r1i - r0i)

        with rasterio.open(ctx["chm_path"]) as ds:
            raw = ds.read(1, window=Window(c0f, r0f, wf, hf))
        m = _to_meters(raw)

        valid = np.isfinite(m)
        box_valid = int(valid.sum())

        if box_valid > 0:
            vals = m[valid].astype(np.float64)
            mean_h = float(np.mean(vals))
            median_h = float(np.median(vals))
            var_h = float(max(float(np.var(vals)), 0.0))
            std_h = float(np.sqrt(var_h))
            max_h = float(np.max(vals))
            min_h = float(np.min(vals))
            p10 = float(np.percentile(vals, 10))
            p90 = float(np.percentile(vals, 90))
        else:
            mean_h = median_h = var_h = std_h = max_h = min_h = p10 = p90 = None

        out.update(
            {
                "success": True,
                "mean": mean_h,
                "median": median_h,
                "std": std_h,
                "p10": p10,
                "p90": p90,
                "max": max_h,
                "min": min_h,
                "var": var_h,
            }
        )
    except Exception as e:
        out["error"] = str(e)
    return out


def get_chm_circle_depth(
    question_id: str,
    subimage_key: Optional[str],
    col: int,
    row: int,
    radius: int,
) -> Dict[str, Any]:
    """
    Circle ROI Deep Reader tool: Back ROI mean value (mean)、median (median)、Standard deviation (std)、P10、P90、Max (max)、Minimum (min)、variance (var)（Mee.）。
    Coordinate system: Top Left of Point，col/x Increase Right，row/y Increase Down。
    Enter as Centre (col,row) And Radius radius（pixel）。
    """
    out: Dict[str, Any] = {"success": False}
    try:
        ctx = _resolve_chm_context(question_id, subimage_key)
        w_img, h_img = ctx["crop_size_wh"]
        dx, dy = ctx["translation_xy"]

        cx, cy, r = int(col), int(row), int(radius)
        _check_bounds(cx, cy, w_img, h_img)
        if r <= 0:
            raise ValueError("radius must be > 0")

        x0 = max(0, cx - r)
        y0 = max(0, cy - r)
        x1 = min(w_img - 1, cx + r)
        y1 = min(h_img - 1, cy + r)
        win_w = (x1 - x0 + 1)
        win_h = (y1 - y0 + 1)

        with rasterio.open(ctx["chm_path"]) as ds:
            raw = ds.read(1, window=Window(x0 + int(dx), y0 + int(dy), win_w, win_h))
        m = _to_meters(raw)

        xs = np.arange(x0, x1 + 1) - cx
        ys = np.arange(y0, y1 + 1) - cy
        xx, yy = np.meshgrid(xs, ys)
        mask = (xx * xx + yy * yy) <= (r * r)
        vals = m[mask]
        valid = np.isfinite(vals)
        valid_cnt = int(valid.sum())

        if valid_cnt > 0:
            vv = vals[valid].astype(np.float64)
            mean_h = float(np.mean(vv))
            median_h = float(np.median(vv))
            var_h = float(max(float(np.var(vv)), 0.0))
            std_h = float(np.sqrt(var_h))
            max_h = float(np.max(vv))
            min_h = float(np.min(vv))
            p10 = float(np.percentile(vv, 10))
            p90 = float(np.percentile(vv, 90))
        else:
            mean_h = median_h = var_h = std_h = max_h = min_h = p10 = p90 = None

        out.update(
            {
                "success": True,
                "mean": mean_h,
                "median": median_h,
                "std": std_h,
                "p10": p10,
                "p90": p90,
                "max": max_h,
                "min": min_h,
                "var": var_h,
            }
        )
    except Exception as e:
        out["error"] = str(e)
    return out