from typing import Any, Dict, Optional

def _infer_task_from_qid(question_id: Optional[str]) -> str:
    """
    According to question_id Roughly extrapolated task type (e.g., l1_*, l4_2_* Wait.），Unifiedly returns to lowercase。
    """
    if not question_id:
        return ""
    return str(question_id).strip().lower()


def _subimage_enum_for_task(task_id: str) -> list[str]:
    """
    Under different missions subimage_key Legal value：
    - L1/L2/L3/L4-1/L5-3: only
    - L4-2/L5-1: A,B,C,D
    - L4-3: left,right
    - L5-2: up,low
    Other unknown tasks retreated only。
    """
    t = task_id or ""
    # L4-1 Allows separate queries for four boxes（A/B/C/D），Coordinates are in the map. 256×256 Scope
    if t.startswith(("l4_1_", "l4_2_", "l5_1_")):
        return ["A", "B", "C", "D"]
    if t.startswith("l4_3_"):
        return ["left", "right"]
    if t.startswith("l5_2_"):
        return ["up", "low"]
    # L1/L2/L3/L4-1/L5-3 and unidentifiable tasks, common use only
    return ["only"]


def _coord_size_for_task(record: Dict[str, Any]) -> Optional[tuple[int, int]]:
    """
    Infering from current sample CHM Top of the coordinates (H, W)，For use in tools schema It’s... description Write “Yes. < H/W”。
    - L4-1/L4-2：Use roi_size（Crop block size when generated）
    - Other（L1/L2/L3/L4-3/L5-*）：Priority Read image_size
    If missing, yes. L5-* Back to 256×256（and GT Generate scripts that are consistent），Otherwise, return None。
    """
    qid = record.get("question_id") or record.get("id") or ""
    task_id = _infer_task_from_qid(qid)

    size = None
    # L4-1：Models are on the whole picture. 256×256 Four are observed in the graph. ROI，So the top of the coordinates is by the whole map. image_size
    if task_id.startswith("l4_1_"):
        size = record.get("image_size") or record.get("roi_size")
    elif task_id.startswith("l4_2_"):
        size = record.get("roi_size") or record.get("image_size")
    else:
        size = record.get("image_size")

    h = w = None
    if isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            h = int(size[0])
            w = int(size[1])
        except Exception:
            h = w = None

    # Yeah. L5-* series, if not supplied in a visible format, press default to generate script CHM_SIZE=256 Back
    if (h is None or w is None) and task_id.startswith("l5_"):
        h = w = 256

    if h is None or w is None or h <= 0 or w <= 0:
        return None
    return h, w


