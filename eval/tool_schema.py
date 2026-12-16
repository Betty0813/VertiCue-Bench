from typing import Any, Dict, Optional

def _infer_task_from_qid(question_id: Optional[str]) -> str:
    """Normalize a question ID for task-prefix matching."""
    if not question_id:
        return ""
    return str(question_id).strip().lower()


def _subimage_enum_for_task(task_id: str) -> list[str]:
    """Return model-facing panel keys for the current task.

    L4-1, L4-2 and SGF use A through D. CC uses left and right.
    CMD uses up and low. L1, L2, L3, OSP and unknown tasks use only.
    """
    t = task_id or ""
    # The four keys identify alternatives for a single tool query.
    if t.startswith(("l4_1_", "l4_2_", "l5_1_")):
        return ["A", "B", "C", "D"]
    if t.startswith("l4_3_"):
        return ["left", "right"]
    if t.startswith("l5_2_"):
        return ["up", "low"]
    # L1, L2, L3, OSP and unknown tasks use the single-panel key.
    return ["only"]


def _coord_size_for_task(record: Dict[str, Any]) -> Optional[tuple[int, int]]:
    """Return (height, width) for the tool coordinate system.

    L4-1 prefers image_size and falls back to roi_size.
    L4-2 prefers roi_size and falls back to image_size.
    Other tasks use image_size. Missing L5 dimensions default to 256 by 256.
    """
    qid = record.get("question_id") or record.get("id") or ""
    task_id = _infer_task_from_qid(qid)

    size = None
    # For L4-1, locate the requested RGB region on the full registered grid.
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
