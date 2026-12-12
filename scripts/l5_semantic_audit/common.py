"""Shared file formats and deterministic, CPU-only audit utilities."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = {
    "forest": "forest", "shrubland": "shrubland", "water": "water",
    "grassland": "Grassland", "developed": "Construction of land", "barren": "Naked.",
    "pasture": "Grassland", "cultivated_crop": "Cropland", "wetland": "Wetlands",
}
CLASS_DESCRIPTIONS = {
    "forest": "The tree crown is the main cover; it is combined with identifiable crowns, textures and perimeter judgements, not required CHM Height Definition。",
    "shrubland": "Shrub cover as a primary cover; only on RGB Select not to determine if the bush is not able to distinguish from the tree.。",
    "water": "The water is visible; the shadow, the dark surface, cannot be judged as water just because the color is dark.。",
    "grassland": "Grassland vegetation is the main plant, and no evidence of clear farming or grazing land management is available。",
    "developed": "Construction, road and other manual construction coverage。",
    "barren": "The natural surface of non-vegetables, such as nudity, rock, etc., is dominated。",
    "pasture": "Agility to pasture or management; if it cannot be reliably distinguished from natural grasslands, choice is uncertain。",
    "cultivated_crop": "A clear cropping, cropping or farm management appearance。",
    "wetland": "Wet vegetation can be identified as coexisting with water；RGB If there’s insufficient evidence, then choose not to be sure.。",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in records:
            f.write(json.dumps(json_value(row), ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows, fields=None):
    path = Path(path)
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(json_value(v), ensure_ascii=False)
                                 if isinstance(v, (dict, list, tuple)) else v)
                             for k, v in row.items() if k in fields})


def mask_png(path, mask):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, "L").save(path)


def load_mask(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mask_metrics(original, reference, valid, unknown):
    original, reference, valid, unknown = [np.asarray(x, dtype=bool)
                                            for x in (original, reference, valid, unknown)]
    if len({x.shape for x in (original, reference, valid, unknown)}) != 1:
        raise ValueError("Mask grid mismatch")
    domain = valid & ~unknown
    a, b = original & domain, reference & domain
    tp, fp, fn = int((a & b).sum()), int((a & ~b & domain).sum()), int((~a & b & domain).sum())
    both_empty = int(a.sum()) == 0 and int(b.sum()) == 0
    return {"valid_pixels": int(valid.sum()), "unknown_pixels": int((valid & unknown).sum()),
            "comparison_pixels": int(domain.sum()), "tp": tp, "fp": fp, "fn": fn,
            "original_foreground": int(a.sum()), "reference_foreground": int(b.sum()),
            "both_empty": both_empty,
            "iou": None if both_empty else ratio(tp, tp + fp + fn),
            "dice": None if both_empty else ratio(2 * tp, 2 * tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "original_fraction": ratio(int(a.sum()), int(domain.sum())),
            "reference_fraction": ratio(int(b.sum()), int(domain.sum()))}


def cohen_kappa(pairs):
    from collections import Counter
    n = len(pairs)
    if not n:
        return None
    agreement = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    return (agreement - expected) / (1 - expected) if expected < 1 else None


def encode_rle(values):
    flat = np.asarray(values, dtype=np.uint8).ravel()
    result = []
    if not flat.size:
        return result
    last, count = int(flat[0]), 0
    for value in flat:
        value = int(value)
        if value != last:
            result.append([last, count])
            last, count = value, 0
        count += 1
    result.append([last, count])
    return result


def decode_rle(runs, shape):
    n = int(np.prod(shape))
    if n <= 0 or n > 4_000_000:
        raise ValueError("Invalid mask dimensions")
    if not isinstance(runs, list) or len(runs) > n:
        raise ValueError("Invalid RLE")
    result = np.empty(n, dtype=np.uint8)
    pos = 0
    for run in runs:
        if not isinstance(run, list) or len(run) != 2:
            raise ValueError("Invalid RLE run")
        value, count = run
        if type(value) is not int or value not in (0, 1, 2, 255) or type(count) is not int or count < 1:
            raise ValueError("Invalid RLE value/count")
        if pos + count > n:
            raise ValueError("RLE exceeds grid")
        result[pos:pos + count] = value
        pos += count
    if pos != n:
        raise ValueError("RLE does not cover grid")
    return result.reshape(shape)


def within(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise ValueError("Path outside audit directory")
    return target
