"""Load the reference data required by the configured comparisons."""
from core import REPO, canon_gt, jsonl, question, sha, unique

GT = REPO/'data/VertiCueBench'
QA = REPO/'eval/eval_data'
CF = ('Baseline', 'Flip', 'Placebo')


def load(qa, gt, id_map=None):
    q, g, files = {}, {}, []
    for f in sorted(qa.glob('QA_L*_*.jsonl')):
        _, label, index = f.stem.split('_')
        leaf = f'{label}-{index}'
        base = gt/f'gt_{label.lower()}' if gt == GT else gt
        gf = gt if gt.is_file() else base/leaf/f'gt_{label.lower()}_{index}.jsonl'
        by_id = unique((r for _,r in jsonl(gf)),lambda r:r['id'])
        for line,r in jsonl(f):
            k = r['question_id']
            if k in q or r['task'] != leaf:
                raise ValueError(f'Duplicate or wrong task {k}')
            ref = by_id[id_map[k] if id_map else k]
            q[k] = question(r, ref)
            q[k].update(qa_file=str(f), qa_line=line, gt_file=str(gf), base_gt=canon_gt(ref['gt']))
            g[k] = ref
        files.extend((dict(path=str(p),sha256=sha(p)) for p in (f,gf)))
    if not q:
        raise ValueError(f'No dataset in {qa}')
    return q,g,files


def group_of(condition):
    if condition in {"Canonical", "Separate", "image_first", "viridis", "gray", "turbo", "legend2", "legend3_1"}:
        return "layout"
    return "flip" if condition in CF else "main"


def make_datasets(conditions):
    """Use identical variant questions across all presentation conditions."""
    from csv import DictReader

    datasets = {}
    main = {"Raw": "raw", "Tool": "raw", "Oracle": "oracle", "RGB-only": "rgb_only"}
    for name in sorted(conditions):
        group = group_of(name)
        if group == "main":
            if name not in main:
                raise ValueError(f"Unknown condition {name}")
            if "Raw" not in datasets:
                datasets["Raw"] = load(QA / "VertiCueBench/raw", GT)[0]
            raw = datasets["Raw"]
            if len(raw) != 1517:
                raise ValueError("Expected the released main set of 1,517 questions.")
            items = raw if name in {"Raw", "Tool"} else load(QA / "VertiCueBench" / main[name], GT)[0]
            expected = {k for k, v in raw.items() if name != "RGB-only" or not v["task"].startswith("L4-")}
            if items.keys() != expected:
                raise ValueError(f"Invalid {name} question set")
            datasets[name] = items
        elif group == "layout":
            if "Canonical" not in datasets:
                with (REPO / "docs/metadata/presentation_pairs.csv").open(encoding="utf-8-sig") as stream:
                    pairs = unique(DictReader(stream), lambda r: r["variant_id"])
                ids = {k: r["question_id"] for k, r in pairs.items()}
                variant = load(QA / "Variant_Robustness", GT, ids)[0]
                if (len(ids) != 487 or len(set(ids.values())) != 487 or variant.keys() != ids.keys()
                        or any(v["gt"] != canon_gt(pairs[k]["gt"]) or v["task"] != pairs[k]["task"]
                               for k, v in variant.items())):
                    raise ValueError("Invalid presentation mapping or reference")
                datasets["Canonical"] = variant
            datasets[name] = datasets["Canonical"]
        else:
            for label in {"Baseline", name}:
                folder = "L1/" + label.lower()
                index = REPO / "data/counterfactual/tool_assets" / folder / "gt_index.jsonl"
                datasets[label] = load(QA / "counterfactual" / folder, index)[0]
    return datasets
