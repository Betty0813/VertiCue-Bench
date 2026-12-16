"""Summarize regional accuracy for comparable models."""
import csv
from statistics import median


def report(out):
    def read(name):
        with (out / name).open(encoding="utf-8-sig", newline="") as stream:
            return [r for r in csv.DictReader(stream) if r["scope"] == "Overall"]

    groups = [
        ("ecoregion", ["85", "6", "8"]),
        ("land_cover", ["52", "71", "41", "11", "82", "21", "90"]),
    ]
    conditions = ("Raw", "Tool", "Oracle")
    values = {}
    for field, codes in groups:
        for r in read(field + "_results.csv"):
            k = r["group_code"]
            if (k in codes and r["metric"] == "accuracy" and r["condition"] in conditions
                    and r["estimate"] and int(r["n"]) > 0):
                values.setdefault((field, k, r["condition"]), {})[r["model"]] = float(r["estimate"])
    summary = read("micro_vs_equal_land_cover.csv")
    models = set.intersection(*(set(values.get((f, k, c), {}))
                                for f, codes in groups for k in codes for c in conditions))
    table = []
    text = ["# Regional accuracy", "",
            f"Models with Raw, Tool and Oracle estimates in every group: {len(models)}.",
            "Each percentage is the median of model accuracies on scored questions within one group. See the group CSV files for coverage.", ""]
    if models:
        text += [", ".join(sorted(models)), ""]
        for f, codes in groups:
            for k in codes:
                for c in conditions:
                    acc = median(values[f, k, c][m] for m in models)
                    table.append([f, k, c, len(models), 100 * acc])
        pairs = [r for r in summary if r["model"] in models and r.get("a") == "Raw"
                 and r.get("b") == "Tool" and r["estimate"] and r["equal"]]
        if pairs:
            text.append(f"Tool exceeds Raw for {sum(float(r['estimate']) > 0 for r in pairs)} of "
                        f"{len(pairs)} paired models with equal question weights and "
                        f"{sum(float(r['equal']) > 0 for r in pairs)} with equal land-cover weights.")
    else:
        text.append("No complete three-condition comparison. Per-model results are available in the group CSV files.")
    with (out / "regional_medians.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dimension", "group_code", "condition", "models", "accuracy_pct"])
        writer.writerows(table)
    (out / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
