"""Summarize the selected runs. The CSV files retain unrounded values."""
import csv


def report(out):
    def read(name):
        with (out / name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def number(r, key, factor=1):
        return f"{factor * float(r[key]):.4f}" if r[key] else "—"

    text = ["# Evaluation results", "",
            "Overall accuracy pools scored questions. CAA adjusts for each question's chance level.",
            "The scored count excludes missing or failed responses. Invalid answers count as incorrect.", "",
            "| Model | Condition | Scored / expected | Accuracy (%) | CAA |",
            "|---|---|---:|---:|---:|"]
    for r in read("aggregate_metrics.csv"):
        if r["scope"] == "Overall" and r["aggregation"] == "item_micro":
            text.append(f"| {r['model']} | {r['condition']} | {r['n']} / {r['n_expected']} | "
                        f"{number(r, 'accuracy', 100)} | {number(r, 'normalized')} |")
    text += ["", "## Paired differences", "",
             "Differences are B minus A in percentage points. Main and subtask tests form separate families.",
             "Holm adjustment covers the configured models in each family.", "",
             "| Model | B − A | Pairs | Difference | 95% CI | Adjusted p |",
             "|---|---|---:|---:|---|---:|"]
    for r in read("paired_comparisons.csv"):
        if r["scope"] == "Overall":
            pv = f"{float(r['p_adjusted']):.4g}" if r["p_adjusted"] else "—"
            text.append(f"| {r['model']} | {r['b']} − {r['a']} | {r['n_paired']} | "
                        f"{number(r,'delta',100)} | {number(r,'delta_low',100)} to "
                        f"{number(r,'delta_high',100)} | {pv} |")
    (out / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
