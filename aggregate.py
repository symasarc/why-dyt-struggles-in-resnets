"""Aggregate final.json files of all runs into a CSV and a markdown table.

Reads ``<out_dir>/*/final.json`` and the matching ``config.json`` written by train.py.
Runs are grouped by (dataset, norm, depth, variant, tag); each group reports the mean
and sample standard deviation over seeds plus the number of diverged/collapsed runs.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

VARIANT_DEFAULTS = {"layout": "all", "bn_frac": 0.0, "arch": "resnet", "res_scale": "none",
                    "stem_norm": "same"}
HEADER = ["dataset", "norm", "depth", "variant", "tag", "n_seeds", "n_diverged", "n_collapsed",
          "best_mean", "best_std", "last_mean", "last_std"]


def variant_label(config):
    """Compact description of non-default variant options ('-' if none)."""
    parts = [f"{k}={config[k]}" for k, default in VARIANT_DEFAULTS.items()
             if config.get(k, default) != default]
    return ",".join(parts) or "-"


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def load_groups(out_dir):
    groups = defaultdict(list)
    for final_path in sorted(Path(out_dir).glob("*/final.json")):
        config = json.loads((final_path.parent / "config.json").read_text())
        key = (config["dataset"], config["norm"], config["depth"], variant_label(config),
               config.get("tag", ""))
        groups[key].append(json.loads(final_path.read_text()))
    return groups


def summarize(groups):
    rows = []
    for key, runs in sorted(groups.items()):
        best_mean, best_std = mean_std([r["best_test_acc"] for r in runs])
        last_mean, last_std = mean_std([r["last_test_acc"] for r in runs])
        rows.append([*key, len(runs), sum(r["diverged"] for r in runs),
                     sum(r.get("collapsed", False) for r in runs), f"{best_mean:.2f}",
                     f"{best_std:.2f}", f"{last_mean:.2f}", f"{last_std:.2f}"])
    return rows


def to_markdown(rows):
    lines = ["| dataset | norm | depth | variant | tag | seeds | div | coll | best acc | last acc |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} "
                     f"| {r[8]} +- {r[9]} | {r[10]} +- {r[11]} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", default=str(Path(__file__).resolve().parent.parent / "runs"))
    parser.add_argument("--out", default="", help="output path without extension")
    args = parser.parse_args()

    rows = summarize(load_groups(args.out_dir))
    base = Path(args.out) if args.out else Path(args.out_dir) / "summary"
    with open(base.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    table = to_markdown(rows)
    base.with_suffix(".md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
