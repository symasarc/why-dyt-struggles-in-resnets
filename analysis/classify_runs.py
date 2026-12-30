"""Classify finished runs with one stability rule and report last-epoch accuracy.

Status (mutually exclusive, in priority order): no_learn, collapsed, partial, stable.
'partial' means train accuracy fell by at least --drop_thr points from its running maximum.
Runs are discovered recursively; if a run name occurs in several roots, the last root wins.
"""
import argparse
import csv
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path


NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "tinyimagenet": 200}
STATUSES = ("stable", "partial", "collapsed", "no_learn")
KEY_FIELDS = ["dataset", "norm", "depth", "epochs", "bs", "lr", "wd", "wd_all", "groups", "alpha0",
              "alpha_per_channel", "shift", "stem_stride", "layout", "bn_frac", "arch",
              "res_scale", "stem_norm", "dyt_center", "subset", "tag", "conv1_maxnorm", "ws",
              "dyt_center_mode", "grad_clip"]
DEFAULTS = {"layout": "all", "bn_frac": 0.0, "arch": "resnet", "res_scale": "none",
            "stem_norm": "same", "tag": "", "conv1_maxnorm": 0.0, "ws": False,
            "dyt_center_mode": "batch", "grad_clip": 0.0}
SENSITIVITY = (3, 5, 8, 10)


def find_runs(root):
    for dirpath, dirnames, files in os.walk(root):
        if {"final.json", "metrics.csv", "config.json"} <= set(files):
            yield Path(dirpath)
        dirnames.sort()


def read_train_acc(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(float(r["epoch"])) for r in rows], [float(r["train_acc"]) for r in rows]


def max_drop(epochs, acc):
    peak, best, best_ep, best_peak = float("-inf"), 0.0, None, None
    for ep, a in zip(epochs, acc):
        peak = max(peak, a)
        if peak - a > best:
            best, best_ep, best_peak = peak - a, ep, peak
    return best, best_ep, best_peak


def classify(rec, drop_thr, no_learn_acc):
    if rec["best_test_acc"] < no_learn_acc:
        return "no_learn"
    if rec["collapsed"] or rec["diverged"]:
        return "collapsed"
    return "partial" if rec["max_train_drop"] >= drop_thr else "stable"


def load_run(path, root):
    cfg = json.loads((path / "config.json").read_text())
    fin = json.loads((path / "final.json").read_text())
    epochs, acc = read_train_acc(path / "metrics.csv")
    drop, drop_ep, peak = max_drop(epochs, acc) if acc else (0.0, None, None)
    rec = {"root": str(root), "run": path.name}
    for k in KEY_FIELDS:
        rec[k] = cfg.get(k, DEFAULTS.get(k, ""))
    rec["seed"] = cfg.get("seed", "")
    rec.update(
        max_train_drop=round(drop, 3), drop_epoch=drop_ep,
        best_test_acc=fin["best_test_acc"], last_test_acc=fin["last_test_acc"],
        best_minus_last=round(fin["best_test_acc"] - fin["last_test_acc"], 3),
        epochs_done=fin.get("epochs_done"), collapse_epoch=fin.get("collapse_epoch"),
        collapsed=bool(fin.get("collapsed")), diverged=bool(fin.get("diverged")),
        best_val_acc=fin.get("best_val_acc", ""), test_at_best_val=fin.get("test_at_best_val", ""),
        peak_train_acc=peak, final_train_acc=acc[-1] if acc else None)
    return rec


def mean_std(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def summarize(recs):
    groups = defaultdict(list)
    for r in recs:
        groups[tuple(r[k] for k in KEY_FIELDS)].append(r)
    rows = []
    for key, rs in groups.items():
        rs.sort(key=lambda r: r["seed"])
        lm, ls = mean_std([r["last_test_acc"] for r in rs])
        bm, _ = mean_std([r["best_test_acc"] for r in rs])
        counts = Counter(r["status"] for r in rs)
        row = dict(zip(KEY_FIELDS, key))
        row.update(n=len(rs), last_mean=round(lm, 2), last_std=round(ls, 2), best_mean=round(bm, 2),
                   best_minus_last=round(statistics.mean(r["best_minus_last"] for r in rs), 2),
                   s_p_c_n="/".join(str(counts[s]) for s in STATUSES),
                   last_accs=" ".join(f"{r['last_test_acc']:.2f}" for r in rs))
        rows.append(row)
    rows.sort(key=lambda r: (r["dataset"], r["norm"], str(r["tag"]), str(r["depth"]), str(r["lr"])))
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_md(path, rows):
    cols = ["dataset", "norm", "depth", "lr", "tag", "layout", "arch", "res_scale", "n",
            "last_mean", "last_std", "best_mean", "best_minus_last", "s_p_c_n", "last_accs"]
    heads = {"s_p_c_n": "stable/partial/collapsed/no_learn", "last_mean": "last mean",
             "last_std": "last std", "best_mean": "best mean", "best_minus_last": "best-last",
             "last_accs": "per-seed last"}
    lines = ["| " + " | ".join(heads.get(c, c) for c in cols) + " |",
             "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    default_out = Path(__file__).resolve().parent.parent / "results"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", nargs="+", required=True, help="run directories in priority order; the last one wins")
    p.add_argument("--out", default=str(default_out))
    p.add_argument("--drop_thr", type=float, default=5.0)
    p.add_argument("--no_learn_acc", type=float, default=None,
                   help="absolute accuracy (%%); default is 2x chance")
    a = p.parse_args()

    by_name, dup_warn = {}, []
    for root in a.roots:
        if not Path(root).is_dir():
            print(f"warning: missing root {root}")
            continue
        for path in find_runs(root):
            try:
                rec = load_run(path, root)
            except (OSError, KeyError, ValueError) as e:
                print(f"warning: skipped {path}: {e}")
                continue
            old = by_name.get(path.name)
            if old and abs(old["last_test_acc"] - rec["last_test_acc"]) > 0.05:
                dup_warn.append((path.name, old["root"], old["last_test_acc"],
                                 rec["root"], rec["last_test_acc"]))
            by_name[path.name] = rec
    recs = list(by_name.values())

    def thr_acc(r):
        return a.no_learn_acc if a.no_learn_acc is not None else 2 * 100 / NUM_CLASSES[r["dataset"]]

    def status_at(r, thr):
        return classify({**r}, thr, thr_acc(r))

    for r in recs:
        r["status"] = status_at(r, a.drop_thr)
        if r["status"] == "partial":
            r["recovered"] = r["final_train_acc"] >= r["peak_train_acc"] - a.drop_thr
        else:
            r["recovered"] = ""
    recs.sort(key=lambda r: (r["dataset"], r["norm"], str(r["tag"]), r["run"]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs_classified.csv", recs)
    rows = summarize(recs)
    write_csv(out / "summary.csv", rows)
    write_md(out / "summary.md", rows)

    print(f"total runs: {len(recs)}")
    c = Counter(r["status"] for r in recs)
    print("status counts: " + ", ".join(f"{s}={c[s]}" for s in STATUSES))
    print(f"\nsensitivity (reference drop_thr={a.drop_thr:g}):")
    print("thr | stable partial collapsed no_learn | changed vs ref")
    for thr in SENSITIVITY:
        cs = Counter(status_at(r, thr) for r in recs)
        ch = sum(status_at(r, thr) != r["status"] for r in recs)
        print(f"{thr:>3} | " + " ".join(f"{cs[s]:>8}" for s in STATUSES) + f" | {ch}")
    print("\nmax_train_drop distribution (min / median / max):")
    for label, sel in (("stable", lambda r: r["status"] == "stable"),
                       ("non-stable", lambda r: r["status"] != "stable"),
                       ("partial", lambda r: r["status"] == "partial")):
        v = [r["max_train_drop"] for r in recs if sel(r)]
        if v:
            print(f"{label:>10} (n={len(v)}): {min(v):.2f} / {statistics.median(v):.2f} / {max(v):.2f}")
    print("\npartial runs:")
    for r in recs:
        if r["status"] == "partial":
            print(f"{r['run']} drop={r['max_train_drop']:.2f} epoch={r['drop_epoch']} "
                  f"recovered={r['recovered']}")
    print("\nduplicates with |last acc diff| > 0.05 (earlier root -> winning root):")
    for n, r0, v0, r1, v1 in dup_warn:
        print(f"{n}: {r0} {v0} -> {r1} {v1}")


if __name__ == "__main__":
    main()
