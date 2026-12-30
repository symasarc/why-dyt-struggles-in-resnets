"""Signal-propagation analysis for ResNet-20 (DyT vs BatchNorm) on CIFAR-100.

Reads (relative to the project root):
    <run>/diag.csv, <run>/final.json, <run>/metrics.csv for the runs in LR05 and
    COLLAPSE_SET (written by train.py; the run folder is set by RUNS, default runs/ under --root);
    code/models.py (model construction) and the CIFAR-100 training set
    (data/; downloaded only with --download, otherwise standard-normal inputs are used).

Writes to figures/ (PDF and PNG):
    signal_depth_std      B1: input std per norm site, epochs 1 / 10 / last, LR 0.05 runs
    signal_depth_meanstd  B1: |input mean| / input std per norm site, same epochs
    signal_collapse_dyn   B2: collapse dynamics of the stable and collapsing DyT runs
    signal_init           C:  input std versus relative depth at initialization
and figures/signal_prop_init.csv (all numbers of part C).

Part B2 onset criteria (printed for every run in the set):
    (a) first epoch with any site sat_frac > 0.5
    (b) first epoch with max |mean|/std above twice its median over epochs 1-5
    (c) first epoch with test accuracy more than 5 points below its running best
Part C uses one batch of 256 training images (seed 0), BatchNorm in train mode,
and the sat_frac definition of DyT.sat (|tanh| > 0.95) as used by train.py.

Usage:
    python signal_prop.py [--root <project root>] [--part {init,train,all}] [--download]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from models import Block, DyT, NORM_TYPES, ResNet  # noqa: E402

RUNS = "runs"
LR05 = [
    ("BN", f"{RUNS}/cifar100_bn_d20_s0_e100v2_lr005"),
    ("GN", f"{RUNS}/cifar100_gn_d20_s0_e100v2_lr005"),
    ("LN", f"{RUNS}/cifar100_ln_d20_s0_e100v2_lr005"),
    ("DyT a0=0.1", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_lr005_a01"),
    ("DyT a0=0.25", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_lr005_a025"),
    ("DyT a0=0.5", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_lr005"),
    ("DyT a0=1.0", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_lr005_a10"),
    ("DyT pc", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_lr005_pc"),
]
COLLAPSE_SET = [
    ("DyT a0=0.5 LR0.1", f"{RUNS}/cifar100_dyt_d20_s0_e100v2"),
    ("DyT a0=1.0 LR0.1", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_a10"),
    ("DyT pc LR0.1", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_pc"),
    ("DyT stemBN LR0.1", f"{RUNS}/cifar100_dyt_d20_s0_stembn_e100v2"),
    ("DyT a0=0.5 LR0.05", f"{RUNS}/cifar100_dyt_d20_s0_e100v2_lr005"),
]
COLORS = ["#0072B2", "#009E73", "#CC79A7", "#999999", "#56B4E9", "#E69F00",
          "#D55E00", "#000000"]
STYLES = ["-", "-", "-", ":", ":", "--", "--", "-"]
CMP_COLORS = ["#D55E00", "#E69F00", "#000000", "#CC79A7", "#0072B2"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.6,
})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def fnum(s):
    return float(s) if s not in ("", None) else np.nan


def forward_order(depth=20):
    sites = ["norm"]
    for b in range(3 * ((depth - 2) // 6)):
        sites += [f"layers.{b}.n1", f"layers.{b}.n2"]
        if b % ((depth - 2) // 6) == 0 and b > 0:
            sites.append(f"layers.{b}.sc.1")
    return sites


def ratio_of(stats):
    """|mean| / std, NaN where the std is zero."""
    return abs(stats[0]) / stats[1] if stats[1] > 0 else np.nan


def load_diag(run):
    """Return {epoch: {layer: (mean, std, alpha, sat)}}."""
    d = {}
    for r in read_csv(run / "diag.csv"):
        d.setdefault(int(r["epoch"]), {})[r["layer"]] = (
            fnum(r["in_mean"]), fnum(r["in_std"]), fnum(r["alpha"]), fnum(r["sat_frac"]))
    return d


def part_b1(root, out, sites):
    diags = {}
    for label, rel in LR05:
        diags[label] = load_diag(root / rel)
    last_ep = {k: max(v) for k, v in diags.items()}
    for key, ylabel, fname, logy in (
            (1, "Input std", "signal_depth_std", True),
            (None, r"$|$input mean$|$ / input std", "signal_depth_meanstd", False)):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
        for ax, ep in zip(axes, ("1", "10", "last")):
            for (label, _), c, ls in zip(LR05, COLORS, STYLES):
                e = last_ep[label] if ep == "last" else int(ep)
                row = diags[label].get(e)
                if row is None:
                    continue
                if key == 1:
                    y = [row[s][1] for s in sites]
                else:
                    y = [ratio_of(row[s]) for s in sites]
                ax.plot(range(len(sites)), y, color=c, ls=ls, label=label)
            ax.set_title("Last epoch" if ep == "last" else f"Epoch {ep}")
            ax.set_xlabel("Norm site (forward order)")
            if logy:
                ax.set_yscale("log")
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(frameon=False, loc="best")
        fig.tight_layout()
        save(fig, out, fname)
    table = {}
    stage3 = [s for s in sites if s.startswith(("layers.6", "layers.7", "layers.8"))]
    for label, _ in LR05:
        v = lambda e: np.mean([diags[label][e][s][1] for s in stage3])
        table[label] = (v(1), v(last_ep[label]), last_ep[label])
    return table


def first_epoch(epochs, mask):
    idx = np.where(mask)[0]
    return int(epochs[idx[0]]) if len(idx) else None


def part_b2(root, out, sites):
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    titles = [r"max $|$mean$|$/std", "max sat_frac", "sites with sat_frac > 0.5", "mean alpha"]
    onsets = {}
    for (label, rel), c in zip(COLLAPSE_SET, CMP_COLORS):
        run = root / rel
        d = load_diag(run)
        final = json.loads((run / "final.json").read_text())
        ep = np.array(sorted(d))
        ratio = np.array([np.nanmax([ratio_of(d[e][s]) for s in sites if s in d[e]]) for e in ep])
        sat = np.array([[d[e][s][3] for s in sites if s in d[e]] for e in ep])
        mx = np.nanmax(sat, axis=1)
        cnt = np.nansum(sat > 0.5, axis=1)
        alpha = np.array([np.nanmean([d[e][s][2] for s in sites if s in d[e]]) for e in ep])
        for ax, y in zip(axes, (ratio, mx, cnt, alpha)):
            ax.plot(ep, y, color=c, label=label)
            if final.get("collapsed"):
                ax.axvline(final["collapse_epoch"], color=c, ls="--", lw=1.0)
        m = {int(r["epoch"]): float(r["test_acc"]) for r in read_csv(run / "metrics.csv")}
        acc = np.array([m[e] for e in ep if e in m])
        best = np.maximum.accumulate(acc)
        drop = first_epoch(ep[:len(acc)], (best - acc) > 5)
        base = np.median(ratio[ep <= 5])
        onsets[label] = dict(
            collapsed=bool(final.get("collapsed")), collapse_epoch=final.get("collapse_epoch"),
            sat=first_epoch(ep, mx > 0.5), ratio=first_epoch(ep, ratio > 2 * base), acc=drop)
    for ax, t in zip(axes, titles):
        ax.set_title(t)
        ax.set_xlabel("Epoch")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "signal_collapse_dyn")
    return onsets


def load_batch(root, download, n=256):
    try:
        import torchvision
        import torchvision.transforms as TT
        from data import STATS
        mean, std = STATS["cifar100"]
        ds = torchvision.datasets.CIFAR100(str(root / "data"), True, TT.Compose(
            [TT.ToTensor(), TT.Normalize(mean, std)]), download=download)
        perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))
        return torch.stack([ds[i][0] for i in perm[:n].tolist()]), "CIFAR-100 train"
    except Exception as exc:
        print(f"CIFAR-100 unavailable ({type(exc).__name__}); using standard-normal inputs")
        g = torch.Generator().manual_seed(0)
        return torch.randn(n, 3, 32, 32, generator=g), "standard normal"


@torch.no_grad()
def propagate(model, x):
    model.train()
    recs, res = [], []

    def norm_hook(name):
        def hook(m, inp, out):
            xi = inp[0].float()
            ps = lambda t: t.std(dim=(0, 2, 3)).mean().item()
            recs.append((name, ps(xi), ps(out.float()), m.sat(xi) if isinstance(m, DyT) else np.nan))
        return hook

    def block_hook(name):
        def hook(m, inp, out):
            res.append((name, out.std(dim=(0, 2, 3)).mean().item()))
        return hook

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, NORM_TYPES):
            hooks.append(m.register_forward_hook(norm_hook(name)))
        elif isinstance(m, Block):
            hooks.append(m.register_forward_hook(block_hook(name)))
    model(x)
    for h in hooks:
        h.remove()
    return recs, res


def part_c(root, out, download):
    x, src = load_batch(root, download)
    print(f"Part C input: {src}")
    configs = [("BN", dict(norm="bn"))]
    configs += [(f"DyT a0={a}", dict(norm="dyt", alpha0=a)) for a in (0.1, 0.25, 0.5, 1.0)]
    configs.append(("DyT pc", dict(norm="dyt", alpha0=0.5, alpha_per_channel=True)))
    rows, summary = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, depth in zip(axes, (20, 32, 56)):
        for (label, kw), c in zip(configs, ["#0072B2", "#56B4E9", "#009E73", "#E69F00",
                                             "#D55E00", "#000000"]):
            torch.manual_seed(0)
            model = ResNet(depth, 100, **kw)
            recs, res = propagate(model, x)
            n = len(recs)
            for i, (name, si, so, sat) in enumerate(recs):
                rows.append([depth, label, "norm_site", i, name, i / (n - 1), si, so, sat])
            for i, (name, s) in enumerate(res):
                rows.append([depth, label, "block_out", i, name, (i + 1) / len(res), s, "", ""])
            ax.plot([i / (n - 1) for i in range(n)], [r[1] for r in recs], color=c, label=label)
            summary[(depth, label)] = (res[-1][1], recs[-1][1], recs[-1][3])
        ax.set_yscale("log")
        ax.set_title(f"ResNet-{depth}")
        ax.set_xlabel("Relative depth (norm site index)")
    axes[0].set_ylabel("Input std at init")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "signal_init")
    with open(out / "signal_prop_init.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "norm", "kind", "index", "module", "rel_depth",
                    "in_std_or_out_std", "out_std", "sat_frac"])
        w.writerows(rows)
    return summary, src


def run_train(root, out):
    sites = forward_order(20)

    print("\nB1: stage-3 (layers 6-8) mean input std")
    for k, (a, b, le) in part_b1(root, out, sites).items():
        print(f"  {k:12s} ep1 {a:9.4f}  last(ep{le}) {b:9.4f}")

    print("\nB2: onset epochs")
    for k, o in part_b2(root, out, sites).items():
        print(f"  {k:18s} collapsed={o['collapsed']} collapse_ep={o['collapse_epoch']} "
              f"sat>0.5: {o['sat']}  ratio>2x: {o['ratio']}  acc drop: {o['acc']}")


def run_init(root, out, download):
    print("\nC: last-block residual std / last-site input std / last-site sat")
    summary, src = part_c(root, out, download)
    for (d, k), (r, s, sat) in summary.items():
        print(f"  d{d:<3d} {k:12s} res {r:10.4f}  last-in {s:10.4f}  sat {sat:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent.parent))
    ap.add_argument("--part", choices=("init", "train", "all"), default="all",
                    help="init: initialization figure; train: training-dynamics figures")
    ap.add_argument("--download", action="store_true", help="download CIFAR-100 if absent")
    args = ap.parse_args()
    root = Path(args.root)
    runs = {rel for _, rel in LR05 + COLLAPSE_SET}
    missing = [rel for rel in runs if not (root / rel / "diag.csv").exists()]
    skipped = (f"{len(missing)} of {len(runs)} required runs have no diag.csv "
               f"under {root / RUNS}")
    if args.part == "train" and missing:
        sys.exit(f"error: cannot plot the training-dynamics figures: {skipped}")
    out = root / "figures"
    out.mkdir(exist_ok=True)

    if args.part != "train":
        run_init(root, out, args.download)
    if args.part == "init":
        return
    if missing:
        print(f"\nSkipped the training-dynamics figures: {skipped}")
        return
    run_train(root, out)


if __name__ == "__main__":
    main()
