"""Build LaTeX and markdown tables from runs_classified.csv (written by classify_runs.py).

Cells report last-epoch test accuracy (mean +- sample std over seeds); collapsed runs are included.
Usage: python make_tables.py [--csv PATH] [--out DIR]
"""
import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

STATUSES = ("stable", "partial", "collapsed", "no_learn")
DS_NAME = {"cifar10": "C10", "cifar100": "C100", "tinyimagenet": "Tiny"}
LRS = (0.1, 0.05)
GRID = [(d, lr) for d in ("cifar10", "cifar100") for lr in LRS]
DEFAULTS = dict(layout="all", bn_frac=0.0, arch="resnet", res_scale="none", stem_norm="same",
                dyt_center="", alpha0=0.5, alpha_per_channel="False", shift="False", conv1_maxnorm=0.0, ws="False",
                dyt_center_mode="batch", grad_clip=0.0)

NOTE = (r"Cells: last-epoch test accuracy (\%), mean $\pm$ sample std over seeds, collapsed runs included. "
        r"S/P/C/N = number of runs that are stable / partial / collapsed / no\_learn. "
        r"Partial: train accuracy drops $\geq$5 points from its running maximum; "
        r"collapsed: automatic collapse/divergence criterion; "
        r"no\_learn: best test accuracy below 2$\times$ chance. "
        r"Cells in which every seed collapsed or never learned report the collapse epoch range (or 'no learning') instead of an accuracy. "
        r"$^\dagger$ single seed; $(n{=}2)$ two seeds; -- not available.")
NOTE_BOLD = r" Bold = best mean per column among cells with at least three seeds and no collapsed or non-learning seed."

MISSING = []


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("lr", "alpha0", "bn_frac", "last_test_acc", "best_test_acc", "conv1_maxnorm", "grad_clip"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def tag_for(lr, suffix=""):
    return "e100v2" + ("_lr005" if lr == 0.05 else "") + suffix


def select(rows, ds, norm, lr, suffix="", **kw):
    want = {**DEFAULTS, **kw}
    want["tag"] = tag_for(lr, suffix)
    out = []
    for r in rows:
        if r["dataset"] != ds or r["norm"] != norm or r["lr"] != lr:
            continue
        if all(r[k] == v if not isinstance(v, float) else abs(r[k] - v) < 1e-9
               for k, v in want.items()):
            out.append(r)
    return out


def stats(runs):
    v = [r["last_test_acc"] for r in runs]
    c = Counter(r["status"] for r in runs)
    ceps = []
    for r in runs:
        if r["status"] != "collapsed":
            continue
        ce = r.get("collapse_epoch", "")
        ceps.append(int(float(ce)) if ce not in ("", None) else int(float(r["epochs_done"])))
    ok = len(runs) >= 3 and not any(r["status"] in ("collapsed", "no_learn") for r in runs)
    allcol = all(r["status"] in ("collapsed", "no_learn") for r in runs)
    return dict(allcol=allcol, ok=ok, cep=(min(ceps), max(ceps)) if ceps else None, n=len(v), mean=statistics.mean(v), std=statistics.stdev(v) if len(v) > 1 else 0.0,
                spcn="/".join(str(c[s]) for s in STATUSES))


def acc_cell(st, bold=False):
    """Return (tex, md) for an accuracy cell."""
    if st is None:
        return "--", "--"
    if st["allcol"]:
        if st["cep"] is None:
            return "\\textit{no learning}", "no learning"
        lo, hi = st["cep"]
        if lo == hi:
            return f"\\textit{{collapsed (ep {lo})}}", f"collapsed (ep {lo})"
        return f"\\textit{{collapsed (ep {lo}--{hi})}}", f"collapsed (ep {lo}–{hi})"
    if st["n"] == 1:
        t, m = f"{st['mean']:.2f}$^\\dagger$", f"{st['mean']:.2f}†"
    else:
        t = f"{st['mean']:.2f} $\\pm$ {st['std']:.2f}"
        m = f"{st['mean']:.2f} ± {st['std']:.2f}"
        if st["n"] == 2:
            t += " $(n{=}2)$"
            m += " (n=2)"
    if bold:
        t, m = f"\\textbf{{{t}}}", f"**{m}**"
    return t, m


def esc(s):
    return s.replace("_", r"\_").replace("%", r"\%")


def tex_table(name, caption, label, top, sub, body, spec, notes=""):
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\columnwidth}{!}{%", rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
    lines.append(" & ".join(f"\\multicolumn{{{span}}}{{c}}{{{t}}}" if span > 1 else t
                            for t, span in top) + r" \\")
    cm, i = [], 1
    for t, span in top:
        if span > 1:
            cm.append(rf"\cmidrule(lr){{{i + 1}-{i + span}}}")
        i += span
    lines.append("".join(cm))
    if any(sub):
        lines.append(" & ".join(sub) + r" \\")
    lines.append(r"\midrule")
    for row in body:
        if row == "MID":
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(c[0] for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              r"\end{table}"]
    return "\n".join(lines) + "\n"


def md_table(title, caption, top, sub, body):
    head = []
    i = 0
    for t, span in top:
        for j in range(span):
            head.append((f"{t} {sub[i + j]}" if span > 1 else t).replace("$", "").replace("\\ ", " ").strip())
        i += span
    out = [f"### {title}", "", caption, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(c[1] for c in row) + " |" for row in body if row != "MID"]
    return "\n".join(out) + "\n"


def plain_caption(c):
    for a, b in ((r"\%", "%"), (r"$\pm$", "±"), (r"$\geq$", ">="), (r"$^\dagger$", "†"),
                 (r"$(n{=}2)$", "(n=2)"), (r"$2\times$", "2x"), (r"\_", "_"), (r"$\alpha_0$", "alpha0"), (r"\alpha_0{=}", "alpha0="), (r"\alpha", "alpha"),
                 (r"$\times$", "x"), (r"\textbf", ""), ("$", "")):
        c = c.replace(a, b)
    return c


def grid_table(rows, title, caption, label, row_defs, cols=GRID, bold=True, rowhead="Method"):
    """row_defs: list of (tex_label, md_label, fn(ds, lr) -> runs) or 'MID'."""
    best = {}
    for ci, (ds, lr) in enumerate(cols):
        ms = [st["mean"] for st in (stats(rd[2](ds, lr)) for rd in row_defs
                                    if rd != "MID" and rd[2](ds, lr)) if st["ok"]]
        best[ci] = max(ms) if ms else None
    top = [(rowhead, 1)] + [(f"{DS_NAME[ds]}, LR {lr:g}", 2) for ds, lr in cols]
    sub = [""] + ["Acc.", "S/P/C/N"] * len(cols)
    body = []
    for rd in row_defs:
        if rd == "MID":
            body.append("MID")
            continue
        row = [(rd[0], rd[1])]
        for ci, (ds, lr) in enumerate(cols):
            runs = rd[2](ds, lr)
            if not runs:
                MISSING.append(f"{title}: {rd[1]} / {DS_NAME[ds]} LR {lr:g}")
                row += [("--", "--"), ("--", "--")]
                continue
            st = stats(runs)
            b = bold and st["ok"] and best[ci] is not None and abs(st["mean"] - best[ci]) < 1e-9
            row += [acc_cell(st, b), (st["spcn"], st["spcn"])]
        body.append(row)
    cap = caption + " " + NOTE + (NOTE_BOLD if bold else "")
    spec = "l" + "rc" * len(cols)
    return tex_table(title, cap, label, top, sub, body, spec), md_table(title, plain_caption(cap), top, sub, body)


def build_all(rows):
    S = lambda ds, norm, lr, suf="", **kw: select(rows, ds, norm, lr, suf, **kw)
    out = {}

    nm = [("BN", "BN", lambda ds, lr: S(ds, "bn", lr)), ("GN", "GN", lambda ds, lr: S(ds, "gn", lr)),
          ("LN", "LN", lambda ds, lr: S(ds, "ln", lr)), ("DyT", "DyT", lambda ds, lr: S(ds, "dyt", lr)),
          ("Derf", "Derf", lambda ds, lr: S(ds, "derf", lr))]
    out["T1_norm_matrix"] = grid_table(
        rows, "T1: Normalization matrix (ResNet-20, alpha0=0.5)",
        r"Normalization layers in ResNet-20 (100 epochs, DyT/Derf $\alpha_0{=}0.5$, AMP).",
        "tab:norm_matrix", nm, rowhead="Norm")

    fp = [("DyT, AMP", "DyT, AMP", lambda ds, lr: S(ds, "dyt", lr)),
          ("DyT, FP32", "DyT, FP32", lambda ds, lr: S(ds, "dyt", lr, "_fp32")),
          ("Derf, AMP", "Derf, AMP", lambda ds, lr: S(ds, "derf", lr)),
          ("Derf, FP32", "Derf, FP32", lambda ds, lr: S(ds, "derf", lr, "_fp32"))]
    out["T2_fp32_control"] = grid_table(
        rows, "T2: FP32 control (AMP vs FP32)",
        "Mixed precision (AMP) versus full FP32 training for DyT and Derf.",
        "tab:fp32", fp, bold=False, rowhead="Config")

    fr = [("Full DyT (all)", "Full DyT (all)", lambda ds, lr: S(ds, "dyt", lr)),
          ("n1 only", "n1 only", lambda ds, lr: S(ds, "dyt", lr, layout="n1_only")),
          ("n2 only", "n2 only", lambda ds, lr: S(ds, "dyt", lr, layout="n2_only")),
          ("bn\\_frac 0.5", "bn_frac 0.5", lambda ds, lr: S(ds, "dyt", lr, bn_frac=0.5))]
    out["T3_norm_frequency"] = grid_table(
        rows, "T3: Normalization frequency (H1)",
        "DyT placed at all norm positions, only the first (n1) or second (n2) norm of each block, "
        "or with half of the norm layers kept as BN (bn\\_frac 0.5).",
        "tab:freq", fr, rowhead="Placement")

    rd = []
    for norm, nl in (("bn", "BN"), ("dyt", "DyT")):
        for kw, kl in (({}, "standard"), (dict(arch="plain"), "plain"), (dict(res_scale="rezero"), "ReZero")):
            rd.append((f"{nl} {kl}", f"{nl} {kl}",
                       lambda ds, lr, norm=norm, kw=kw: S(ds, norm, lr, **kw)))
        if norm == "bn":
            rd.append("MID")
    out["T4_residual"] = grid_table(
        rows, "T4: Residual structure (H2)",
        "Standard residual, plain (no skip connections) and ReZero variants of ResNet-20.",
        "tab:residual", rd, rowhead="Model")

    v = [("$\\alpha_0{=}0.1$", "alpha0=0.1", "_a01", {}), ("$\\alpha_0{=}0.25$", "alpha0=0.25", "_a025", {}),
         ("$\\alpha_0{=}0.5$ (ref.)", "alpha0=0.5 (ref.)", "", {}),
         ("$\\alpha_0{=}1.0$", "alpha0=1.0", "_a10", {}), ("$\\alpha_0{=}2.0$", "alpha0=2.0", "_a20", {}),
         "MID",
         ("per-channel $\\alpha$ (pc)", "per-channel alpha (pc)", "_pc", {}),
         ("shift (sh)", "shift (sh)", "_sh", {}),
         ("pc + sh", "pc + sh", "_pcsh", {}),
         ("pc + $\\alpha_0{=}1.0$", "pc + alpha0=1.0", "_pca10", {})]
    rd = []
    for x in v:
        if x == "MID":
            rd.append(x)
            continue
        rd.append((x[0], x[1], lambda ds, lr, suf=x[2]: S(ds, "dyt", lr, suf, **VARIANT_KW[suf])))
    out["T5_dyt_variants"] = grid_table(
        rows, "T5: DyT variants (H4/H5)",
        r"DyT variants: initial scale $\alpha_0$, per-channel $\alpha$ (pc), learnable shift (sh).",
        "tab:variants", rd, rowhead="Variant")

    c100 = [("cifar100", lr) for lr in LRS]
    h6 = [("Reference", "Reference", lambda ds, lr: S(ds, "dyt", lr)),
          ("Stem BN (H6a)", "Stem BN (H6a)", lambda ds, lr: S(ds, "dyt", lr, stem_norm="bn")),
          ("Stem identity (H6a)", "Stem identity (H6a)", lambda ds, lr: S(ds, "dyt", lr, stem_norm="identity")),
          ("Batch-mean centering (H6b)", "Batch-mean centering (H6b)",
           lambda ds, lr: S(ds, "dyt", lr, "_ctr", dyt_center="True")),
          (r"Stem conv weight cap, $\|W\|\leq 8$ (H6c)", "Stem conv weight cap, ‖W‖≤8 (H6c)",
           lambda ds, lr: S(ds, "dyt", lr, "_c1max8", conv1_maxnorm=8.0, dyt_center="False") if lr == 0.1 else []),
          ("Scaled weight standardization (H6d)", "Scaled weight standardization (H6d)",
           lambda ds, lr: S(ds, "dyt", lr, "_ws", ws="True", dyt_center="False") if lr == 0.1 else []),
          ("Centering + stem weight cap (H6b+H6c)", "Centering + stem weight cap (H6b+H6c)",
           lambda ds, lr: S(ds, "dyt", lr, "_ctr_c1max8", conv1_maxnorm=8.0, dyt_center="True") if lr == 0.1 else []),
          ("Centering + per-channel $\\alpha$ (H6b+H5)", "Centering + per-channel alpha (H6b+H5)",
           lambda ds, lr: S(ds, "dyt", lr, "_pc_ctr", alpha_per_channel="True", dyt_center="True") if lr == 0.1 else []),
          ("Grad clip 1.0", "Grad clip 1.0",
           lambda ds, lr: S(ds, "dyt", lr, "_gclip", grad_clip=1.0, dyt_center="False") if lr == 0.1 else []),
          ("Grad clip 5.0", "Grad clip 5.0",
           lambda ds, lr: S(ds, "dyt", lr, "_gclip5", grad_clip=5.0, dyt_center="False") if lr == 0.1 else [])]
    out["T6_stem_centering"] = grid_table(
        rows, "T6: Stem normalization and centering (H6), CIFAR-100",
        "Full DyT on CIFAR-100 with a BN or identity stem (H6a) and batch-mean centering (H6b). "
        "H6c caps the Frobenius norm of the stem conv weight after every step; "
        "H6d applies scaled weight standardization (NF-ResNet style) to all convolutions. "
        "The gradient-clipping rows clip the global gradient norm at the given threshold. "
        "Combined rows close two pathways at once; note that centering uses the batch mean (running mean at evaluation), so H6b-based variants are not batch-independent.",
        "tab:h6", h6, cols=c100, rowhead="Variant")

    out["T7_tinyimagenet"] = tiny_table(rows)
    out["T8_protocol_check"] = val_table(rows)
    out["T9_generalization"] = generalization_table(rows)
    return out


VARIANT_KW = {"": {}, "_a01": dict(alpha0=0.1), "_a025": dict(alpha0=0.25), "_a10": dict(alpha0=1.0),
              "_a20": dict(alpha0=2.0), "_pc": dict(alpha_per_channel="True"),
              "_sh": dict(shift="True"), "_pcsh": dict(alpha_per_channel="True", shift="True"),
              "_pca10": dict(alpha_per_channel="True", alpha0=1.0)}


def tiny_table(rows):
    title = "T7: Tiny-ImageNet (stride-2 stem)"
    defs = [("BN", "BN", "bn", 0.1, "", {}), ("GN", "GN", "gn", 0.1, "", {}),
            ("DyT", "DyT", "dyt", 0.05, "", {}),
            ("DyT $\\alpha_0{=}1.0$", "DyT alpha0=1.0", "dyt", 0.05, "_a10", dict(alpha0=1.0)),
            ("DyT pc", "DyT pc", "dyt", 0.1, "_pc", dict(alpha_per_channel="True")),
            ("DyT pc+ctr", "DyT pc+ctr", "dyt", 0.1, "_pc_ctr", dict(alpha_per_channel="True", dyt_center="True"))]
    top = [("Method", 1), ("LR", 1), ("Acc.", 1), ("S/P/C/N", 1)]
    sub = ["", "", "", ""]
    body = []
    for tl, ml, norm, lr, suf, kw in defs:
        runs = select(rows, "tinyimagenet", norm, lr, suf, **kw)
        if not runs:
            MISSING.append(f"{title}: {ml}")
            body.append([(tl, ml), (f"{lr:g}",) * 2, ("--", "--"), ("--", "--")])
            continue
        st = stats(runs)
        body.append([(tl, ml), (f"{lr:g}",) * 2, acc_cell(st), (st["spcn"],) * 2])
    cap = ("Tiny-ImageNet (200 classes), ResNet-20 with stride-2 stem, 100 epochs. " + NOTE)
    return (tex_table(title, cap, "tab:tiny", top, sub, body, "lccc"),
            md_table(title, plain_caption(cap), top, sub, body))


def generalization_table(rows):
    title = "T9: Generalization across datasets (LR 0.1)"
    dss = ("cifar10", "cifar100", "tinyimagenet")
    names = {"cifar10": "C10", "cifar100": "C100", "tinyimagenet": "Tiny-ImageNet"}
    defs = [("BN", "BN", "bn", "", {}), ("GN", "GN", "gn", "", {}), ("LN", "LN", "ln", "", {}),
            ("DyT", "DyT", "dyt", "", {}),
            ("DyT pc", "DyT pc", "dyt", "_pc", dict(alpha_per_channel="True")),
            ("DyT pc+ctr", "DyT pc+ctr", "dyt", "_pc_ctr", dict(alpha_per_channel="True", dyt_center="True")),
            ("DyT pc+gctr", "DyT pc+gctr", "dyt", "_pc_gctr",
             dict(alpha_per_channel="True", dyt_center="True", dyt_center_mode="group"))]
    sts ={(ml, ds): (lambda r: stats(r) if r else None)(select(rows, ds, norm, 0.1, suf, **kw))
           for _, ml, norm, suf, kw in defs for ds in dss}
    best = {}
    for ds in dss:
        ms = [st["mean"] for (m, d), st in sts.items() if d == ds and st and st["ok"]]
        best[ds] = max(ms) if ms else None
    top = [("Method", 1)] + [(names[ds], 2) for ds in dss]
    sub = [""] + ["Acc.", "S/P/C/N"] * len(dss)
    body = []
    for tl, ml, *_ in defs:
        row = [(tl, ml)]
        for ds in dss:
            st = sts[(ml, ds)]
            if st is None:
                MISSING.append(f"{title}: {ml} / {names[ds]}")
                row += [("--", "--"), ("--", "--")]
                continue
            b = st["ok"] and best[ds] is not None and abs(st["mean"] - best[ds]) < 1e-9
            row += [acc_cell(st, b), (st["spcn"],) * 2]
        body.append(row)
    cap = ("Generalization across datasets, all at LR 0.1 (ResNet-20, 100 epochs). "
           "Tiny-ImageNet uses a stride-2 stem. DyT pc uses per-channel $\\alpha$; DyT pc+ctr additionally applies "
           "batch-mean centering, which uses batch statistics (running mean at evaluation). DyT pc+gctr instead centers with "
           "per-sample group statistics (GroupNorm-style mean over 8 channel groups and space, no variance division) "
           "and is batch-independent. "
           "Last-epoch mean $\\pm$ sample std over 3 seeds, collapsed runs included. " + NOTE + NOTE_BOLD)
    return (tex_table(title, cap, "tab:generalization", top, sub, body, "l" + "rc" * len(dss)),
            md_table(title, plain_caption(cap), top, sub, body))


def val_table(rows):
    title = "T8: Protocol check (validation split, CIFAR-100, LR 0.1)"
    defs = [("BN", "BN", "bn", "_val"), ("DyT pc", "DyT pc", "dyt", "_val_pc")]
    top = [("Method", 1), ("$n$", 1), ("Test@best-val", 1), ("Last", 1), ("Best test", 1),
           ("Val-sel.\\ $-$ last", 1), ("S/P/C/N", 1)]
    sub = [""] * len(top)
    ms = lambda v: (f"{statistics.mean(v):.2f} $\\pm$ {statistics.stdev(v) if len(v) > 1 else 0:.2f}",
                    f"{statistics.mean(v):.2f} ± {statistics.stdev(v) if len(v) > 1 else 0:.2f}")
    body = []
    for tl, ml, norm, suf in defs:
        runs = [r for r in rows if r["dataset"] == "cifar100" and r["norm"] == norm
                and r["tag"] == "e100v2" + suf and r["lr"] == 0.1]
        if not runs:
            MISSING.append(f"{title}: {ml}")
            continue
        tv = [float(r["test_at_best_val"]) for r in runs]
        la = [r["last_test_acc"] for r in runs]
        be = [r["best_test_acc"] for r in runs]
        df = [a - b for a, b in zip(tv, la)]
        spcn = stats(runs)["spcn"]
        body.append([(tl, ml), (str(len(runs)),) * 2, ms(tv), ms(la), ms(be), ms(df), (spcn, spcn)])
    cap = ("Protocol check on runs with a 45k/5k train/validation split (45k training images, "
           "so not directly comparable to the 50k-image tables). Test accuracy at the best-validation "
           "epoch, last-epoch test accuracy and best test accuracy (mean $\\pm$ sample std over seeds); "
           "the difference column is the mean per-seed (validation-selected $-$ last). "
           "S/P/C/N = stable / partial / collapsed / no\\_learn run counts (rules as in the other tables). Cells in which every seed collapsed or never learned report the collapse epoch range (or 'no learning') instead of an accuracy.")
    return (tex_table(title, cap, "tab:protocol", top, sub, body, "lcccccc"),
            md_table(title, plain_caption(cap), top, sub, body))


def main():
    root = Path(__file__).resolve().parent.parent / "results"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=str(root / "runs_classified.csv"))
    p.add_argument("--out", default=str(root / "tex"))
    a = p.parse_args()
    rows = load(a.csv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Tables preview", ""]
    for name, (tex, m) in build_all(rows).items():
        (out / f"{name}.tex").write_text(tex, encoding="utf-8")
        md += [m, ""]
    (out / "tables_preview.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {len(rows)}-run tables to {out}")
    if MISSING:
        print("missing cells:", file=sys.stderr)
        for m in MISSING:
            print("  " + m, file=sys.stderr)


if __name__ == "__main__":
    main()
