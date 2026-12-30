"""Command-line variant options and run naming shared by train.py and run_matrix.py.

The run directory name encodes every non-default variant option in a fixed order,
so run_matrix.py can locate a run's files without importing torch.
"""

LAYOUTS = ("all", "n1_only", "n2_only")
ARCHS = ("resnet", "plain")
RES_SCALES = ("none", "rezero")
STEM_NORMS = ("same", "bn", "identity")


def add_variant_args(parser):
    """Register the options that change the architecture or the run identity."""
    parser.add_argument("--layout", choices=LAYOUTS, default="all")
    parser.add_argument("--bn_frac", type=float, default=0.0)
    parser.add_argument("--arch", choices=ARCHS, default="resnet")
    parser.add_argument("--res_scale", choices=RES_SCALES, default="none")
    parser.add_argument("--stem_norm", choices=STEM_NORMS, default="same")
    parser.add_argument("--tag", default="")


def run_name(dataset, norm, depth, seed, layout="all", bn_frac=0.0,
             arch="resnet", res_scale="none", stem_norm="same", tag=""):
    """Return the run directory name; default options add no suffix."""
    parts = [dataset, norm, f"d{depth}", f"s{seed}"]
    if layout != "all":
        parts.append(layout.replace("_", ""))
    if bn_frac:
        parts.append(f"bnf{bn_frac:g}")
    if arch != "resnet":
        parts.append(arch)
    if res_scale != "none":
        parts.append(res_scale)
    if stem_norm != "same":
        parts.append("stembn" if stem_norm == "bn" else "stemid")
    if tag:
        parts.append(tag)
    return "_".join(parts)
