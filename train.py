"""Train one experiment run and write its logs.

Pipeline: data.py (loaders) + models.py (ResNet with the selected normalization) ->
SGD with linear warmup and cosine decay -> files under ``<out_dir>/<run name>/``.
Launched directly or by run_matrix.py. A run resumes from ``ckpt.pt`` if present and
is skipped if ``final.json`` exists.
"""
import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import DEFAULT_ROOT, get_data
from models import NORM_TYPES, DerF, DyT, ResNet
from naming import add_variant_args, run_name

METRIC_COLS = ["epoch", "lr", "train_loss", "train_acc", "test_loss", "test_acc",
               "epoch_time", "grad_norm", "clip_frac"]
DIAG_COLS = ["epoch", "layer", "in_mean", "in_std", "alpha", "sat_frac"]
WNORM_COLS = ["epoch", "conv1", "conv_mean", "conv_max", "conv_max_name", "fc"]
IO_ATTEMPTS = 3


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="cifar10",
                   choices=["cifar10", "cifar100", "svhn", "tinyimagenet"])
    p.add_argument("--norm", default="bn", choices=["bn", "gn", "ln", "dyt", "derf", "none"])
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--wd_all", action="store_true",
                   help="apply weight decay to every parameter (default: only ndim > 1)")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--val_size", type=int, default=0,
                   help="hold out this many training images for validation (0 = off)")
    p.add_argument("--val_seed", type=int, default=0,
                   help="seed of the validation split (independent of --seed)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--alpha0", type=float, default=0.5)
    p.add_argument("--alpha_per_channel", action="store_true")
    p.add_argument("--shift", action="store_true")
    p.add_argument("--dyt_center", action="store_true",
                   help="DyT subtracts the per-channel batch mean before tanh")
    p.add_argument("--dyt_center_mode", choices=["batch", "group"], default="batch",
                   help="centering statistic: batch mean (running mean at eval) or per-sample group mean")
    p.add_argument("--conv1_maxnorm", type=float, default=0.0,
                   help="cap the Frobenius norm of the stem conv weight after each step (0 = off)")
    p.add_argument("--grad_clip", type=float, default=0.0,
                   help="clip global grad norm to this value after AMP unscale; 0 = off")
    p.add_argument("--ws", action="store_true",
                   help="Weight Standardization on all conv layers")
    p.add_argument("--stem_stride", type=int, choices=[1, 2], default=None)
    p.add_argument("--collapse_patience", type=int, default=3)
    p.add_argument("--stop_after", type=int, default=0,
                   help="exit after this epoch without writing final.json (testing)")
    p.add_argument("--no_amp", action="store_true",
                   help="disable mixed precision; train and evaluate in full FP32")
    p.add_argument("--gpu_data", action="store_true", default=None)
    p.add_argument("--no_gpu_data", dest="gpu_data", action="store_false")
    p.add_argument("--debug_fail_epoch", type=int, default=0,
                   help="testing: raise once at the start of this epoch")
    p.add_argument("--debug_stall_epoch", type=int, default=0,
                   help="testing: hang once at the start of this epoch")
    add_variant_args(p)
    p.add_argument("--data_root", default=str(DEFAULT_ROOT))
    p.add_argument("--out_dir", default=str(Path(__file__).resolve().parent.parent / "runs"))
    return p


def retry_io(fn, *args, what="write"):
    """Call ``fn`` up to IO_ATTEMPTS times with short backoff; never raise.

    Network drives (Colab/Drive) fail transiently; losing a log line is preferable
    to killing a long run.
    """
    for attempt in range(IO_ATTEMPTS):
        try:
            fn(*args)
            return True
        except (OSError, RuntimeError) as err:
            print(f"warning: {what} failed ({err}), attempt {attempt + 1}/{IO_ATTEMPTS}",
                  flush=True)
            time.sleep(2 ** attempt)
    print(f"warning: giving up on {what}", flush=True)
    return False


def _append_csv(path, header, rows):
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(header)
        writer.writerows(rows)


def write_csv(path, header, rows):
    retry_io(_append_csv, path, header, rows, what=path.name)


def trim_csv(path, last_epoch):
    """Drop rows after ``last_epoch`` so a resumed run does not duplicate epochs."""
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    keep = [lines[0]] + [ln for ln in lines[1:] if int(ln.split(",")[0]) <= last_epoch]
    path.write_text("\n".join(keep) + "\n")


def _save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_atomic(obj, path):
    """Write via a temporary file so a crash never leaves a truncated checkpoint."""
    return retry_io(_save_atomic, obj, path, what=path.name)


@torch.no_grad()
def diagnostics(model, batch, epoch, path):
    """Log input statistics and DyT/DerF saturation of every norm site (eval, no grad)."""
    model.eval()
    rows, hooks = [], []

    def make_hook(name):
        def hook(module, inputs, output):
            x = inputs[0].float()
            alpha = sat = ""
            if isinstance(module, (DyT, DerF)):
                alpha = module.alpha.mean().item()
                sat = module.sat(x)
            std = x.std(dim=(0, 2, 3) if x.dim() == 4 else 0).mean().item()
            rows.append([epoch, name, x.mean().item(), std, alpha, sat])
        return hook

    for name, module in model.named_modules():
        if isinstance(module, NORM_TYPES):
            hooks.append(module.register_forward_hook(make_hook(name)))
    model(batch)
    for h in hooks:
        h.remove()
    write_csv(path, DIAG_COLS, rows)


@torch.no_grad()
def weight_norms(model, epoch):
    """Return one wnorm.csv row: Frobenius norms of the stem conv, all 4-D convs and the fc."""
    sd = model.state_dict()
    conv = {k: v for k, v in sd.items() if v.ndim == 4}
    names = list(conv)
    norms = torch.stack([v.float().norm() for v in conv.values()])
    fc = sd["fc.weight"].float().norm()
    vals = torch.cat([norms, fc.view(1)]).tolist()
    conv_vals = vals[:-1]
    top = max(range(len(names)), key=conv_vals.__getitem__)
    return [epoch, vals[names.index("conv.weight")], sum(conv_vals) / len(conv_vals),
            conv_vals[top], names[top], vals[-1]]


def make_lr_fn(base_lr, warmup_steps, total_steps):
    """Linear warmup for one epoch, then cosine decay, as a function of the step."""
    def lr_at(step):
        if step < warmup_steps:
            return base_lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * base_lr * (1 + math.cos(math.pi * progress))
    return lr_at


def build_optimizer(model, args):
    """SGD with Nesterov momentum; 1-D parameters (norm, alpha, biases) skip weight decay.

    Decaying DyT alpha/gamma/beta drives them to zero over long schedules, which
    disables the layer, so they are excluded unless --wd_all is given.
    """
    params = list(model.parameters())
    if args.wd_all:
        groups = [{"params": params}]
    else:
        groups = [{"params": [p for p in params if p.ndim > 1]},
                  {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}]
    opt = torch.optim.SGD(groups, lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.wd)
    return opt, params


def train_epoch(model, loader, opt, scaler, params, lr_at, step, device, conv1_maxnorm=0.0,
                grad_clip=0.0):
    """Run one epoch; return (mean loss, accuracy %, mean finite pre-clip grad norm,
    fraction of finite steps clipped, new step)."""
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    grad_sum = torch.zeros((), device=device)
    grad_count = torch.zeros((), device=device)
    clip_count = torch.zeros((), device=device)
    seen = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        step += 1
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            out = model(x)
            loss = F.cross_entropy(out, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(params, grad_clip if grad_clip > 0 else float("inf"))
        finite = torch.isfinite(grad).float()
        grad_sum += torch.nan_to_num(grad, 0.0, 0.0, 0.0) * finite
        grad_count += finite
        if grad_clip > 0:
            clip_count += finite * (grad > grad_clip).float()
        scaler.step(opt)
        scaler.update()
        if conv1_maxnorm > 0:
            with torch.no_grad():
                w = model.conv.weight
                w.mul_(torch.clamp(conv1_maxnorm / w.norm().clamp(min=1e-12), max=1.0))
        loss_sum += loss.detach() * len(y)
        correct += (out.argmax(1) == y).sum()
        seen += len(y)
    mean_grad = (grad_sum / grad_count.clamp(min=1)).item()
    clip_frac = (clip_count / grad_count.clamp(min=1)).item()
    return loss_sum.item() / seen, 100 * correct.item() / seen, mean_grad, clip_frac, step


@torch.no_grad()
def evaluate(model, loader, device, amp=True):
    """Return (mean loss, accuracy %) on ``loader``."""
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += F.cross_entropy(out.float(), y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
    return loss_sum / seen, 100 * correct / seen


def inject_fault(args, run_dir, epoch):
    """Testing hooks for run_matrix.py recovery; each fires once per run directory."""
    for target, action in ((args.debug_fail_epoch, "fail"), (args.debug_stall_epoch, "stall")):
        marker = run_dir / f".debug_{action}"
        if target == epoch and not marker.exists():
            marker.touch()
            if action == "fail":
                raise RuntimeError("injected failure")
            time.sleep(3600)


def collect_checkpoint(model, opt, scaler, state, loader):
    return {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
            "state": dict(state), "py_rng": random.getstate(), "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "loader_rng": loader.generator.get_state()}


def restore_checkpoint(ckpt, model, opt, scaler, loader):
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["opt"])
    if scaler.is_enabled() and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    random.setstate(ckpt["py_rng"])
    np.random.set_state(ckpt["np_rng"])
    torch.set_rng_state(ckpt["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
    loader.generator.set_state(ckpt["loader_rng"].cpu())
    return dict(ckpt["state"])


def write_text(path, text):
    retry_io(path.write_text, text, what=path.name)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.dyt_center_mode == "group" and not args.dyt_center:
        parser.error("--dyt_center_mode group requires --dyt_center")
    if args.stem_stride is None:
        args.stem_stride = 2 if args.dataset == "tinyimagenet" else 1
    if args.gpu_data is None:
        args.gpu_data = args.dataset != "tinyimagenet"
    assert not (args.gpu_data and args.dataset == "tinyimagenet"), "use --no_gpu_data"
    name = run_name(args.dataset, args.norm, args.depth, args.seed, args.layout, args.bn_frac,
                    args.arch, args.res_scale, args.stem_norm, args.tag)
    run = Path(args.out_dir) / name
    if (run / "final.json").exists():
        print(f"skip {name}")
        return
    run.mkdir(parents=True, exist_ok=True)

    ckpt_path = run / "ckpt.pt"
    ckpt = None
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for csv_name in ("metrics.csv", "diag.csv", "wnorm.csv"):
        if ckpt is None:
            (run / csv_name).unlink(missing_ok=True)
        else:
            trim_csv(run / csv_name, ckpt["state"]["epoch"])

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    # Held-out validation split: built from --val_seed only, identical for every training seed.
    data = get_data(args.dataset, args.data_root, args.bs, args.subset, args.workers,
                    args.seed, args.gpu_data, args.val_size, args.val_seed)
    train_loader, test_loader, num_classes, diag_batch = data[:4]
    val_loader = data[4] if args.val_size else None
    metric_cols = METRIC_COLS + (["val_loss", "val_acc"] if val_loader else [])
    diag_batch = diag_batch.to(device)

    model = ResNet(args.depth, num_classes, args.norm, args.stem_stride, args.layout,
                   args.bn_frac, args.arch, args.res_scale, args.stem_norm, groups=args.groups,
                   alpha0=args.alpha0, alpha_per_channel=args.alpha_per_channel,
                   shift=args.shift, center=args.dyt_center,
                   center_mode=args.dyt_center_mode, ws=args.ws).to(device)
    if args.conv1_maxnorm > 0:
        init_norm = model.conv.weight.norm().item()
        print(f"stem conv init norm {init_norm:.4f}, cap {args.conv1_maxnorm}", flush=True)
        if init_norm > args.conv1_maxnorm:
            print("warning: initial stem conv norm exceeds the cap", flush=True)
    config = dict(vars(args), norm_sites=model.norm_kinds)
    write_text(run / "config.json", json.dumps(config, indent=2))

    opt, params = build_optimizer(model, args)
    steps_per_epoch = len(train_loader)
    lr_at = make_lr_fn(args.lr, steps_per_epoch, args.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=not args.no_amp)
    state = {"epoch": 0, "step": 0, "best": 0.0, "last": 0.0, "low": 0, "elapsed": 0.0}
    if ckpt is not None:
        state = restore_checkpoint(ckpt, model, opt, scaler, train_loader)
        print(f"resume {name} from epoch {state['epoch']}", flush=True)
    if ckpt is None:
        write_csv(run / "wnorm.csv", WNORM_COLS, [weight_norms(model, 0)])
    if val_loader:
        state.setdefault("best_val", -1.0)
        state.setdefault("best_val_epoch", 0)
        state.setdefault("test_at_best_val", 0.0)
    start_time = time.time() - state["elapsed"]
    chance = 1.5 * 100 / num_classes
    diverged, collapse_epoch = False, None

    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        inject_fault(args, run, epoch)
        t0 = time.time()
        train_loss, train_acc, grad, clip_frac, state["step"] = train_epoch(
            model, train_loader, opt, scaler, params, lr_at, state["step"], device,
            args.conv1_maxnorm, args.grad_clip)
        test_loss, test_acc = evaluate(model, test_loader, device, amp=not args.no_amp)
        state.update(epoch=epoch, last=test_acc, best=max(state["best"], test_acc))
        row = [epoch, opt.param_groups[0]["lr"], train_loss, train_acc, test_loss, test_acc,
               time.time() - t0, grad, clip_frac]
        if val_loader:
            val_loss, val_acc = evaluate(model, val_loader, device, amp=not args.no_amp)
            row += [val_loss, val_acc]
            if val_acc > state["best_val"]:
                state.update(best_val=val_acc, best_val_epoch=epoch, test_at_best_val=test_acc)
        write_csv(run / "metrics.csv", metric_cols, [row])
        print([round(v, 4) if isinstance(v, float) else v for v in row], flush=True)
        if not math.isfinite(train_loss) or not math.isfinite(test_loss):
            diverged = True
            print("nan/inf, stopping")
            break
        write_csv(run / "wnorm.csv", WNORM_COLS, [weight_norms(model, epoch)])
        diagnostics(model, diag_batch, epoch, run / "diag.csv")
        state["low"] = state["low"] + 1 if epoch >= 5 and train_acc <= chance else 0
        if state["low"] >= args.collapse_patience:
            collapse_epoch = epoch - state["low"] + 1
            print(f"collapse since epoch {collapse_epoch}, stopping")
            break
        state["elapsed"] = time.time() - start_time
        save_atomic(collect_checkpoint(model, opt, scaler, state, train_loader), ckpt_path)
        if args.stop_after and epoch >= args.stop_after:
            print(f"stop_after {epoch}")
            return

    save_atomic(model.state_dict(), run / "model_final.pt")
    final = {"best_test_acc": state["best"], "last_test_acc": state["last"],
             "total_time": time.time() - start_time, "epochs_done": state["epoch"],
             "diverged": diverged, "collapsed": collapse_epoch is not None,
             "collapse_epoch": collapse_epoch}
    if val_loader:
        final.update(best_val_acc=state["best_val"], best_val_epoch=state["best_val_epoch"],
                     test_at_best_val=state["test_at_best_val"], val_size=args.val_size)
    write_text(run / "final.json", json.dumps(final, indent=2))
    ckpt_path.unlink(missing_ok=True)
    print(f"{name} last={state['last']:.2f} best={state['best']:.2f}")


if __name__ == "__main__":
    main()
