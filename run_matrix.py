"""Run a dataset x norm x seed matrix of train.py runs with recovery.

Launches train.py as subprocesses (optionally several at once on one GPU), writes each
run's output to ``<run dir>/log.txt`` and prints only start/finish/summary lines.
A run that exits with an error or stops making progress is restarted; train.py resumes
from its checkpoint. Collapsed and diverged runs are valid results and are not retried.
Arguments not recognized here are forwarded to train.py. See naming.py for run names
and aggregate.py for collecting the results.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from naming import add_variant_args, run_name

POLL_SECONDS = 2
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "runs"


class Job:
    def __init__(self, name, cmd, run_dir):
        self.name, self.cmd, self.run_dir = name, cmd, run_dir
        self.attempts = 0
        self.proc = self.log = None
        self.started = 0.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+", default=["cifar10"])
    parser.add_argument("--norms", nargs="+", default=["bn", "dyt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--stall_minutes", type=float, default=15.0)
    parser.add_argument("--max_retries", type=int, default=2)
    args, extra = parser.parse_known_args()

    forwarded = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    forwarded.add_argument("--depth", type=int, default=20)
    forwarded.add_argument("--out_dir", default=str(DEFAULT_OUT))
    add_variant_args(forwarded)
    opts, _ = forwarded.parse_known_args(extra)
    return args, extra, opts


def build_jobs(args, extra, opts):
    jobs = []
    for seed in args.seeds:
        for dataset in args.datasets:
            for norm in args.norms:
                name = run_name(dataset, norm, opts.depth, seed, opts.layout, opts.bn_frac,
                                opts.arch, opts.res_scale, opts.stem_norm, opts.tag)
                cmd = [sys.executable, str(TRAIN_SCRIPT), "--dataset", dataset, "--norm", norm,
                       "--seed", str(seed)] + extra
                jobs.append(Job(name, cmd, Path(opts.out_dir) / name))
    return jobs


def kill_tree(proc):
    """Kill the process and its DataLoader workers."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    proc.wait()


def last_progress(job):
    """Most recent sign of life: process start, metrics.csv or ckpt.pt update."""
    times = [job.started]
    for name in ("metrics.csv", "ckpt.pt"):
        path = job.run_dir / name
        if path.exists():
            times.append(path.stat().st_mtime)
    return max(times)


def read_final(job):
    path = job.run_dir / "final.json"
    return json.loads(path.read_text()) if path.exists() else None


def describe(job, final, status):
    if final is None:
        return f"{job.name} {status}"
    return (f"{job.name} {status} best={final['best_test_acc']:.2f} "
            f"last={final['last_test_acc']:.2f} time={final['total_time']:.0f}s")


def status_of(final, rc):
    if final is None:
        return "failed" if rc else "incomplete"
    if final.get("collapsed"):
        return "collapsed"
    return "diverged" if final.get("diverged") else "done"


def launch(job):
    job.run_dir.mkdir(parents=True, exist_ok=True)
    job.log = open(job.run_dir / "log.txt", "a")
    job.proc = subprocess.Popen(job.cmd, stdout=job.log, stderr=subprocess.STDOUT)
    job.started = time.time()
    print(f"start {job.name} (attempt {job.attempts + 1})", flush=True)


def main():
    args, extra, opts = parse_args()
    pending, running, summary = deque(build_jobs(args, extra, opts)), [], []
    stall_seconds = args.stall_minutes * 60
    while pending or running:
        while pending and len(running) < args.parallel:
            job = pending.popleft()
            final = read_final(job)
            if final is not None:
                summary.append(describe(job, final, "skipped-" + status_of(final, 0)))
                print(summary[-1], flush=True)
                continue
            launch(job)
            running.append(job)
        time.sleep(POLL_SECONDS)
        for job in list(running):
            rc = job.proc.poll()
            if rc is None:
                if time.time() - last_progress(job) < stall_seconds:
                    continue
                print(f"stalled {job.name}: no progress for {args.stall_minutes:g} min, killing",
                      flush=True)
                kill_tree(job.proc)
                rc = -1
            job.log.close()
            running.remove(job)
            final = read_final(job)
            if final is None and rc != 0 and job.attempts < args.max_retries:
                job.attempts += 1
                print(f"retry {job.name} after rc={rc} ({job.attempts}/{args.max_retries})",
                      flush=True)
                pending.appendleft(job)
                continue
            summary.append(describe(job, final, status_of(final, rc)))
            print(summary[-1], flush=True)
    print("summary:", *summary, sep="\n  ", flush=True)


if __name__ == "__main__":
    main()
