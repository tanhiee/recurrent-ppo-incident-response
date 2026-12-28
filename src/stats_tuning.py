"""Does any tuned configuration beat the published recurrent baseline?

Reads the A6 job logs and compares each swept configuration against the published
baseline at the same scale. The question is deliberately one-sided: the objection
is "you never tuned it", so what matters is whether tuning HELPS, not whether the
configurations differ from each other.

Guards, because a silently-ignored flag is the failure mode that would make this
whole sweep worthless:
  * aborts if a block lacks its [optim]/[arch] announcement;
  * aborts if the log reports no baseline to compare against.

    python stats_tuning.py --logs "A6_tune_*.log" --scale 24
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

HDR = re.compile(r"^--- rppo \[([^\]]+)\] seed (\d+) N=(\d+)")
MEAN = re.compile(r"Total Reward Mean:\s*([-\d.]+)")
OPTIM = re.compile(r"\[optim\] (learning_rate|n_steps) = ([\d.e+-]+)")
ARCH = re.compile(r"\[arch\] recurrent cell = (\w+)")

# Published baselines, per-seed mean return (mean of seed means).
BASELINE = {6: 3189.4, 16: 3540.6, 24: -455.8}


def parse(paths):
    runs, cur, saw_flag = {}, None, {}
    for p in sorted(paths):
        for line in io.open(p, encoding="utf-8", errors="replace"):
            m = HDR.match(line.strip())
            if m:
                cur = (m.group(1), int(m.group(2)), int(m.group(3)))
                saw_flag.setdefault(cur, False)
                continue
            if cur and (OPTIM.search(line) or ARCH.search(line)):
                saw_flag[cur] = True
                continue
            m = MEAN.search(line)
            if m and cur:
                runs.setdefault((cur[0], cur[2]), {})[cur[1]] = float(m.group(1))
                cur = None
    return runs, saw_flag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--scale", type=int, default=24)
    a = ap.parse_args()

    paths = [q for pat in a.logs for q in glob.glob(pat)]
    if not paths:
        raise SystemExit("no logs matched %s" % a.logs)
    runs, saw = parse(paths)

    silent = [k for k, v in saw.items() if not v]
    if silent:
        raise SystemExit(
            "ABORT: %d block(s) printed no [optim]/[arch] line, so the flag was\n"
            "ignored and those runs used the config default: %s"
            % (len(silent), silent[:5]))

    base = BASELINE.get(a.scale)
    if base is None:
        raise SystemExit("no published baseline recorded for N=%d" % a.scale)

    out = {"scale": a.scale, "baseline_mean": base, "configs": {}}
    print("published baseline at N=%d: %.1f\n" % (a.scale, base))
    print("%-12s %3s %10s %10s %12s %10s"
          % ("config", "K", "mean", "SD", "vs base", "p"))
    print("-" * 62)

    rows = []
    for (label, scale), per_seed in sorted(runs.items()):
        if scale != a.scale:
            continue
        v = np.array([per_seed[s] for s in sorted(per_seed)], float)
        # One-sided: does this configuration BEAT the published baseline?
        p = (stats.wilcoxon(v - base, alternative="greater").pvalue
             if len(v) > 2 else float("nan"))
        print("%-12s %3d %10.1f %10.1f %+12.1f %10s"
              % (label, len(v), v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0,
                 v.mean() - base, "%.4f" % p if p == p else "--"))
        rows.append((label, v.mean() - base, p, len(v)))
        out["configs"][label] = {
            "n_seeds": int(len(v)), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "delta_vs_baseline": float(v.mean() - base),
            "p_beats_baseline": float(p) if p == p else None,
            "per_seed": {str(s): per_seed[s] for s in sorted(per_seed)}}

    with open(os.path.join(RES, "tuning_sweep_N%d.json" % a.scale), "w") as fh:
        json.dump(out, fh, indent=2)

    best = max(rows, key=lambda r: r[1]) if rows else None
    print("\n=== reading ===")
    if best and best[1] > 0:
        print("  Best: %s, %+.1f over the baseline (K=%d, p=%s)."
              % (best[0], best[1], best[3],
                 "%.4f" % best[2] if best[2] == best[2] else "n/a"))
        print("  Tuning helps. Confirm it at 10 seeds before claiming anything:")
        print("    MODE=confirm CONFIG=%s sbatch run_A6_tuning.sh" % best[0])
    elif rows:
        print("  No configuration beats the published baseline.")
        print("  The recurrence penalty survives the tuning we could afford, and")
        print("  the manuscript can say so instead of calling it a hypothesis.")
    print("\n[OK] results/tuning_sweep_N%d.json" % a.scale)


if __name__ == "__main__":
    main()
