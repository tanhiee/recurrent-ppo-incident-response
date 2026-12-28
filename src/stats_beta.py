"""Analysis for A4: does memory pay once the alert certificate is broken?

Run after run_A4_beta_retrain.sh. Parses the per-seed evaluation blocks written by
`run.py evaluate` in the A4 job logs, applies the SAME seed-level test the paper uses
elsewhere (one mean per seed, paired one-sided Wilcoxon), and writes
results/beta_retrain.json.

Why beta matters: with beta = INVESTIGATE_FN_RATE > 0 an investigated compromised
host reads clean with probability beta, so one reading no longer settles the question
and the agent must integrate repeated investigations. This is the regime where POMDP
theory predicts recurrence should win. The nominal environment is not that regime.

    python stats_beta.py --logs ../../../A4_beta_s*.log
    python stats_beta.py --logs "/path/to/A4_beta_s*.log" --beta 0.4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

# `run.py evaluate` prints:  [OVERALL RESULTS] agent=rppo seeds=1 episodes_per_seed=50
#                            Total Reward Mean: 2386.21
HDR = re.compile(r"\[OVERALL RESULTS\]\s+agent=(\w+)")
MEAN = re.compile(r"Total Reward Mean:\s*([-\d.]+)")
SEED = re.compile(r"A4 beta retrain\s+seed=(\d+)\s+beta=([\d.]+)")
OPTIM = re.compile(r"\[optim\] learning_rate = ([\d.e+-]+)")
SENSOR = re.compile(r"\[sensor\] INVESTIGATE_FN_RATE = ([\d.]+)")


def parse(paths, beta):
    per = {}
    saw_sensor = 0
    for p in sorted(paths):
        seed, cur = None, None
        for line in open(p, encoding="utf-8", errors="replace"):
            m = SEED.search(line)
            if m:
                seed = int(m.group(1))
            if SENSOR.search(line):
                saw_sensor += 1
            m = HDR.search(line)
            if m:
                cur = m.group(1)
                continue
            m = MEAN.search(line)
            if m and cur is not None and seed is not None:
                per.setdefault(cur, {})[seed] = float(m.group(1))
                cur = None
    return per, saw_sensor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--beta", type=float, default=0.4)
    a = ap.parse_args()

    paths = [q for pat in a.logs for q in glob.glob(pat)]
    if not paths:
        raise SystemExit("no logs matched %s" % a.logs)
    per, saw = parse(paths, a.beta)

    print("logs parsed      : %d" % len(paths))
    print("[sensor] INVESTIGATE_FN_RATE lines seen: %d" % saw)
    if saw == 0:
        raise SystemExit(
            "ABORT: no [sensor] INVESTIGATE_FN_RATE line. The runs used nominal\n"
            "semantics (beta had no effect) and the results are worthless -- trap 13.")

    out = {"beta": a.beta, "n_logs": len(paths), "per_seed": {}}
    for ag, d in sorted(per.items()):
        v = np.array([d[s] for s in sorted(d)], float)
        out["per_seed"][ag] = {"seeds": sorted(d), "returns": v.tolist(),
                               "mean": float(v.mean()),
                               "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        print("  %-9s K=%2d  mean %8.1f  SD %7.1f"
              % (ag, len(v), v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0))

    if "rppo" not in per:
        raise SystemExit("no rppo results found")
    out["tests"] = {}
    for ref in ("playbook", "mlpppo"):
        if ref not in per:
            continue
        shared = sorted(set(per[ref]) & set(per["rppo"]))
        if len(shared) < 3:
            continue
        x = np.array([per[ref][s] for s in shared], float)
        y = np.array([per["rppo"][s] for s in shared], float)
        d = x - y
        # Two-sided is the paper's convention; also report the directional test,
        # because the PREDICTION at beta>0 is that recurrence wins.
        p2 = stats.wilcoxon(d).pvalue
        p_rppo_wins = stats.wilcoxon(d, alternative="less").pvalue
        print("\n  %s vs rppo (K=%d): rppo wins %d/%d | two-sided p=%.4f"
              % (ref, len(d), int((d < 0).sum()), len(d), p2))
        print("      H1 'recurrence wins': one-sided p=%.4f" % p_rppo_wins)
        print("      mean difference %+.1f" % d.mean())
        out["tests"][ref] = {"K": len(d), "rppo_wins": int((d < 0).sum()),
                             "p_two_sided": float(p2),
                             "p_recurrence_wins": float(p_rppo_wins),
                             "mean_diff": float(d.mean())}

    with open(os.path.join(RES, "beta_retrain.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n[OK] results/beta_retrain.json")
    print("\nReading: if rppo now WINS, the negative result is scoped -- memory pays")
    print("exactly when the alert certificate breaks. If it still loses, the negative")
    print("result survives in the regime built to favour it, which is far stronger.")


if __name__ == "__main__":
    main()
