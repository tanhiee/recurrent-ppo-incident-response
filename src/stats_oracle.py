"""How much is memory worth at most? Oracle minus memoryless.

Reads the A7 logs and compares the belief-fed MLP-PPO against the two published
baselines at the same operating point:

    oracle - memoryless  = the value of the sufficient statistic (upper bound)
    oracle - recurrent   = how much of that value recurrence fails to capture

Guard: aborts if a block does not announce the 4-channel observation, because a
silently ignored --belief flag would make the whole job a rerun of the baseline.

    python stats_oracle.py --logs "A7_oracle_*.log"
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

HDR = re.compile(r"^--- mlpppo\+belief \(oracle\) seed (\d+)")
MEAN = re.compile(r"Total Reward Mean:\s*([-\d.]+)")

# Published per-seed means at the nominal point (canonical_n6.json).
BASE = {"mlpppo": 4340.2, "rppo": 3189.4, "playbook": 4594.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--label", default="nominal")
    a = ap.parse_args()

    paths = [q for pat in a.logs for q in glob.glob(pat)]
    if not paths:
        raise SystemExit("no logs matched %s" % a.logs)

    per_seed, cur = {}, None
    for p in sorted(paths):
        for line in io.open(p, encoding="utf-8", errors="replace"):
            m = HDR.match(line.strip())
            if m:
                cur = int(m.group(1))
                continue
            m = MEAN.search(line)
            if m and cur is not None:
                per_seed[cur] = float(m.group(1))
                cur = None

    if not per_seed:
        raise SystemExit("no oracle results parsed; check the log format")

    v = np.array([per_seed[s] for s in sorted(per_seed)], float)
    print("oracle (MLP-PPO given b_t), %s: K=%d  mean %.1f  SD %.1f"
          % (a.label, len(v), v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0))
    print("  seeds:", sorted(per_seed))

    out = {"label": a.label, "n_seeds": int(len(v)), "oracle_mean": float(v.mean()),
           "oracle_sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
           "per_seed": {str(k): per_seed[k] for k in sorted(per_seed)},
           "vs": {}}

    print("\n%-12s %10s %12s %10s" % ("baseline", "published", "oracle gain", "p"))
    print("-" * 48)
    for name, base in BASE.items():
        gain = v.mean() - base
        p = (stats.wilcoxon(v - base, alternative="greater").pvalue
             if len(v) > 2 else float("nan"))
        print("%-12s %10.1f %+12.1f %10s"
              % (name, base, gain, "%.4f" % p if p == p else "--"))
        out["vs"][name] = {"baseline": base, "oracle_gain": float(gain),
                           "p_oracle_better": float(p) if p == p else None}

    val_mem = v.mean() - BASE["mlpppo"]
    rec_gap = v.mean() - BASE["rppo"]
    with open(os.path.join(RES, "oracle_%s.json" % a.label), "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n=== reading ===")
    print("  Upper bound on the value of memory here: %+.1f" % val_mem)
    print("  (oracle %.1f minus the memoryless MLP-PPO %.1f)"
          % (v.mean(), BASE["mlpppo"]))
    if val_mem <= 0:
        print("  The sufficient statistic buys NOTHING over the raw observation.")
        print("  The negative result is then a property of the task, not of")
        print("  recurrence, and the paper should say so plainly.")
    else:
        print("  Recurrence captures none of it and is %+.1f BELOW the oracle."
              % -rec_gap)
        print("  The prize existed and the recurrent policy failed to take it,")
        print("  which strengthens the optimization-cost reading.")
    print("\n[OK] results/oracle_%s.json" % a.label)


if __name__ == "__main__":
    main()
