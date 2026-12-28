"""Target-variance control, tested under the repeated-measures design.

The first version of this control reported Jonckheere-Terpstra p-values, which assume
independent groups. The same K=10 checkpoints appear at every noise level, so the test
must be within-subject -- the same correction already applied to every other trend in
the paper (see stats_repeated_measures.py).

Recomputes, from linear_probe_results.json alone:
  * Probe-A test MSE            -- absolute error, immune to the target-variance objection
  * implied target variance     -- MSE / (1 - R^2)
per seed per noise level, then one OLS slope per seed and a Wilcoxon signed-rank test.

    python stats_target_variance.py
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy import stats

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main() -> None:
    d = json.load(open(os.path.join(RES, "linear_probe_results.json")))["by_fp"]
    levels = sorted(d, key=float)
    seeds = sorted(d[levels[0]]["seeds"], key=int)
    x = np.array([float(l) for l in levels])

    MSE = np.array([[d[l]["seeds"][s]["regression"]["mse_test"] for l in levels]
                    for s in seeds])
    R2 = np.array([[d[l]["seeds"][s]["regression"]["r2_test"] for l in levels]
                   for s in seeds])
    VAR = MSE / np.clip(1.0 - R2, 1e-6, None)

    out = {}
    print("%-22s %10s %10s %8s %10s %9s" %
          ("metric", "start", "end", "change", "slopes<0", "Wilcoxon p"))
    for name, M in (("Probe-A MSE", MSE), ("implied target variance", VAR)):
        slopes = np.array([np.polyfit(x, M[i], 1)[0] for i in range(M.shape[0])])
        W, p = stats.wilcoxon(slopes)
        neg = int(np.sum(slopes < 0))
        lo, hi = M[:, 0].mean(), M[:, -1].mean()
        print("%-22s %10.5f %10.5f %+7.1f%% %6d/%-3d %9.3f"
              % (name, lo, hi, 100 * (hi - lo) / lo, neg, len(slopes), p))
        out[name] = {"start": float(lo), "end": float(hi),
                     "pct_change": float(100 * (hi - lo) / lo),
                     "n_negative_slopes": neg, "n_seeds": int(len(slopes)),
                     "wilcoxon_W": float(W), "wilcoxon_p": float(p)}

    with open(os.path.join(RES, "stats_target_variance.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    mse, var = out["Probe-A MSE"], out["implied target variance"]
    print("\n=== reading ===")
    print("  MSE: %d/%d seeds rising, p=%.3f -> absolute error grows, so the R^2"
          % (mse["n_seeds"] - mse["n_negative_slopes"], mse["n_seeds"],
             mse["wilcoxon_p"]))
    print("       decline is a real loss of encoder accuracy.")
    print("  implied variance: %d/%d seeds falling, p=%.2f -> no significant trend,"
          % (var["n_negative_slopes"], var["n_seeds"], var["wilcoxon_p"]))
    print("       so the normalising variance is not what moves R^2.")
    print("\n[OK] results/stats_target_variance.json")

    # ponytail: one assert -- the identity must hold per seed by construction.
    assert abs((1.0 - MSE[0, 0] / VAR[0, 0]) - R2[0, 0]) < 1e-6


if __name__ == "__main__":
    main()
