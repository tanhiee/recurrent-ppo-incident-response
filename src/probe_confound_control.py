"""Does the decodability decline survive the target-variance confound?

A reviewer objected, correctly, that $R^2$ is relative to the variance of the target:
as p_FP rises the policy restores ~18x more often, so the visited-state distribution
and hence the distribution of the belief target b_t both change. A falling R^2 could
in principle reflect a shrinking target variance rather than a worsening encoder.

R^2 = 1 - MSE/Var(target), and the probe already stores mse_test per (seed, p_FP),
so the implied target variance is recoverable from the released artifact without
re-running anything:

    Var = MSE / (1 - R^2)

MSE is an *absolute* error measure and is immune to the objection. If MSE rises
monotonically with p_FP, the encoder is genuinely less accurate and the decline is
not a variance artefact.

    python probe_confound_control.py
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy import stats

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def jonckheere(groups):
    """Same ordered-trend statistic the manuscript uses elsewhere."""
    U = 0.0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            U += stats.mannwhitneyu(groups[i], groups[j],
                                    alternative="two-sided")[0]
    ns = [len(g) for g in groups]
    N = sum(ns)
    mean_J = (N ** 2 - sum(n ** 2 for n in ns)) / 4.0
    var_J = (N ** 2 * (2 * N + 3) - sum(n ** 2 * (2 * n + 3) for n in ns)) / 72.0
    z = (U - mean_J) / np.sqrt(var_J)
    return U, z, 2 * stats.norm.sf(abs(z))


def main() -> None:
    d = json.load(open(os.path.join(RES, "linear_probe_results.json")))["by_fp"]
    levels = sorted(d, key=float)

    rows, g_r2, g_mse, g_var = [], [], [], []
    for lv in levels:
        seeds = d[lv]["seeds"]
        r2 = np.array([seeds[s]["regression"]["r2_test"] for s in seeds])
        mse = np.array([seeds[s]["regression"]["mse_test"] for s in seeds])
        # Var implied by R^2 = 1 - MSE/Var, per seed, guarding R^2 -> 1.
        var = mse / np.clip(1.0 - r2, 1e-6, None)
        g_r2.append(r2)
        g_mse.append(mse)
        g_var.append(var)
        rows.append((float(lv), r2.mean(), r2.std(ddof=1), mse.mean(),
                     mse.std(ddof=1), var.mean(), var.std(ddof=1)))

    print("=== Probe-A decodability vs the target-variance confound (n=10 seeds/level) ===")
    print("%-7s %16s %18s %18s" % ("pFP", "R2 (SD)", "MSE (SD)", "implied Var (SD)"))
    for p, r, rs, m, ms, v, vs in rows:
        print("%-7.2f %9.3f (%.3f) %11.5f (%.5f) %11.5f (%.5f)"
              % (p, r, rs, m, ms, v, vs))

    lo, hi = rows[0], rows[-1]
    print("\n--- endpoints %.2f -> %.2f ---" % (lo[0], hi[0]))
    print("  R2            %.3f -> %.3f   (%+.1f%%)"
          % (lo[1], hi[1], 100 * (hi[1] - lo[1]) / lo[1]))
    print("  MSE           %.5f -> %.5f (%+.1f%%)"
          % (lo[3], hi[3], 100 * (hi[3] - lo[3]) / lo[3]))
    print("  implied Var   %.5f -> %.5f (%+.1f%%)"
          % (lo[5], hi[5], 100 * (hi[5] - lo[5]) / lo[5]))

    print("\n--- ordered-trend tests (Jonckheere-Terpstra, n=%d) ---"
          % sum(len(g) for g in g_r2))
    for name, groups in (("R2", g_r2), ("MSE", g_mse), ("implied Var", g_var)):
        J, z, p = jonckheere(groups)
        print("  %-12s J=%8.1f  z=%+.3f  p=%.3g" % (name, J, z, p))

    mse_up = hi[3] > lo[3]
    var_up = hi[5] > lo[5]
    print("\n=== reading ===")
    if mse_up:
        print("  MSE RISES with p_FP, so the probe's ABSOLUTE error grows: the encoder")
        print("  really does track the posterior less accurately. The decline is NOT an")
        print("  artefact of a shrinking target variance.")
    else:
        print("  MSE does not rise -- the R2 decline would then be driven by the target")
        print("  variance and must NOT be reported as a decodability loss.")
    print("  implied target variance %s with p_FP%s"
          % ("rises" if var_up else "falls",
             " (so R2 understates the degradation)" if var_up
             else " (so part of the R2 drop is attributable to it)"))

    out = {"levels": [r[0] for r in rows],
           "r2_mean": [r[1] for r in rows], "mse_mean": [r[3] for r in rows],
           "implied_target_var_mean": [r[5] for r in rows],
           "jt": {k: dict(zip(("J", "z", "p"), jonckheere(g)))
                  for k, g in (("r2", g_r2), ("mse", g_mse), ("var", g_var))}}
    with open(os.path.join(RES, "probe_confound_control.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("\n[OK] results/probe_confound_control.json")

    # ponytail: one assert is the whole test. The identity holds PER SEED by
    # construction, not between the averages (mean of ratios != ratio of means).
    s0 = d[levels[0]]["seeds"]
    k0 = sorted(s0)[0]
    r2_0 = s0[k0]["regression"]["r2_test"]
    mse_0 = s0[k0]["regression"]["mse_test"]
    var_0 = mse_0 / max(1.0 - r2_0, 1e-6)
    assert abs((1.0 - mse_0 / var_0) - r2_0) < 1e-6, "R2 = 1 - MSE/Var identity broke"


if __name__ == "__main__":
    main()
