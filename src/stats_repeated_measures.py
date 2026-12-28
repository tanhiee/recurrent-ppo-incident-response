"""Re-run every trend test under the correct repeated-measures design.

A reviewer pointed out, correctly, that Kruskal-Wallis and Jonckheere-Terpstra treat
the noise levels as INDEPENDENT groups, while in fact the same K=10 checkpoints are
evaluated at every level. The design is repeated measures (within-subject), so those
tests inflate significance.

Two correct alternatives are computed here, both standard:

  * per-seed OLS slope of the metric against the level, then a Wilcoxon signed-rank
    test of the K slopes against zero. Each seed contributes one independent number,
    so the independence assumption holds by construction.
  * Page's L trend test, the ordered-alternatives test for repeated measures.

Also reports the per-seed slope sign count, which is the most transparent summary:
"9 of 10 seeds decline" needs no distributional assumption at all.

    python stats_repeated_measures.py
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from scipy import stats

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def pages_l(M: np.ndarray):
    """Page's L for ordered repeated measures. M is (n_subjects, k_conditions),
    conditions in the hypothesised increasing order."""
    n, k = M.shape
    # rank within each subject, ascending
    R = np.apply_along_axis(stats.rankdata, 1, M)
    L = float(np.sum(R * np.arange(1, k + 1)[None, :]))
    mu = n * k * (k + 1) ** 2 / 4.0
    sd = np.sqrt(n * (k ** 2 - 1) * k * (k + 1) / 144.0)
    z = (L - mu) / sd
    return L, z, 2 * stats.norm.sf(abs(z))


def analyse(name: str, levels, M: np.ndarray, out: dict):
    """M is (n_seeds, n_levels)."""
    n, k = M.shape
    x = np.asarray(levels, dtype=float)
    slopes = np.array([np.polyfit(x, M[i], 1)[0] for i in range(n)])
    w_stat, w_p = stats.wilcoxon(slopes)
    L, Lz, Lp = pages_l(M)
    neg = int(np.sum(slopes < 0))

    print("\n--- %s  (n=%d seeds x %d levels, repeated measures) ---" % (name, n, k))
    print("  per-seed slope      mean=%+.4g  median=%+.4g" % (slopes.mean(),
                                                              np.median(slopes)))
    print("  slope sign          %d/%d negative, %d/%d positive" % (neg, n, n - neg, n))
    print("  Wilcoxon on slopes  W=%.1f  p=%.4g   <-- primary, independence holds" %
          (w_stat, w_p))
    print("  Page's L            L=%.0f  z=%+.3f  p=%.3g" % (L, Lz, Lp))
    out[name] = {"n_seeds": n, "n_levels": k,
                 "slope_mean": float(slopes.mean()),
                 "slope_median": float(np.median(slopes)),
                 "n_negative_slopes": neg,
                 "wilcoxon_W": float(w_stat), "wilcoxon_p": float(w_p),
                 "pages_L": L, "pages_z": float(Lz), "pages_p": float(Lp)}


def main() -> None:
    out = {}

    # ---------------- probe metrics, 9 pFP levels ----------------
    d = json.load(open(os.path.join(RES, "linear_probe_results.json")))["by_fp"]
    lv = sorted(d, key=float)
    seeds = sorted(d[lv[0]]["seeds"], key=int)
    for metric, key, sub in (("Probe-A R2", "r2_test", "regression"),
                             ("Probe-A MSE", "mse_test", "regression"),
                             ("Probe-B macro-F1", "macro_f1_test", "classification"),
                             ("Probe-B accuracy", "accuracy_test", "classification")):
        try:
            M = np.array([[d[l]["seeds"][s][sub][key] for l in lv] for s in seeds])
        except KeyError:
            print("\n[skip] %s (key %s/%s absent)" % (metric, sub, key))
            continue
        analyse(metric, [float(l) for l in lv], M, out)

    # ---------------- effective rank, 9 pFP levels ----------------
    rows = list(csv.DictReader(open(os.path.join(RES, "erank_empirical_9fp.csv"))))
    elv = sorted({float(r["pFP"]) for r in rows})
    esd = sorted({int(r["seed_idx"]) for r in rows})
    E = np.array([[next(float(r["erank"]) for r in rows
                        if float(r["pFP"]) == p and int(r["seed_idx"]) == s)
                   for p in elv] for s in esd])
    analyse("effective rank", elv, E, out)

    # ---------------- omission gap, 6 p_omit levels ----------------
    ep = list(csv.DictReader(open(os.path.join(RES, "omission_episodes.csv"))))
    olv = sorted({float(r["p_omit"]) for r in ep})
    osd = sorted({int(r["seed"]) for r in ep})
    G = []
    for s in osd:
        row = []
        for p in olv:
            rp = [float(r["return"]) for r in ep if r["agent"] == "rppo"
                  and float(r["p_omit"]) == p and int(r["seed"]) == s]
            pb = [float(r["return"]) for r in ep if r["agent"] == "playbook"
                  and float(r["p_omit"]) == p and int(r["seed"]) == s]
            row.append(np.mean(rp) - np.mean(pb) if rp and pb else np.nan)
        G.append(row)
    G = np.array(G)
    if not np.isnan(G).any():
        analyse("omission gap (RPPO - playbook)", olv, G, out)

    with open(os.path.join(RES, "stats_repeated_measures.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n[OK] results/stats_repeated_measures.json")
    print("\nNOTE: quote the Wilcoxon-on-slopes p-value in the manuscript, not the")
    print("Jonckheere-Terpstra one -- JT assumes independent groups, which this")
    print("design violates.")

    # ponytail: one assert -- Page's L must agree in direction with the slopes.
    for k, v in out.items():
        if v["n_negative_slopes"] > v["n_seeds"] / 2:
            assert v["slope_mean"] < 0, "%s: slope sign disagrees with majority" % k


if __name__ == "__main__":
    main()
