"""Seed-level test of the defence hierarchy (reviewer: pseudo-replication).

The main tables report pooled per-episode median[IQR] over 500 episodes, but the
independent unit is the SEED (K=10), not the episode: all 50 episodes of a seed share
one set of weights. A pooled test therefore overstates n by 50x, and with the
recurrent policy's across-seed SD at 1612 on a mean of 3189 a handful of collapsed
seeds could carry the whole effect.

This script answers the objection directly from the released per-episode files, with
no re-training and no re-evaluation:

  * one mean per seed  -> K=10 (N=6) / K=10 (N=16, N=24) independent observations
  * paired one-sided Wilcoxon signed-rank for  playbook > rppo  and  mlpppo > rppo
  * how many seeds each agent wins, so a reader can see it is not 3 of 10
  * a leave-worst-seeds-out check: does the ordering survive dropping the recurrent
    policy's k worst seeds?

    python stats_seed_level.py
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
AGENTS = ("playbook", "mlpppo", "rppo")


def _seed_means(rows, key_n=None, n=None):
    """mean return per (agent, seed) -> {agent: array indexed by sorted seed}"""
    out = {}
    for ag in AGENTS:
        acc = {}
        for r in rows:
            if r["agent"] != ag:
                continue
            if key_n is not None and r[key_n] != n:
                continue
            acc.setdefault(int(r["seed"]), []).append(float(r["return"]))
        if acc:
            out[ag] = np.array([np.mean(acc[s]) for s in sorted(acc)], float)
    return out


def _report(label, sm):
    print("\n" + "=" * 72)
    print("%s   (K=%d seeds, one mean per seed)" % (label, len(next(iter(sm.values())))))
    print("=" * 72)
    for ag in AGENTS:
        if ag in sm:
            v = sm[ag]
            print("  %-9s mean %8.1f  SD %7.1f  min %8.1f  max %8.1f"
                  % (ag, v.mean(), v.std(ddof=1), v.min(), v.max()))

    res = {}
    rp = sm["rppo"]
    for ref in ("playbook", "mlpppo"):
        if ref not in sm:
            continue
        d = sm[ref] - rp
        wins = int((d > 0).sum())
        W = stats.wilcoxon(d, alternative="greater")
        # Hodges-Lehmann point estimate of the paired shift
        hl = float(np.median([(d[i] + d[j]) / 2
                              for i in range(len(d)) for j in range(i, len(d))]))
        print("\n  %s > rppo : wins %d/%d | W+=%.1f | one-sided p=%.4f"
              % (ref, wins, len(d), W.statistic, W.pvalue))
        print("      paired difference: mean %+.1f, median %+.1f, "
              "Hodges--Lehmann %+.1f" % (d.mean(), np.median(d), hl))
        print("      deficit on seed means: %.1f%%"
              % (100 * (sm[ref].mean() - rp.mean()) / sm[ref].mean()))
        res[ref] = {"wins": wins, "n": int(len(d)),
                    "wilcoxon_W_plus": float(W.statistic),
                    "p_one_sided": float(W.pvalue),
                    "mean_diff": float(d.mean()),
                    "median_diff": float(np.median(d)),
                    "hodges_lehmann": hl,
                    "deficit_pct_seed_means":
                        float(100 * (sm[ref].mean() - rp.mean()) / sm[ref].mean())}

    # is the result carried by a few collapsed seeds?
    print("\n  leave-worst-out (drop the recurrent policy's k worst seeds,")
    print("  and the same number of the comparator's worst, to keep K equal):")
    order = np.argsort(rp)
    res["leave_worst_out"] = {}
    for k in (1, 2, 3):
        keep = np.sort(order[k:])
        line = "    k=%d (K=%d left):" % (k, len(keep))
        for ref in ("playbook", "mlpppo"):
            if ref not in sm:
                continue
            a, b = sm[ref][keep], rp[keep]
            d = a - b
            p = stats.wilcoxon(d, alternative="greater").pvalue
            line += "  %s %+.1f%% (p=%.3f)" % (
                ref[:4], 100 * (a.mean() - b.mean()) / a.mean(), p)
            res["leave_worst_out"].setdefault(ref, {})[str(k)] = {
                "deficit_pct": float(100 * (a.mean() - b.mean()) / a.mean()),
                "p_one_sided": float(p)}
        print(line)

    res["seed_means"] = {ag: sm[ag].tolist() for ag in sm}
    return res


def main() -> None:
    out = {}

    with open(os.path.join(RES, "canonical_n6_episodes.csv")) as fh:
        out["N6"] = _report("N=6, unmasked, p_FP=0.15", _seed_means(list(csv.DictReader(fh))))

    p = os.path.join(RES, "scalability_episodes.csv")
    if os.path.exists(p):
        rows = list(csv.DictReader(open(p)))
        for n in sorted({r["n_hosts"] for r in rows}, key=float):
            sm = _seed_means(rows, "n_hosts", n)
            out["N%s" % n] = _report("N=%s, masked, p_FP=0.15" % n, sm)

    with open(os.path.join(RES, "stats_seed_level.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n[OK] results/stats_seed_level.json")

    # ponytail: one assert -- a seed-level mean must reproduce the pooled mean
    # exactly under the balanced design, or the aggregation is wrong.
    rows = list(csv.DictReader(open(os.path.join(RES, "canonical_n6_episodes.csv"))))
    pooled = np.mean([float(r["return"]) for r in rows if r["agent"] == "rppo"])
    assert abs(np.mean(out["N6"]["seed_means"]["rppo"]) - pooled) < 1e-6


if __name__ == "__main__":
    main()
