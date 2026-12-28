"""Unpaired tests and effect sizes for the between-agent comparisons.

Reviewer objection, and it is correct: a Wilcoxon signed-rank test pairs by seed
index, which presumes seed i of one agent is matched to seed i of another. These are
independent training runs, and the playbook is not trained at all, so the pairing is
an artefact of bookkeeping. The seeded environment does share episode draws, so the
paired test is not meaningless -- but it should not be the only evidence.

Reports, per scale and per comparison:
  * Mann-Whitney U (two independent samples) with an exact p
  * a permutation test on the difference of means (100k relabelings), which assumes
    nothing about the distribution
  * Cliff's delta and the rank-biserial correlation as effect sizes, with the
    common-language effect size (probability a random run of A beats a random run
    of B), which is the number a practitioner can act on

    python stats_unpaired.py
"""

from __future__ import annotations

import itertools
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RNG = np.random.default_rng(0)


def cliffs_delta(a, b):
    """P(a>b) - P(a<b); |d| >= 0.474 is conventionally 'large'."""
    gt = sum(1 for x, y in itertools.product(a, b) if x > y)
    lt = sum(1 for x, y in itertools.product(a, b) if x < y)
    return (gt - lt) / float(len(a) * len(b))


def perm_p(a, b, n=100000):
    """Two-sided permutation test on the difference of means."""
    obs = abs(np.mean(a) - np.mean(b))
    pool = np.concatenate([a, b])
    k = len(a)
    hits = 0
    for _ in range(n):
        RNG.shuffle(pool)
        if abs(pool[:k].mean() - pool[k:].mean()) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / float(n + 1)


def main() -> None:
    d = json.load(open(os.path.join(RES, "stats_seed_level.json")))
    out = {}
    for scale in ("N6", "N16", "N24"):
        if scale not in d:
            continue
        sm = d[scale]["seed_means"]
        rp = np.array(sm["rppo"], float)
        print("\n" + "=" * 74)
        print("%s   (independent training runs; K=%d per agent)" % (scale, len(rp)))
        print("=" * 74)
        out[scale] = {}
        for ref in ("playbook", "mlpppo"):
            if ref not in sm:
                continue
            a = np.array(sm[ref], float)
            # EXACT is appropriate at K=10 with no ties and is what the paper
            # quotes; the asymptotic value is reported alongside because earlier
            # drafts used it (0.0001 vs the exact 0.00001).
            U, p_mw = stats.mannwhitneyu(a, rp, alternative="greater",
                                         method="exact")
            p_mw2 = stats.mannwhitneyu(a, rp, alternative="two-sided",
                                       method="exact").pvalue
            p_asym = stats.mannwhitneyu(a, rp, alternative="greater",
                                        method="asymptotic").pvalue
            # Absolute difference with a bootstrap CI: a ratio of two small
            # percentages is unstable, an absolute shift with an interval is not.
            bs = np.array([np.mean(RNG.choice(a, len(a))) -
                           np.mean(RNG.choice(rp, len(rp))) for _ in range(20000)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            p_pm = perm_p(a, rp)
            dlt = cliffs_delta(a, rp)
            # rank-biserial from U, and the common-language effect size
            rbc = 2.0 * U / (len(a) * len(rp)) - 1.0
            cles = U / float(len(a) * len(rp))
            w_p = d[scale][ref]["p_one_sided"]
            print("  %-9s vs rppo" % ref)
            print("      Mann-Whitney U=%5.1f  exact one-sided p=%.5f "
                  "(two-sided %.5f; asymptotic one-sided %.5f)"
                  % (U, p_mw, p_mw2, p_asym))
            print("      absolute difference %+.1f, 95%% bootstrap CI "
                  "[%+.1f, %+.1f]" % (a.mean() - rp.mean(), lo, hi))
            print("      permutation (100k)   two-sided p=%.4f" % p_pm)
            print("      Cliff's delta=%+.2f | rank-biserial=%+.2f | "
                  "P(%s run > rppo run)=%.2f" % (dlt, rbc, ref[:4], cles))
            print("      (paired Wilcoxon reported in the paper: p=%.4f)" % w_p)
            out[scale][ref] = {
                "mannwhitney_U": float(U),
                "p_exact_one_sided": float(p_mw),
                "p_exact_two_sided": float(p_mw2),
                "p_asymptotic_one_sided": float(p_asym),
                "abs_diff": float(a.mean() - rp.mean()),
                "abs_diff_ci95": [float(lo), float(hi)],
                "p_mannwhitney_one_sided": float(p_mw),
                "p_permutation_two_sided": float(p_pm),
                "cliffs_delta": float(dlt), "rank_biserial": float(rbc),
                "common_language_effect_size": float(cles),
                "p_wilcoxon_paired_one_sided": float(w_p)}

    with open(os.path.join(RES, "stats_unpaired.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n[OK] results/stats_unpaired.json")

    # ponytail: one assert -- CLES and Cliff's delta must agree by construction.
    for sc in out:
        for ag in out[sc]:
            r = out[sc][ag]
            assert abs((2 * r["common_language_effect_size"] - 1)
                       - r["rank_biserial"]) < 1e-9, (sc, ag)


if __name__ == "__main__":
    main()
