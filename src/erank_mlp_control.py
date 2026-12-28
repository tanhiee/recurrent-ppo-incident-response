"""Does effective rank rise with noise for a FEED-FORWARD network too?

The dissociation claim rests on erank(H) rising while belief decodability falls, in
an LSTM. If the penultimate layer of MLP-PPO shows the same rise, then "rank goes up
under noise" is a generic response of a network to a noisier input distribution and
not a property of recurrence -- which bounds what the dissociation can be about.

Reuses the feature collector and the erank definition already in the repo, so the
protocol is identical to the LSTM measurement: same checkpoints, same episodes, same
20-step transient, same mean-centred spectral-entropy rank.

    python erank_mlp_control.py                  # 4 noise levels, 10 seeds
    python erank_mlp_control.py --fp 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats

from gen_fig3_empirical import effective_rank
from probe_controls_experiment import CUSTOM_MLP, collect_features_mlp

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp", type=float, nargs="+",
                    default=[0.05, 0.15, 0.30, 0.45])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--transient", type=int, default=20)
    a = ap.parse_args()

    from stable_baselines3 import PPO

    per_fp = {}
    for fp in a.fp:
        vals = []
        for s in range(a.seeds):
            p = os.path.join(HERE, "models", "mlpppo_seed%d.zip" % s)
            if not os.path.exists(p):
                print("  [skip] missing %s" % p)
                continue
            m = PPO.load(p, custom_objects=CUSTOM_MLP, device="cpu")
            _O, H, _B, _EP = collect_features_mlp(m, s, fp, a.episodes, a.transient)
            vals.append(float(effective_rank(np.asarray(H))))
        per_fp[("%.2f" % fp)] = vals
        print("  p_FP=%.2f: erank(MLP hidden) = %.2f +/- %.2f  (K=%d)"
              % (fp, np.mean(vals), np.std(vals, ddof=1), len(vals)))

    levels = sorted(per_fp, key=float)
    x = np.array([float(l) for l in levels])
    K = min(len(per_fp[l]) for l in levels)
    M = np.array([[per_fp[l][i] for l in levels] for i in range(K)])
    slopes = np.array([np.polyfit(x, M[i], 1)[0] for i in range(K)])
    W, p = stats.wilcoxon(slopes)

    lo, hi = M[:, 0].mean(), M[:, -1].mean()
    out = {"protocol": "MLP-PPO penultimate layer, same rollout/transient/erank "
                       "definition as the LSTM measurement",
           "levels": levels, "per_fp": per_fp, "n_seeds": int(K),
           "start": float(lo), "end": float(hi),
           "n_positive_slopes": int((slopes > 0).sum()),
           "wilcoxon_W": float(W), "wilcoxon_p": float(p)}
    with open(os.path.join(RES, "erank_mlp_control.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n  erank(MLP) %.2f -> %.2f  | %d/%d seeds rising | Wilcoxon p=%.4f"
          % (lo, hi, (slopes > 0).sum(), K, p))
    print("\n=== reading ===")
    if (slopes > 0).sum() >= 0.8 * K and p < 0.05:
        print("  Rank rises for the FEED-FORWARD net too: the rise is a generic")
        print("  response to a noisier input, not a recurrence phenomenon. The")
        print("  dissociation claim must be narrowed accordingly.")
    else:
        print("  Rank does NOT rise for the feed-forward net: the rise is specific")
        print("  to the recurrent state, which strengthens the dissociation claim.")
    print("\n[OK] results/erank_mlp_control.json")

    # ponytail: one assert -- erank is bounded by the hidden width.
    assert 1.0 <= lo <= 64.0 and 1.0 <= hi <= 64.0, (lo, hi)


if __name__ == "__main__":
    main()
