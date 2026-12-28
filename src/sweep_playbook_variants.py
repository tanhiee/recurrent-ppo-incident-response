"""Is the beta collapse a property of OUR playbook, or of investigate-then-restore?

Sweeps the published rule against two stronger ones (playbook_variants.py) across
beta. None of them is trained, so every curve here is exact and costs only
evaluation time. Protocol is the canonical one: N=6, unmasked, p_FP=0.15, K=10
seeds x 50 deterministic episodes.

If a stronger rule holds up where the published one collapses, the threshold
reported in the manuscript is an artefact of a weak baseline and must be withdrawn.

    python sweep_playbook_variants.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random

import numpy as np

import config
import environment
from environment import SchoolIRSEnv
from baseline_agent import StaticPlaybookAgent
from playbook_variants import AdaptivePlaybookAgent, AggressivePlaybookAgent
from seeding import set_global_determinism
from eval_canonical_n6 import _ep_playbook

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, nargs="+",
                    default=[0.0, 0.2, 0.4, 0.5, 0.6, 0.8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()

    def build(name, env):
        if name == "published":
            return StaticPlaybookAgent(obs_channels=env.obs_channels)
        if name == "aggressive":
            return AggressivePlaybookAgent(env.obs_channels)
        return AdaptivePlaybookAgent(env.obs_channels, k=int(name.split("=")[1]))

    variants = ["published", "aggressive", "k=1", "k=2"]
    rows, summary = [], {}

    for b in a.beta:
        environment.INVESTIGATE_FN_RATE = b
        environment.OMISSION_RATE = 0.0
        environment.FALSE_POSITIVE_RATE = config.FALSE_POSITIVE_RATE
        assert environment.INVESTIGATE_FN_RATE == b
        print("  [sensor] INVESTIGATE_FN_RATE = %g" % b, flush=True)

        for v in variants:
            per_seed, wasted = [], []
            for seed in range(a.seeds):
                set_global_determinism(seed)
                random.seed(seed)
                np.random.seed(seed)
                env = SchoolIRSEnv()
                agent = build(v, env)
                eps, ws = [], []
                for ep in range(a.episodes):
                    r, w = _ep_playbook(agent, env)
                    eps.append(r)
                    ws.append(w)
                    rows.append({"beta": b, "variant": v, "seed": seed,
                                 "episode": ep, "return": r, "wasted": w})
                per_seed.append(float(np.mean(eps)))
                wasted.append(float(np.mean(ws)))
            m = np.array(per_seed, float)
            summary.setdefault("%.2f" % b, {})[v] = {
                "mean": float(m.mean()),
                "sd": float(m.std(ddof=1)) if len(m) > 1 else 0.0,
                "wasted_per_ep": float(np.mean(wasted)),
                "per_seed_means": m.tolist(), "n_seeds": int(len(m))}
            print("    %-12s %10.1f +/- %7.1f   wasted/ep %6.2f"
                  % (v, m.mean(), m.std(ddof=1) if len(m) > 1 else 0.0,
                     np.mean(wasted)), flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "playbook_variants.json"), "w") as fh:
        json.dump({"note": "no agent here is trained; every curve is exact",
                   "episodes_per_seed": a.episodes, "by_beta": summary}, fh, indent=2)
    with open(os.path.join(a.out_dir, "playbook_variants_episodes.csv"), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["beta", "variant", "seed", "episode",
                                           "return", "wasted"])
        w.writeheader()
        w.writerows(rows)

    print("\n%-7s %12s %12s %12s %12s" % (("beta",) + tuple(variants)))
    print("-" * 60)
    for k in sorted(summary, key=float):
        d = summary[k]
        print("%-7s %12.1f %12.1f %12.1f %12.1f"
              % (k, d["published"]["mean"], d["aggressive"]["mean"],
                 d["k=1"]["mean"], d["k=2"]["mean"]))

    RPPO = 3081.9   # retrained in distribution at beta=0.4 (beta_retrain.json)
    print("\nrecurrent PPO, retrained at beta=0.4: %.1f" % RPPO)
    print("does any rule stay above it at high beta?")
    for v in variants:
        hi = [k for k in sorted(summary, key=float)
              if float(k) >= 0.5 and summary[k][v]["mean"] > RPPO]
        print("   %-12s above RPPO at beta >= 0.5: %s"
              % (v, ", ".join(hi) if hi else "nowhere"))
    print("\n[OK] results/playbook_variants.json")

    # ponytail: one assert -- the published rule at beta=0 is the canonical number.
    if "0.00" in summary:
        got = summary["0.00"]["published"]["mean"]
        assert abs(got - 4594.0) < 80.0, got


if __name__ == "__main__":
    main()
