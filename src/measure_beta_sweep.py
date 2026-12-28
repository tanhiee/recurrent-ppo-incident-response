"""Beta sweep: at what investigation reliability does the playbook stop winning?

The reviewers' highest-priority request is a beta CURVE rather than the single point
at beta=0.4, because a crossover converts a negative result ("memory does not pay")
into a threshold ("memory starts paying once investigation reliability drops below
X") -- a positive, quantitative contribution.

Retraining at every level is expensive. This is the cheap version, and it is cheap
because of an asymmetry worth stating plainly in the paper:

  * the PLAYBOOK is never trained, so its curve is exact at every beta;
  * the learned agents are evaluated from the NOMINAL (beta=0) checkpoints, so their
    curve is an out-of-distribution transfer measurement -- the same design as the
    p_omit sweep already reported, and it must be labelled as such.

beta=0.4 is the anchor: in-distribution retraining there is already measured
(beta_retrain.json), so the gap between the two readings at that one level
quantifies how much this cheap sweep understates a retrained agent.

Protocol is identical to eval_canonical_n6.py: N=6, unmasked, p_FP=0.15,
50 deterministic episodes per seed, same checkpoints, same determinism utility.

    python measure_beta_sweep.py
    python measure_beta_sweep.py --beta 0 0.2 0.4 0.6 0.8 --seeds 10 --episodes 50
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
from seeding import set_global_determinism
from eval_canonical_n6 import (CUSTOM_OBJS, _ep_feedforward, _ep_playbook,
                               _ep_recurrent)

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = ("playbook", "mlpppo", "rppo")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, nargs="+",
                    default=[0.0, 0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--rppo_dir", default="models")
    ap.add_argument("--mlpppo_dir",
                    default=os.path.join("..", "..", "..", "archive_pre_fix",
                                         "models"))
    ap.add_argument("--agents", nargs="+", default=list(AGENTS),
                    help="subset to evaluate; the playbook alone is exact and fast")
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()

    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO

    rows, summary = [], {}
    for b in a.beta:
        # patch the module the env actually read at import time, not just config
        environment.INVESTIGATE_FN_RATE = b
        environment.OMISSION_RATE = 0.0
        environment.FALSE_POSITIVE_RATE = config.FALSE_POSITIVE_RATE
        assert environment.INVESTIGATE_FN_RATE == b
        print("  [sensor] INVESTIGATE_FN_RATE = %g" % b, flush=True)

        for agent in a.agents:
            per_seed = []
            for seed in range(a.seeds):
                set_global_determinism(seed)
                random.seed(seed)
                np.random.seed(seed)
                env = SchoolIRSEnv()

                if agent == "rppo":
                    p = os.path.join(a.rppo_dir, "rppo_seed%d.zip" % seed)
                    if not os.path.exists(p):
                        continue
                    m = RecurrentPPO.load(p, custom_objects=CUSTOM_OBJS,
                                          device="cpu")
                    run = lambda: _ep_recurrent(m, env)
                elif agent == "mlpppo":
                    p = os.path.join(a.mlpppo_dir, "mlpppo_seed%d.zip" % seed)
                    if not os.path.exists(p):
                        continue
                    m = PPO.load(p, custom_objects=CUSTOM_OBJS, device="cpu")
                    run = lambda: _ep_feedforward(m, env)
                else:
                    pb = StaticPlaybookAgent(obs_channels=env.obs_channels)
                    run = lambda: _ep_playbook(pb, env)

                eps = []
                for ep in range(a.episodes):
                    r, w = run()
                    eps.append(r)
                    rows.append({"beta": b, "agent": agent, "seed": seed,
                                 "episode": ep, "return": r, "wasted": w})
                per_seed.append(float(np.mean(eps)))

            v = np.array(per_seed, float)
            summary.setdefault("%.2f" % b, {})[agent] = {
                "per_seed_means": v.tolist(), "mean": float(v.mean()),
                "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "median": float(np.median(v)), "n_seeds": int(len(v))}
            print("    %-9s %8.1f +/- %7.1f  (K=%d)"
                  % (agent, v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)),
                  flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "beta_sweep_episodes.csv"), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["beta", "agent", "seed", "episode",
                                           "return", "wasted"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out_dir, "beta_sweep.json"), "w") as fh:
        json.dump({"note": "playbook exact at every beta; learned agents are OOD "
                           "transfer from beta=0 checkpoints",
                   "episodes_per_seed": a.episodes, "by_beta": summary}, fh, indent=2)

    print("\n%-7s %10s %10s %10s %13s" %
          ("beta", "playbook", "mlpppo", "rppo", "pb over rppo"))
    print("-" * 56)
    cross = None
    for k in sorted(summary, key=float):
        d = summary[k]
        if not all(x in d for x in ("playbook", "rppo")):
            continue
        gap = 100 * (d["playbook"]["mean"] - d["rppo"]["mean"]) / d["playbook"]["mean"]
        print("%-7s %10.1f %10s %10.1f %12.1f%%"
              % (k, d["playbook"]["mean"],
                 "%.1f" % d["mlpppo"]["mean"] if "mlpppo" in d else "--",
                 d["rppo"]["mean"], gap))
        if cross is None and gap <= 0:
            cross = float(k)
    print("\ncrossover (playbook no longer ahead of the recurrent policy): %s"
          % ("beta = %.2f" % cross if cross is not None
             else "not reached in the swept range"))
    print("[OK] results/beta_sweep.json, results/beta_sweep_episodes.csv")

    # ponytail: one assert -- beta=0 must reproduce the published nominal playbook.
    if "0.00" in summary and "playbook" in summary["0.00"]:
        got = summary["0.00"]["playbook"]["mean"]
        assert abs(got - 4594.0) < 80.0, "beta=0 playbook %.1f != 4594.0" % got


if __name__ == "__main__":
    main()
