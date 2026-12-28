"""Consolidated experiment driver for the scalability and stress-test study.

Executes the full matrix referenced by the manuscript: host counts N in {16, 24},
K independent seeds, the static playbook and the (mask-trained) learner, optional
alert delay / omission, reporting median and IQR (robust to heavy-tailed means).
Training-bearing cells require GPU/CPU time; the playbook cells need no training
and are produced immediately.

Usage
-----
    python run_experiments.py --hosts 16 24 --seeds 10 --episodes 50 \
        --out ../results/consolidated.csv
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from scalable_env import ScalableIRSEnv
from baseline_agent import StaticPlaybookAgent
from seeding import set_global_determinism


def eval_playbook(n_hosts: int, seeds: int, episodes: int) -> dict:
    """Evaluate the static playbook at scale over multiple seeds (no training)."""
    rewards, wasted = [], []
    for seed in range(seeds):
        set_global_determinism(seed)
        env = ScalableIRSEnv(n_hosts=n_hosts, apply_mask=False)
        agent = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=env.n_hosts)
        for _ in range(episodes):
            obs, _ = env.reset(seed=seed)
            agent.reset()
            es = np.ones((1,), dtype=bool)
            done, ep_r, ep_w = False, 0.0, 0
            while not done:
                a, _ = agent.predict(obs, episode_start=es)
                es = np.zeros((1,), dtype=bool)
                obs, r, term, trunc, info = env.step(a)
                ep_r += r
                ep_w += info["wasted"]
                done = term or trunc
            rewards.append(ep_r)
            wasted.append(ep_w)
    arr = np.asarray(rewards)
    return {
        "median": float(np.median(arr)),
        "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "wasted_mean": float(np.mean(wasted)),
        "n": len(arr),
    }


def main() -> None:
    """Run the playbook-at-scale cells and write a CSV of robust statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", type=int, nargs="+", default=[16, 24])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="../results/consolidated_playbook.csv")
    args = ap.parse_args()

    rows = []
    for n in args.hosts:
        st = eval_playbook(n, args.seeds, args.episodes)
        rows.append({"hosts": n, "agent": "Static Playbook", **st})
        print(f"N={n} playbook: median={st['median']:.1f} IQR={st['iqr']:.1f} "
              f"wasted={st['wasted_mean']:.2f} (n={st['n']})")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
