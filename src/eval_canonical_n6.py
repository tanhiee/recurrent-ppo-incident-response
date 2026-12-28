"""Canonical N=6 benchmark, reported with the SAME statistic as every other table.

Why this exists
---------------
The N=6 row of the scalability table was carried over from ``archive_pre_fix/*.log``
as a *mean of per-seed means with SD across seed means* -- a different statistic from
the pooled per-episode median[IQR] used everywhere else, and traceable only to a log
rather than to a script. That row now carries the paper's central argument (the
hierarchy holds at N=6, where **no agent uses an action mask**), so it needs its own
released artifact.

The MLP-PPO N=6 checkpoints live in ``archive_pre_fix/models/``. The canonical
environment is unmasked, so the masking bugs of the audit appendix do not touch them,
and the beta/omission refactor is exactly backward compatible at the defaults
(beta = p_omit = 0), so these checkpoints evaluate identically to when they were trained.

Outputs
-------
``results/canonical_n6.json``      pooled + per-seed statistics per agent
``results/canonical_n6_episodes.csv``  one row per episode

Usage
-----
    python eval_canonical_n6.py --seeds 10 --episodes 50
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

CUSTOM_OBJS = {
    "learning_rate": 0.0,
    "lr_schedule": lambda _: 0.0,
    "clip_range": lambda _: 0.2,
}


def _ep_recurrent(model, env):
    obs, _ = env.reset()
    state, ep_start = None, np.ones((1,), dtype=bool)
    total, wasted, done = 0.0, 0, False
    while not done:
        a, state = model.predict(obs[np.newaxis, :], state=state,
                                 episode_start=ep_start, deterministic=True)
        ep_start = np.zeros((1,), dtype=bool)
        obs, r, term, trunc, info = env.step(a[0])
        total += r
        wasted += int(info.get("wasted", 0))
        done = bool(term or trunc)
    return total, wasted


def _ep_feedforward(model, env):
    obs, _ = env.reset()
    total, wasted, done = 0.0, 0, False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        total += r
        wasted += int(info.get("wasted", 0))
        done = bool(term or trunc)
    return total, wasted


def _ep_playbook(agent, env):
    obs, _ = env.reset()
    agent.reset()
    ep_start = np.ones((1,), dtype=bool)
    total, wasted, done = 0.0, 0, False
    while not done:
        a, _ = agent.predict(obs, episode_start=ep_start)
        ep_start = np.zeros((1,), dtype=bool)
        obs, r, term, trunc, info = env.step(a)
        total += r
        wasted += int(info.get("wasted", 0))
        done = bool(term or trunc)
    return total, wasted


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--rppo_dir", default="models")
    ap.add_argument("--mlpppo_dir", default=os.path.join("..", "..", "..",
                                                         "archive_pre_fix", "models"))
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO

    # Nominal sensor: the whole point of the N=6 benchmark is the default operating point.
    environment.OMISSION_RATE = 0.0
    environment.INVESTIGATE_FN_RATE = 0.0
    environment.FALSE_POSITIVE_RATE = config.FALSE_POSITIVE_RATE

    rows: list[dict] = []
    for agent in ("playbook", "mlpppo", "rppo"):
        for seed in range(args.seeds):
            set_global_determinism(seed)
            random.seed(seed)
            np.random.seed(seed)
            env = SchoolIRSEnv()

            if agent == "rppo":
                p = os.path.join(args.rppo_dir, "rppo_seed%d.zip" % seed)
                if not os.path.exists(p):
                    print("  [skip] %s" % p)
                    continue
                m = RecurrentPPO.load(p, custom_objects=CUSTOM_OBJS, device="cpu")
                run = lambda: _ep_recurrent(m, env)
            elif agent == "mlpppo":
                p = os.path.join(args.mlpppo_dir, "mlpppo_seed%d.zip" % seed)
                if not os.path.exists(p):
                    print("  [skip] %s" % p)
                    continue
                m = PPO.load(p, custom_objects=CUSTOM_OBJS, device="cpu")
                run = lambda: _ep_feedforward(m, env)
            else:
                pb = StaticPlaybookAgent(obs_channels=env.obs_channels)
                run = lambda: _ep_playbook(pb, env)

            for ep in range(args.episodes):
                r, w = run()
                rows.append({"agent": agent, "seed": seed, "episode": ep,
                             "return": r, "wasted": w})
        sel = [x["return"] for x in rows if x["agent"] == agent]
        if sel:
            print("  %-9s n=%4d  median=%9.1f  mean=%9.1f"
                  % (agent, len(sel), float(np.median(sel)), float(np.mean(sel))))

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "canonical_n6_episodes.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["agent", "seed", "episode", "return", "wasted"])
        w.writeheader()
        w.writerows(rows)
    print("[OK] %s (%d episodes)" % (csv_path, len(rows)))

    out = {"n_hosts": 6, "masked": False, "episodes_per_seed": args.episodes,
           "p_fp": config.FALSE_POSITIVE_RATE, "p_omit": 0.0, "beta": 0.0,
           "agents": {}}
    for agent in ("playbook", "mlpppo", "rppo"):
        sel = [x for x in rows if x["agent"] == agent]
        if not sel:
            continue
        a = np.array([x["return"] for x in sel], float)
        per_seed = [float(np.mean([x["return"] for x in sel if x["seed"] == s]))
                    for s in sorted({x["seed"] for x in sel})]
        out["agents"][agent] = {
            "n_episodes": len(a),
            "median": float(np.median(a)),
            "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
            "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)),
            "wasted_per_ep": float(np.mean([x["wasted"] for x in sel])),
            "per_seed_means": per_seed,
            "mean_of_seed_means": float(np.mean(per_seed)),
            "sd_across_seed_means": float(np.std(per_seed, ddof=1)),
        }

    json_path = os.path.join(args.out_dir, "canonical_n6.json")
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n=== N=6 canonical, UNMASKED (pooled per-episode median [IQR]) ===")
    print("%-10s %12s %10s %12s %10s %8s" %
          ("agent", "median", "IQR", "mean", "SD", "wasted"))
    for k, v in out["agents"].items():
        print("%-10s %12.1f %10.1f %12.1f %10.1f %8.2f"
              % (k, v["median"], v["iqr"], v["mean"], v["sd"], v["wasted_per_ep"]))
    if {"mlpppo", "rppo"} <= set(out["agents"]):
        mp, rp = out["agents"]["mlpppo"], out["agents"]["rppo"]
        print("\nMLP-PPO over RPPO: %.1f%% (median), %.1f%% (mean-of-seed-means)"
              % (100 * (mp["median"] - rp["median"]) / mp["median"],
                 100 * (mp["mean_of_seed_means"] - rp["mean_of_seed_means"])
                 / mp["mean_of_seed_means"]))
        print("SD across seed means: MLP-PPO %.1f vs RPPO %.1f (%.2fx)"
              % (mp["sd_across_seed_means"], rp["sd_across_seed_means"],
                 rp["sd_across_seed_means"] / mp["sd_across_seed_means"]))
    print("[OK] %s" % json_path)


if __name__ == "__main__":
    main()
