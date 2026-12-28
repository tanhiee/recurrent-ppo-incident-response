"""Measure the false-positive robustness sweep that Table IV reports.

``gen_fig2_fp_robustness.py`` plots Table IV by hardcoding the numbers copied from
the manuscript, so the table itself has no released data provenance. This script
produces that provenance: it re-runs the sweep from the trained checkpoints and the
playbook, and exports per-episode records so the medians, IQRs, and wasted-restore
counts in the paper can be recomputed by a reviewer from raw data.

For each (agent, pFP, seed) it records, per episode, the return and the number of
wasted restorations (restoring a host that was in fact clean), which the
environment already reports in ``info["wasted"]``.

Outputs
-------
``results/fp_robustness_episodes.csv``
    One row per episode: agent, pFP, seed, episode, return, wasted, invalid.
``results/fp_robustness_summary.csv``
    Per (agent, pFP): median and IQR of return pooled over episodes, plus mean
    wasted restorations per episode -- the exact quantities Table IV reports.

Usage
-----
    python measure_fp_robustness.py --fp 0.05 0.15 0.30 0.45 --seeds 5 --episodes 50
"""

from __future__ import annotations

import argparse
import csv
import os
import random

import numpy as np

import config
import environment
from environment import SchoolIRSEnv
from baseline_agent import StaticPlaybookAgent
from seeding import set_global_determinism


def _run_episode_rppo(model, env: SchoolIRSEnv) -> tuple[float, int, int]:
    obs, _ = env.reset()
    lstm_state = None
    ep_start = np.ones((1,), dtype=bool)
    total, wasted, invalid = 0.0, 0, 0
    done = False
    while not done:
        action, lstm_state = model.predict(
            obs[np.newaxis, :], state=lstm_state,
            episode_start=ep_start, deterministic=True,
        )
        ep_start = np.zeros((1,), dtype=bool)
        obs, reward, terminated, truncated, info = env.step(action[0])
        total += reward
        wasted += int(info.get("wasted", 0))
        invalid += int(info.get("invalid_actions", 0))
        done = bool(terminated or truncated)
    return total, wasted, invalid


def _run_episode_mlpppo(model, env: SchoolIRSEnv) -> tuple[float, int, int]:
    """Feed-forward rollout: no recurrent state to carry."""
    obs, _ = env.reset()
    total, wasted, invalid = 0.0, 0, 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        wasted += int(info.get("wasted", 0))
        invalid += int(info.get("invalid", 0))
        done = bool(terminated or truncated)
    return total, wasted, invalid


def _run_episode_playbook(agent: StaticPlaybookAgent, env: SchoolIRSEnv):
    obs, _ = env.reset()
    agent.reset()
    ep_start = np.ones((1,), dtype=bool)
    total, wasted, invalid = 0.0, 0, 0
    done = False
    while not done:
        action, _ = agent.predict(obs, episode_start=ep_start)
        ep_start = np.zeros((1,), dtype=bool)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        wasted += int(info.get("wasted", 0))
        invalid += int(info.get("invalid_actions", 0))
        done = bool(terminated or truncated)
    return total, wasted, invalid


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Re-measure the pFP robustness sweep of Table IV from checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--fp", type=float, nargs="+", default=[0.05, 0.15, 0.30, 0.45])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--agents", nargs="+",
                    default=["rppo", "mlpppo", "playbook"])
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    from sb3_contrib import RecurrentPPO

    custom_objects = {
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.2,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    ep_rows: list[dict] = []

    for fp_rate in args.fp:
        for agent_name in args.agents:
            for seed in range(args.seeds):
                set_global_determinism(seed)
                random.seed(seed)
                np.random.seed(seed)
                # Set the sweep value on both the env module and config.
                environment.FALSE_POSITIVE_RATE = fp_rate
                config.FALSE_POSITIVE_RATE = fp_rate

                env = SchoolIRSEnv()
                if agent_name == "rppo":
                    path = os.path.join(args.models_dir, "rppo_seed%d.zip" % seed)
                    if not os.path.exists(path):
                        print("  [skip] missing %s" % path)
                        continue
                    model = RecurrentPPO.load(
                        path, custom_objects=custom_objects, device="cpu")
                    runner = lambda: _run_episode_rppo(model, env)
                elif agent_name == "mlpppo":
                    path = os.path.join(args.models_dir, "mlpppo_seed%d.zip" % seed)
                    if not os.path.exists(path):
                        print("  [skip] missing %s" % path)
                        continue
                    from stable_baselines3 import PPO
                    model = PPO.load(
                        path, custom_objects=custom_objects, device="cpu")
                    runner = lambda: _run_episode_mlpppo(model, env)
                elif agent_name == "playbook":
                    agent = StaticPlaybookAgent(obs_channels=env.obs_channels)
                    runner = lambda: _run_episode_playbook(agent, env)
                else:
                    raise SystemExit("unknown agent: %s" % agent_name)

                rets, wast = [], []
                for ep in range(args.episodes):
                    r, w, iv = runner()
                    rets.append(r)
                    wast.append(w)
                    ep_rows.append({
                        "agent": agent_name, "pFP": fp_rate, "seed": seed,
                        "episode": ep, "return": r, "wasted": w, "invalid": iv,
                    })
                print("  pFP=%.2f %-9s seed=%d  median=%9.1f  wasted/ep=%6.2f"
                      % (fp_rate, agent_name, seed,
                         float(np.median(rets)), float(np.mean(wast))))

    ep_path = os.path.join(args.out_dir, "fp_robustness_episodes.csv")
    with open(ep_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "agent", "pFP", "seed", "episode", "return", "wasted", "invalid"])
        w.writeheader()
        w.writerows(ep_rows)
    print("[OK] wrote %s (%d episodes)" % (ep_path, len(ep_rows)))

    # Summary: pooled over all seeds+episodes, matching Table IV's "250 episodes/cell".
    sum_path = os.path.join(args.out_dir, "fp_robustness_summary.csv")
    print()
    print("=== SUMMARY (pooled over seeds x episodes; compare with Table IV) ===")
    print("%-9s %-6s %10s %10s %10s %8s" %
          ("agent", "pFP", "median", "IQR", "mean", "wasted/ep"))
    with open(sum_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["agent", "pFP", "n_episodes", "median_return",
                    "iqr_return", "mean_return", "sd_return", "wasted_per_ep"])
        for agent_name in args.agents:
            for fp_rate in args.fp:
                sel = [r for r in ep_rows
                       if r["agent"] == agent_name and r["pFP"] == fp_rate]
                if not sel:
                    continue
                a = np.array([r["return"] for r in sel], dtype=float)
                wz = np.array([r["wasted"] for r in sel], dtype=float)
                med = float(np.median(a))
                iqr = float(np.percentile(a, 75) - np.percentile(a, 25))
                w.writerow([agent_name, fp_rate, len(sel), "%.4f" % med,
                            "%.4f" % iqr, "%.4f" % a.mean(),
                            "%.4f" % a.std(ddof=1), "%.4f" % wz.mean()])
                print("%-9s %-6.2f %10.1f %10.1f %10.1f %8.2f"
                      % (agent_name, fp_rate, med, iqr, a.mean(), wz.mean()))
    print("[OK] wrote %s" % sum_path)


if __name__ == "__main__":
    main()
