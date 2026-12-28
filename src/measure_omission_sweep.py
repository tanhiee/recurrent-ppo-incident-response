"""Sweep the alert-omission rate p_omit and test whether temporal memory pays off.

Motivation
----------
With ``p_omit = 0`` every compromised host alerts, so a stateless playbook
("alert -> investigate -> restore") observes every compromise and is close to
optimal; this is why the recurrent agent does not beat it in the nominal regime.
Raising ``p_omit`` breaks that guarantee: a compromised host can stay silent, and
recovering it requires remembering that the host was previously suspicious --
precisely the capability an LSTM policy is supposed to provide and a memoryless
policy is not.

This script therefore tests the paper's central question directly: does the gap
between the recurrent policy and the stateless playbook move in favour of memory
as omission increases? It also supplies the second axis of the noise model
``g(p_FP, p_omit, D)``, which was previously validated only along ``p_FP``.

Protocol
--------
The trained checkpoints were trained at ``p_omit = 0``, so this is an
out-of-distribution robustness evaluation -- the same design as the existing
``p_FP`` sweep -- and no retraining is performed. ``p_FP`` is held at its nominal
value throughout so that ``p_omit`` is the only quantity varying.

Outputs
-------
``results/omission_episodes.csv``   one row per episode
``results/omission_summary.csv``    per (agent, p_omit) median/IQR/mean + deltas

Usage
-----
    python measure_omission_sweep.py --p_omit 0.0 0.1 0.2 0.3 0.4 0.5 \
        --seeds 10 --episodes 20 --p_fp 0.15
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


def _episode_recurrent(model, env: SchoolIRSEnv):
    obs, _ = env.reset()
    lstm_state = None
    ep_start = np.ones((1,), dtype=bool)
    total, wasted, missed = 0.0, 0, 0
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
        missed += int(info.get("true_compromised", 0))
        done = bool(terminated or truncated)
    return total, wasted, missed


def _episode_feedforward(model, env: SchoolIRSEnv):
    obs, _ = env.reset()
    total, wasted, missed = 0.0, 0, 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        wasted += int(info.get("wasted", 0))
        missed += int(info.get("true_compromised", 0))
        done = bool(terminated or truncated)
    return total, wasted, missed


def _episode_playbook(agent: StaticPlaybookAgent, env: SchoolIRSEnv):
    obs, _ = env.reset()
    agent.reset()
    ep_start = np.ones((1,), dtype=bool)
    total, wasted, missed = 0.0, 0, 0
    done = False
    while not done:
        action, _ = agent.predict(obs, episode_start=ep_start)
        ep_start = np.zeros((1,), dtype=bool)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        wasted += int(info.get("wasted", 0))
        missed += int(info.get("true_compromised", 0))
        done = bool(terminated or truncated)
    return total, wasted, missed


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Sweep p_omit and test whether temporal memory helps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--p_omit", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--p_fp", type=float, default=0.15,
                    help="held fixed so p_omit is the only varying quantity")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--agents", nargs="+",
                    default=["playbook", "rppo", "mlpppo"])
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO

    custom_objects = {
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.2,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    ep_rows: list[dict] = []

    for p_omit in args.p_omit:
        for agent_name in args.agents:
            for seed in range(args.seeds):
                set_global_determinism(seed)
                random.seed(seed)
                np.random.seed(seed)
                # Apply the sweep on the module the env actually reads.
                environment.FALSE_POSITIVE_RATE = args.p_fp
                environment.OMISSION_RATE = p_omit
                config.FALSE_POSITIVE_RATE = args.p_fp
                config.OMISSION_RATE = p_omit

                env = SchoolIRSEnv()

                if agent_name == "rppo":
                    path = os.path.join(args.models_dir, "rppo_seed%d.zip" % seed)
                    if not os.path.exists(path):
                        continue
                    model = RecurrentPPO.load(
                        path, custom_objects=custom_objects, device="cpu")
                    run = lambda: _episode_recurrent(model, env)
                elif agent_name == "mlpppo":
                    path = os.path.join(args.models_dir, "mlpppo_seed%d.zip" % seed)
                    if not os.path.exists(path):
                        continue
                    model = PPO.load(path, custom_objects=custom_objects, device="cpu")
                    run = lambda: _episode_feedforward(model, env)
                elif agent_name == "playbook":
                    agent = StaticPlaybookAgent(obs_channels=env.obs_channels)
                    run = lambda: _episode_playbook(agent, env)
                else:
                    raise SystemExit("unknown agent %s" % agent_name)

                for ep in range(args.episodes):
                    r, w, mc = run()
                    ep_rows.append({
                        "agent": agent_name, "p_omit": p_omit, "p_fp": args.p_fp,
                        "seed": seed, "episode": ep, "return": r,
                        "wasted": w, "compromised_steps": mc,
                    })
            sel = [x for x in ep_rows
                   if x["agent"] == agent_name and x["p_omit"] == p_omit]
            if sel:
                a = np.array([x["return"] for x in sel], float)
                print("  p_omit=%.2f %-9s n=%4d  median=%9.1f  mean=%9.1f"
                      % (p_omit, agent_name, len(sel),
                         float(np.median(a)), float(a.mean())))

    ep_path = os.path.join(args.out_dir, "omission_episodes.csv")
    with open(ep_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "agent", "p_omit", "p_fp", "seed", "episode",
            "return", "wasted", "compromised_steps"])
        w.writeheader()
        w.writerows(ep_rows)
    print("[OK] wrote %s (%d episodes)" % (ep_path, len(ep_rows)))

    # ---- summary + the decisive comparison -------------------------------
    def stats(agent, p_omit):
        sel = [x for x in ep_rows
               if x["agent"] == agent and x["p_omit"] == p_omit]
        if not sel:
            return None
        a = np.array([x["return"] for x in sel], float)
        return {
            "n": len(sel),
            "median": float(np.median(a)),
            "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
            "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)),
        }

    sum_path = os.path.join(args.out_dir, "omission_summary.csv")
    with open(sum_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["agent", "p_omit", "n_episodes", "median", "iqr", "mean", "sd"])
        for agent_name in args.agents:
            for p_omit in args.p_omit:
                s = stats(agent_name, p_omit)
                if s:
                    w.writerow([agent_name, p_omit, s["n"], "%.4f" % s["median"],
                                "%.4f" % s["iqr"], "%.4f" % s["mean"], "%.4f" % s["sd"]])

    print()
    print("=== DECISIVE COMPARISON: does memory close the gap to the playbook? ===")
    print("%-8s %12s %12s %12s %14s" %
          ("p_omit", "playbook", "RPPO(LSTM)", "MLP-PPO", "RPPO-playbook"))
    for p_omit in args.p_omit:
        pb = stats("playbook", p_omit)
        rp = stats("rppo", p_omit)
        mp = stats("mlpppo", p_omit)
        if not (pb and rp):
            continue
        delta = rp["median"] - pb["median"]
        print("%-8.2f %12.1f %12.1f %12s %+14.1f"
              % (p_omit, pb["median"], rp["median"],
                 ("%.1f" % mp["median"]) if mp else "n/a", delta))
    print()
    print("Reading: if RPPO-playbook becomes less negative (or turns positive) as")
    print("p_omit rises, temporal memory is demonstrably doing work that the")
    print("stateless playbook cannot. A flat or worsening gap is a clean negative")
    print("result and must be reported as such.")
    print("[OK] wrote %s" % sum_path)


if __name__ == "__main__":
    main()
