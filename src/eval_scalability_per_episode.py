"""Scalability evaluation recording per-episode results for N=16 and N=24.

Outputs:
  - results/scalability_episodes.csv: All individual episodes
  - results/canonical_scalability.json: Pooled 500-episode statistics + seed-level statistics
Matches exactly the canonical protocol of Table VII (canonical_n6.json / canonical_n6_episodes.csv).
Supports command-line arguments for seeds, episodes per seed, and scale selection.
"""

import os
import csv
import json
import time
import argparse
import numpy as np
from sb3_contrib import MaskablePPO, RecurrentPPO
from sb3_contrib.common.wrappers import ActionMasker

import config
from scalable_env import ScalableIRSEnv
from baseline_agent import StaticPlaybookAgent
from masked_recurrent_policy import MaskedRecurrentActorCriticPolicy

CUSTOM_OBJS = {
    "clip_range": lambda _: 0.2,
    "lr_schedule": lambda _: 5e-4,
}


def evaluate_playbook_episodes(agent: StaticPlaybookAgent, env: ScalableIRSEnv, episodes: int):
    results = []
    for ep in range(episodes):
        obs, _ = env.reset()
        agent.reset()
        ep_start = np.ones((1,), dtype=bool)
        ep_reward = 0.0
        done = False
        while not done:
            action, _ = agent.predict(obs, episode_start=ep_start)
            ep_start = np.zeros((1,), dtype=bool)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        wasted = getattr(env, "wasted_restorations", 0)
        results.append((ep_reward, wasted))
    return results


def evaluate_maskable_episodes(model, env: ScalableIRSEnv, episodes: int):
    results = []
    for ep in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        wasted = getattr(env, "wasted_restorations", 0)
        results.append((ep_reward, wasted))
    return results


def evaluate_recurrent_episodes(model, env: ScalableIRSEnv, episodes: int):
    results = []
    for ep in range(episodes):
        obs, _ = env.reset()
        lstm_state = None
        ep_start = np.ones((1,), dtype=bool)
        ep_reward = 0.0
        done = False
        while not done:
            action, lstm_state = model.predict(
                obs[np.newaxis, :],
                state=lstm_state,
                episode_start=ep_start,
                deterministic=True,
            )
            ep_start = np.zeros((1,), dtype=bool)
            obs, reward, terminated, truncated, info = env.step(action[0])
            ep_reward += reward
            done = terminated or truncated
        wasted = getattr(env, "wasted_restorations", 0)
        results.append((ep_reward, wasted))
    return results


def summarize_episodes(ep_records, seed_means):
    returns = np.array([r[0] for r in ep_records], dtype=np.float64)
    wasted = np.array([r[1] for r in ep_records], dtype=np.float64)
    seed_means = np.array(seed_means, dtype=np.float64)

    return {
        "n_episodes": len(returns),
        # Pooled statistics (matching Table VII canonical_n6.json)
        "median": float(np.median(returns)),
        "iqr": float(np.percentile(returns, 75) - np.percentile(returns, 25)),
        "mean": float(np.mean(returns)),
        "sd": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "wasted_per_ep": float(np.mean(wasted)),
        # Seed-level statistics
        "per_seed_means": [float(x) for x in seed_means],
        "mean_of_seed_means": float(np.mean(seed_means)),
        "sd_across_seed_means": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
        "median_of_seed_means": float(np.median(seed_means)),
        "iqr_of_seed_means": float(np.percentile(seed_means, 75) - np.percentile(seed_means, 25)),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate scalability models per episode")
    parser.add_argument("--scales", type=int, nargs="+", default=[16, 24], help="Network scales N")
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per seed")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds (0 to seeds-1)")
    parser.add_argument("--out-csv", type=str, default="results/scalability_episodes.csv")
    parser.add_argument("--out-json", type=str, default="results/canonical_scalability.json")
    args = parser.parse_args()

    config.USE_BELIEF_CHANNEL = False
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.makedirs("results", exist_ok=True)

    seeds = list(range(args.seeds))
    csv_rows = []
    summary_data = {}

    start_time = time.time()

    for N in args.scales:
        print(f"\n=================== EVALUATING N={N} ({args.episodes} EPS/SEED x {args.seeds} SEEDS) ===================", flush=True)
        summary_data[f"N{N}"] = {
            "n_hosts": N,
            "masked": True,
            "episodes_per_seed": args.episodes,
            "p_fp": 0.15,
            "p_omit": 0.0,
            "beta": 0.0,
            "agents": {},
        }

        # 1. PLAYBOOK
        print(f"[{time.strftime('%H:%M:%S')}] Evaluating Playbook N={N}...", flush=True)
        pb_all_eps = []
        pb_seed_means = []
        for s in seeds:
            env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
            agent = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=env.n_hosts)
            records = evaluate_playbook_episodes(agent, env, episodes=args.episodes)
            env.close()

            pb_all_eps.extend(records)
            pb_seed_means.append(np.mean([r[0] for r in records]))
            for ep_idx, (r, w) in enumerate(records):
                csv_rows.append({"agent": "playbook", "n_hosts": N, "seed": s, "episode": ep_idx, "return": r, "wasted": w})

        summary_data[f"N{N}"]["agents"]["playbook"] = summarize_episodes(pb_all_eps, pb_seed_means)
        print(f"    Playbook N={N}: Pooled Med={summary_data[f'N{N}']['agents']['playbook']['median']:.1f} [IQR={summary_data[f'N{N}']['agents']['playbook']['iqr']:.1f}] | Mean={summary_data[f'N{N}']['agents']['playbook']['mean']:.1f} +/- {summary_data[f'N{N}']['agents']['playbook']['sd']:.1f}", flush=True)

        # 2. MASKABLE PPO
        print(f"[{time.strftime('%H:%M:%S')}] Evaluating MaskablePPO N={N}...", flush=True)
        mlp_all_eps = []
        mlp_seed_means = []
        for s in seeds:
            mpath = f"models/mlpppo_maskppo_n{N}_seed{s}.zip"
            if not os.path.exists(mpath):
                print(f"    WARNING: Checkpoint {mpath} not found!", flush=True)
                continue
            env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
            env = ActionMasker(env, lambda e: e.action_masks())
            objs = dict(CUSTOM_OBJS)
            model = MaskablePPO.load(mpath, custom_objects=objs)
            records = evaluate_maskable_episodes(model, env, episodes=args.episodes)
            env.close()

            mlp_all_eps.extend(records)
            mlp_seed_means.append(np.mean([r[0] for r in records]))
            for ep_idx, (r, w) in enumerate(records):
                csv_rows.append({"agent": "mlpppo", "n_hosts": N, "seed": s, "episode": ep_idx, "return": r, "wasted": w})

        summary_data[f"N{N}"]["agents"]["mlpppo"] = summarize_episodes(mlp_all_eps, mlp_seed_means)
        print(f"    MaskablePPO N={N}: Pooled Med={summary_data[f'N{N}']['agents']['mlpppo']['median']:.1f} [IQR={summary_data[f'N{N}']['agents']['mlpppo']['iqr']:.1f}] | Mean={summary_data[f'N{N}']['agents']['mlpppo']['mean']:.1f} +/- {summary_data[f'N{N}']['agents']['mlpppo']['sd']:.1f}", flush=True)

        # 3. MASKED RPPO
        print(f"[{time.strftime('%H:%M:%S')}] Evaluating Masked RPPO N={N}...", flush=True)
        rppo_all_eps = []
        rppo_seed_means = []
        for s in seeds:
            mpath = f"models/rppo_maskppo_n{N}_seed{s}.zip"
            if not os.path.exists(mpath):
                print(f"    WARNING: Checkpoint {mpath} not found!", flush=True)
                continue
            env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
            objs = dict(CUSTOM_OBJS)
            objs["policy_class"] = MaskedRecurrentActorCriticPolicy
            model = RecurrentPPO.load(mpath, custom_objects=objs)
            records = evaluate_recurrent_episodes(model, env, episodes=args.episodes)
            env.close()

            rppo_all_eps.extend(records)
            rppo_seed_means.append(np.mean([r[0] for r in records]))
            for ep_idx, (r, w) in enumerate(records):
                csv_rows.append({"agent": "rppo", "n_hosts": N, "seed": s, "episode": ep_idx, "return": r, "wasted": w})

        summary_data[f"N{N}"]["agents"]["rppo"] = summarize_episodes(rppo_all_eps, rppo_seed_means)
        print(f"    Masked RPPO N={N}: Pooled Med={summary_data[f'N{N}']['agents']['rppo']['median']:.1f} [IQR={summary_data[f'N{N}']['agents']['rppo']['iqr']:.1f}] | Mean={summary_data[f'N{N}']['agents']['rppo']['mean']:.1f} +/- {summary_data[f'N{N}']['agents']['rppo']['sd']:.1f}", flush=True)

    # Write CSV
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "n_hosts", "seed", "episode", "return", "wasted"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\n[SAVED] Per-episode CSV saved to {args.out_csv} ({len(csv_rows)} rows)")

    # Write JSON
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"[SAVED] Canonical scalability summary saved to {args.out_json}")
    print(f"Elapsed total time: {(time.time() - start_time) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
