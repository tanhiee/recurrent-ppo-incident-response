"""Canonical single-source evaluation script.

Evaluates all scalable models (N=16 and N=24) across 10 seeds with exactly 50 episodes per seed.
Produces unified stats (Mean, SD, Median, IQR) and per-seed breakdowns into results/canonical_eval_50ep.json.
This ensures 100% consistency between table numbers and text numbers.
"""

import os
import json
import numpy as np
from sb3_contrib import MaskablePPO, RecurrentPPO
from sb3_contrib.common.wrappers import ActionMasker

import config
from scalable_env import ScalableIRSEnv
from baseline_agent import StaticPlaybookAgent
from masked_recurrent_policy import MaskedRecurrentActorCriticPolicy
from run import _evaluate_recurrent, _evaluate_playbook

EPISODES = 50
SEEDS = list(range(10))

CUSTOM_OBJS = {
    "clip_range": lambda _: 0.2,
    "lr_schedule": lambda _: 5e-4,
}

def _evaluate_maskable_correct(model, env, episodes: int) -> list[float]:
    rewards: list[float] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        ep_reward, done = 0.0, False
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    return rewards

def calc_stats(arr):
    a = np.array(arr, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)),
        "median": float(np.median(a)),
        "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "per_seed_means": [float(x) for x in a]
    }

def main():
    config.USE_BELIEF_CHANNEL = False
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    
    results = {}
    
    for N in [16, 24]:
        print(f"\n=================== EVALUATING N={N} (50 EPISODES/SEED) ===================", flush=True)
        results[f"N{N}"] = {}
        
        # 1. Playbook
        print(f"  Evaluating Static Playbook N={N}...", flush=True)
        pb_seed_means = []
        for s in SEEDS:
            env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
            agent = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=env.n_hosts)
            r = _evaluate_playbook(agent, env, episodes=EPISODES)
            env.close()
            pb_seed_means.append(np.mean(r))
        results[f"N{N}"]["playbook"] = calc_stats(pb_seed_means)
        print(f"    Playbook N={N}: Mean={results[f'N{N}']['playbook']['mean']:.1f} +/- {results[f'N{N}']['playbook']['std']:.1f} | Med={results[f'N{N}']['playbook']['median']:.1f} [IQR={results[f'N{N}']['playbook']['iqr']:.1f}]", flush=True)

        # 2. MaskablePPO / MLP-PPO
        print(f"  Evaluating MaskablePPO N={N}...", flush=True)
        mlp_seed_means = []
        for s in SEEDS:
            mpath = f"models/mlpppo_maskppo_n{N}_seed{s}.zip"
            if not os.path.exists(mpath):
                print(f"    Model missing: {mpath}", flush=True)
                continue
            env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
            env = ActionMasker(env, lambda e: e.action_masks())
            objs = dict(CUSTOM_OBJS)
            model = MaskablePPO.load(mpath, custom_objects=objs)
            r = _evaluate_maskable_correct(model, env, episodes=EPISODES)
            env.close()
            mlp_seed_means.append(np.mean(r))
        results[f"N{N}"]["maskable_ppo"] = calc_stats(mlp_seed_means)
        print(f"    MaskablePPO N={N}: Mean={results[f'N{N}']['maskable_ppo']['mean']:.1f} +/- {results[f'N{N}']['maskable_ppo']['std']:.1f} | Med={results[f'N{N}']['maskable_ppo']['median']:.1f} [IQR={results[f'N{N}']['maskable_ppo']['iqr']:.1f}]", flush=True)

        # 3. Masked RPPO / RecurrentPPO
        print(f"  Evaluating Masked RPPO N={N}...", flush=True)
        rppo_seed_means = []
        for s in SEEDS:
            mpath = f"models/rppo_maskppo_n{N}_seed{s}.zip"
            if not os.path.exists(mpath):
                print(f"    Model missing: {mpath}", flush=True)
                continue
            env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
            objs = dict(CUSTOM_OBJS)
            objs["policy_class"] = MaskedRecurrentActorCriticPolicy
            model = RecurrentPPO.load(mpath, custom_objects=objs)
            r = _evaluate_recurrent(model, env, episodes=EPISODES)
            env.close()
            rppo_seed_means.append(np.mean(r))
        results[f"N{N}"]["masked_rppo"] = calc_stats(rppo_seed_means)
        print(f"    Masked RPPO N={N}: Mean={results[f'N{N}']['masked_rppo']['mean']:.1f} +/- {results[f'N{N}']['masked_rppo']['std']:.1f} | Med={results[f'N{N}']['masked_rppo']['median']:.1f} [IQR={results[f'N{N}']['masked_rppo']['iqr']:.1f}]", flush=True)

    out_file = "results/canonical_eval_50ep.json"
    os.makedirs("results", exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SUCCESS] Canonical evaluation complete. Saved to {out_file}", flush=True)

if __name__ == "__main__":
    main()
