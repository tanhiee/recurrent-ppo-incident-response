"""Fast parallel script to evaluate all trained models and baseline playbook at N=16 and N=24.

Outputs the LaTeX code for Table VII (tab:scale) based on trained seeds.
"""

import os
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from sb3_contrib import MaskablePPO, RecurrentPPO
from sb3_contrib.common.wrappers import ActionMasker

import config
from scalable_env import ScalableIRSEnv
from baseline_agent import StaticPlaybookAgent
from masked_recurrent_policy import MaskedRecurrentActorCriticPolicy
from run import _evaluate_simple, _evaluate_recurrent, _evaluate_playbook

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

def _eval_single_seed(agent_type: str, hosts: int, seed: int, episodes: int) -> float:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    config.USE_BELIEF_CHANNEL = False
    
    if agent_type == "playbook":
        env = ScalableIRSEnv(n_hosts=hosts, use_belief=False, apply_mask=False)
        agent = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=env.n_hosts)
        rewards = _evaluate_playbook(agent, env, episodes)
        env.close()
        return float(np.mean(rewards))
    elif agent_type == "mlpppo":
        env = ScalableIRSEnv(n_hosts=hosts, use_belief=False, apply_mask=False)
        def _mask_fn(e):
            return e.action_masks()
        env = ActionMasker(env, _mask_fn)
        model_path = f"models/mlpppo_maskppo_n{hosts}_seed{seed}.zip"
        if not os.path.exists(model_path):
            return float("nan")
        model = MaskablePPO.load(model_path)
        rewards = _evaluate_maskable_correct(model, env, episodes)
        env.close()
        return float(np.mean(rewards))
    elif agent_type == "rppo":
        env = ScalableIRSEnv(n_hosts=hosts, use_belief=False, apply_mask=False)
        model_path = f"models/rppo_maskppo_n{hosts}_seed{seed}.zip"
        if not os.path.exists(model_path):
            return float("nan")
        model = RecurrentPPO.load(
            model_path,
            custom_objects={"policy_class": MaskedRecurrentActorCriticPolicy}
        )
        rewards = _evaluate_recurrent(model, env, episodes)
        env.close()
        return float(np.mean(rewards))
    return float("nan")

def evaluate_group(agent_type: str, hosts: int, episodes: int, seeds: int, workers: int) -> dict:
    print(f"Evaluating {agent_type} at N={hosts} across {seeds} seeds in parallel...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_eval_single_seed, agent_type, hosts, s, episodes)
            for s in range(seeds)
        ]
        results = [f.result() for f in futures]
    valid_results = np.array([r for r in results if not np.isnan(r)])
    if len(valid_results) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "median": float("nan"), "iqr": float("nan"), "raw": []}
    
    q75, q25 = np.percentile(valid_results, [75, 25])
    return {
        "mean": float(np.mean(valid_results)),
        "sd": float(np.std(valid_results, ddof=1)) if len(valid_results) > 1 else 0.0,
        "median": float(np.median(valid_results)),
        "iqr": float(q75 - q25),
        "raw": valid_results.tolist(),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    
    results = {}
    
    # Evaluate for N=16 and N=24
    for N in [16, 24]:
        results[N] = {}
        results[N]["playbook"] = evaluate_group("playbook", N, args.episodes, args.seeds, args.workers)
        results[N]["mlpppo"]   = evaluate_group("mlpppo", N, args.episodes, args.seeds, args.workers)
        results[N]["rppo"]     = evaluate_group("rppo", N, args.episodes, args.seeds, args.workers)
        
    print("\n" + "="*70)
    print("EVALUATION COMPLETE - LATEX TABLE VII CODE (Mean ± SD)")
    print("="*70)
    print(f"$N{{=}}6$ (base) & $3208.6\\pm 1354.5$ & $4381.9\\pm 392.4$ & $4597.8\\pm 9.5$ \\\\")
    for N in [16, 24]:
        rppo_res = results[N]["rppo"]
        mlp_res  = results[N]["mlpppo"]
        pb_res   = results[N]["playbook"]
        
        rppo_str = f"${rppo_res['mean']:.1f}\\pm {rppo_res['sd']:.1f}$" if not np.isnan(rppo_res['mean']) else "---"
        mlp_str  = f"${mlp_res['mean']:.1f}\\pm {mlp_res['sd']:.1f}$" if not np.isnan(mlp_res['mean']) else "---"
        pb_str   = f"${pb_res['mean']:.1f}\\pm {pb_res['sd']:.1f}$" if not np.isnan(pb_res['mean']) else "---"
        
        print(f"$N{{=}}{N}$ & {rppo_str} & {mlp_str} & {pb_str} \\\\")
        
    print("\n" + "="*70)
    print("EVALUATION COMPLETE - LATEX TABLE VII CODE (Median [IQR])")
    print("="*70)
    for N in [16, 24]:
        rppo_res = results[N]["rppo"]
        mlp_res  = results[N]["mlpppo"]
        pb_res   = results[N]["playbook"]
        
        rppo_str = f"${rppo_res['median']:.1f}\\ [{rppo_res['iqr']:.1f}]$" if not np.isnan(rppo_res['median']) else "---"
        mlp_str  = f"${mlp_res['median']:.1f}\\ [{mlp_res['iqr']:.1f}]$" if not np.isnan(mlp_res['median']) else "---"
        pb_str   = f"${pb_res['median']:.1f}\\ [{pb_res['iqr']:.1f}]$" if not np.isnan(pb_res['median']) else "---"
        
        print(f"$N{{=}}{N}$ & {rppo_str} & {mlp_str} & {pb_str} \\\\")
    print("="*70)

if __name__ == "__main__":
    main()
