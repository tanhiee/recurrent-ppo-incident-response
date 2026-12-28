"""Script to evaluate all trained models and baseline playbook at N=16 and N=24.

Outputs the LaTeX code for Table VII (tab:scale) based on the trained seeds.
"""

import os
import argparse
import numpy as np
from sb3_contrib import MaskablePPO, RecurrentPPO
from sb3_contrib.common.wrappers import ActionMasker

import config
from scalable_env import ScalableIRSEnv
from baseline_agent import StaticPlaybookAgent
from masked_recurrent_policy import MaskedRecurrentActorCriticPolicy
from run import _evaluate_simple, _evaluate_recurrent, _evaluate_playbook

def evaluate_playbook(hosts: int, episodes: int = 50, seeds: int = 10) -> tuple[float, float]:
    print(f"Evaluating Playbook at N={hosts}...")
    seed_means = []
    for s in range(seeds):
        config.USE_BELIEF_CHANNEL = False
        env = ScalableIRSEnv(n_hosts=hosts, use_belief=False, apply_mask=False)
        agent = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=env.n_hosts)
        rewards = _evaluate_playbook(agent, env, episodes)
        seed_means.append(np.mean(rewards))
        env.close()
    return float(np.mean(seed_means)), float(np.std(seed_means, ddof=1))

def evaluate_mlpppo(hosts: int, episodes: int = 50, seeds: int = 10) -> tuple[float, float]:
    print(f"Evaluating MaskablePPO at N={hosts}...")
    seed_means = []
    for s in range(seeds):
        config.USE_BELIEF_CHANNEL = False
        env = ScalableIRSEnv(n_hosts=hosts, use_belief=False, apply_mask=False)
        def _mask_fn(e):
            return e.action_masks()
        env = ActionMasker(env, _mask_fn)
        
        model_path = f"models/mlpppo_maskppo_n{hosts}_seed{s}.zip"
        if not os.path.exists(model_path):
            print(f"  [WARN] Model {model_path} not found. Skipping.")
            continue
            
        model = MaskablePPO.load(model_path)
        rewards = _evaluate_simple(model, env, episodes)
        seed_means.append(np.mean(rewards))
        env.close()
    if not seed_means:
        return float('nan'), float('nan')
    return float(np.mean(seed_means)), float(np.std(seed_means, ddof=1))

def evaluate_rppo(hosts: int, episodes: int = 50, seeds: int = 10) -> tuple[float, float]:
    print(f"Evaluating Masked Recurrent PPO at N={hosts}...")
    seed_means = []
    for s in range(seeds):
        config.USE_BELIEF_CHANNEL = False
        env = ScalableIRSEnv(n_hosts=hosts, use_belief=False, apply_mask=False)
        
        model_path = f"models/rppo_maskppo_n{hosts}_seed{s}.zip"
        if not os.path.exists(model_path):
            print(f"  [WARN] Model {model_path} not found. Skipping.")
            continue
            
        model = RecurrentPPO.load(
            model_path,
            custom_objects={"policy_class": MaskedRecurrentActorCriticPolicy}
        )
        rewards = _evaluate_recurrent(model, env, episodes)
        seed_means.append(np.mean(rewards))
        env.close()
    if not seed_means:
        return float('nan'), float('nan')
    return float(np.mean(seed_means)), float(np.std(seed_means, ddof=1))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    
    results = {}
    
    # Evaluate for N=16 and N=24
    for N in [16, 24]:
        results[N] = {}
        # Playbook
        pb_m, pb_s = evaluate_playbook(N, args.episodes, args.seeds)
        results[N]["playbook"] = (pb_m, pb_s)
        
        # MLPPPO (MaskablePPO)
        mlp_m, mlp_s = evaluate_mlpppo(N, args.episodes, args.seeds)
        results[N]["mlpppo"] = (mlp_m, mlp_s)
        
        # RPPO (Masked Recurrent PPO)
        rppo_m, rppo_s = evaluate_rppo(N, args.episodes, args.seeds)
        results[N]["rppo"] = (rppo_m, rppo_s)
        
    print("\n" + "="*50)
    print("EVALUATION COMPLETE - LATEX TABLE VII CODE")
    print("="*50)
    
    # N=6 numbers from manuscript (kept for completeness or comparison)
    print(f"$N{{=}}6$ (base) & $3208.6\\pm 1354.5$ & $4381.9\\pm 392.4$ & $4597.8\\pm 9.5$ \\\\")
    
    for N in [16, 24]:
        rppo_m, rppo_s = results[N]["rppo"]
        mlp_m, mlp_s = results[N]["mlpppo"]
        pb_m, pb_s = results[N]["playbook"]
        
        rppo_str = f"${rppo_m:.1f}\\pm {rppo_s:.1f}$" if not np.isnan(rppo_m) else "---"
        mlp_str = f"${mlp_m:.1f}\\pm {mlp_s:.1f}$" if not np.isnan(mlp_m) else "---"
        pb_str = f"${pb_m:.1f}\\pm {pb_s:.1f}$" if not np.isnan(pb_m) else "---"
        
        print(f"$N{{=}}{N}$ & {rppo_str} & {mlp_str} & {pb_str} \\\\")
    print("="*50)

if __name__ == "__main__":
    main()
