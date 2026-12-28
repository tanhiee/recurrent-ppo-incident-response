import os
import sys
import numpy as np
from sb3_contrib import MaskablePPO, RecurrentPPO
from sb3_contrib.common.wrappers import ActionMasker

import config
from scalable_env import ScalableIRSEnv
from baseline_agent import StaticPlaybookAgent
from masked_recurrent_policy import MaskedRecurrentActorCriticPolicy
from run import _evaluate_recurrent, _evaluate_playbook

def _evaluate_maskable_correct(model, env, episodes=20):
    rewards = []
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

def main():
    config.USE_BELIEF_CHANNEL = False
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    
    episodes = 15
    seeds = range(10)
    
    for N in [16, 24]:
        print(f"\n--- EVALUATING SCALE N={N} ---", flush=True)
        
        # Playbook
        env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
        agent = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=env.n_hosts)
        pb_rewards = _evaluate_playbook(agent, env, episodes=episodes)
        env.close()
        pb_mean, pb_sd = np.mean(pb_rewards), np.std(pb_rewards)
        pb_med, pb_iqr = np.median(pb_rewards), np.percentile(pb_rewards, 75) - np.percentile(pb_rewards, 25)
        print(f"Playbook N={N}: Mean={pb_mean:.1f} +/- {pb_sd:.1f} | Median={pb_med:.1f} [IQR={pb_iqr:.1f}]", flush=True)
        
        # MLP-PPO / MaskablePPO
        mlp_seed_means = []
        for s in seeds:
            mpath = f"models/mlpppo_maskppo_n{N}_seed{s}.zip"
            if os.path.exists(mpath):
                env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
                env = ActionMasker(env, lambda e: e.action_masks())
                model = MaskablePPO.load(mpath)
                r = _evaluate_maskable_correct(model, env, episodes=episodes)
                env.close()
                mlp_seed_means.append(np.mean(r))
        mlp_mean, mlp_sd = np.mean(mlp_seed_means), np.std(mlp_seed_means)
        mlp_med, mlp_iqr = np.median(mlp_seed_means), np.percentile(mlp_seed_means, 75) - np.percentile(mlp_seed_means, 25)
        print(f"MaskablePPO N={N}: Mean={mlp_mean:.1f} +/- {mlp_sd:.1f} | Median={mlp_med:.1f} [IQR={mlp_iqr:.1f}]", flush=True)
        
        # Masked Recurrent PPO
        rppo_seed_means = []
        for s in seeds:
            mpath = f"models/rppo_maskppo_n{N}_seed{s}.zip"
            if os.path.exists(mpath):
                env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
                model = RecurrentPPO.load(mpath)
                r = _evaluate_recurrent(model, env, episodes=episodes)
                env.close()
                rppo_seed_means.append(np.mean(r))
        rppo_mean, rppo_sd = np.mean(rppo_seed_means), np.std(rppo_seed_means)
        rppo_med, rppo_iqr = np.percentile(rppo_seed_means, 50), np.percentile(rppo_seed_means, 75) - np.percentile(rppo_seed_means, 25)
        print(f"Masked RPPO N={N}: Mean={rppo_mean:.1f} +/- {rppo_sd:.1f} | Median={rppo_med:.1f} [IQR={rppo_iqr:.1f}]", flush=True)

if __name__ == "__main__":
    main()
