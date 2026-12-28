"""Per-seed performance report for N=16 and N=24 — identifies convergent vs failed seeds."""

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

EPISODES = 30  # more episodes per seed for stable per-seed estimate

def _evaluate_maskable_correct(model, env, episodes=30):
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


def report_per_seed(N: int, convergence_threshold: float):
    """Print per-seed results and count converged/failed seeds."""
    print(f"\n{'='*65}")
    print(f"  PER-SEED REPORT  N={N}  (threshold: {convergence_threshold:.0f})")
    print(f"{'='*65}")

    config.USE_BELIEF_CHANNEL = False

    # --- Playbook ---
    print(f"\n[Playbook N={N}]")
    env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
    agent = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=env.n_hosts)
    pb_rewards = _evaluate_playbook(agent, env, episodes=EPISODES)
    env.close()
    pb_mean = np.mean(pb_rewards)
    print(f"  Playbook:  mean={pb_mean:.1f} +/- {np.std(pb_rewards):.1f}  "
          f"median={np.median(pb_rewards):.1f}")

    # --- MaskablePPO ---
    print(f"\n[MaskablePPO N={N}]")
    mlp_data = []
    for s in range(10):
        mpath = f"models/mlpppo_maskppo_n{N}_seed{s}.zip"
        if not os.path.exists(mpath):
            print(f"  Seed {s}: NOT FOUND")
            continue
        env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
        env = ActionMasker(env, lambda e: e.action_masks())
        model = MaskablePPO.load(mpath)
        r = _evaluate_maskable_correct(model, env, episodes=EPISODES)
        env.close()
        sm = np.mean(r)
        converged = "V CONVERGED" if sm >= convergence_threshold else "X FAILED"
        print(f"  Seed {s}: mean={sm:>9.1f} +/- {np.std(r):>7.1f}  {converged}")
        mlp_data.append(sm)

    if mlp_data:
        n_conv = sum(1 for v in mlp_data if v >= convergence_threshold)
        print(f"  --> {n_conv}/{len(mlp_data)} seeds converged  "
              f"(overall mean={np.mean(mlp_data):.1f}, median={np.median(mlp_data):.1f})")

    # --- Masked RPPO ---
    print(f"\n[Masked RPPO N={N}]")
    rppo_data = []
    for s in range(10):
        mpath = f"models/rppo_maskppo_n{N}_seed{s}.zip"
        if not os.path.exists(mpath):
            print(f"  Seed {s}: NOT FOUND")
            continue
        env = ScalableIRSEnv(n_hosts=N, use_belief=False, apply_mask=False)
        model = RecurrentPPO.load(
            mpath,
            custom_objects={"policy_class": MaskedRecurrentActorCriticPolicy}
        )
        r = _evaluate_recurrent(model, env, episodes=EPISODES)
        env.close()
        sm = np.mean(r)
        converged = "V CONVERGED" if sm >= convergence_threshold else "X FAILED"
        print(f"  Seed {s}: mean={sm:>9.1f} +/- {np.std(r):>7.1f}  {converged}")
        rppo_data.append(sm)

    if rppo_data:
        n_conv = sum(1 for v in rppo_data if v >= convergence_threshold)
        print(f"  --> {n_conv}/{len(rppo_data)} seeds converged  "
              f"(overall mean={np.mean(rppo_data):.1f}, median={np.median(rppo_data):.1f})")

    return {"playbook_mean": pb_mean}


if __name__ == "__main__":
    # Use ~50% of playbook as convergence threshold
    # N=16: playbook~5709 → threshold 2500
    # N=24: playbook~11225 → threshold 5000
    report_per_seed(N=16, convergence_threshold=2500.0)
    report_per_seed(N=24, convergence_threshold=5000.0)
