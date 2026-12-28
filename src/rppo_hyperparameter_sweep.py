"""Hyperparameter sweep for Recurrent PPO on N=6.

Addresses reviewer requirement:
"Tinh chỉnh siêu tham số riêng cho Recurrent PPO (tốc độ học, hệ số entropy, độ dài rollout)
 và báo cáo cả cấu hình tốt nhất."

Sweeps over:
  - lr in [1e-4, 3e-4, 5e-4]
  - ent_coef in [0.0, 0.01]
  - n_steps in [128, 256]
Evaluates trained models across 30 episodes, reporting mean and median return.
Outputs results to results/rppo_hyperparameter_sweep.json.
"""

import os
import json
import argparse
import itertools
import numpy as np
from sb3_contrib import RecurrentPPO

import config
from environment import SchoolIRSEnv
from run import _apply_sensor_overrides, _evaluate_recurrent
from seeding import set_global_determinism


def evaluate_model(model, episodes=30):
    env = SchoolIRSEnv()
    rewards = _evaluate_recurrent(model, env, episodes=episodes)
    env.close()
    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards, ddof=1)),
        "median": float(np.median(rewards)),
        "iqr": float(np.percentile(rewards, 75) - np.percentile(rewards, 25)),
    }


def main():
    parser = argparse.ArgumentParser(description="Recurrent PPO Hyperparameter Sweep")
    parser.add_argument("--timesteps", type=int, default=500000, help="Training steps per config")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sweep")
    parser.add_argument("--eval-episodes", type=int, default=30, help="Episodes for evaluation")
    parser.add_argument("--out", type=str, default="results/rppo_hyperparameter_sweep.json")
    parser.add_argument("--config-id", type=int, default=-1, help="If >= 0, run only this config index")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.makedirs("models/hparam_sweep", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    grid = {
        "learning_rate": [1e-4, 3e-4, 5e-4],
        "ent_coef": [0.0, 0.01],
        "n_steps": [128, 256],
    }
    keys = list(grid.keys())
    combinations = [dict(zip(keys, prod)) for prod in itertools.product(*grid.values())]

    if args.config_id >= 0:
        configs_to_run = [(args.config_id, combinations[args.config_id])]
    else:
        configs_to_run = list(enumerate(combinations))

    results = {}
    if os.path.exists(args.out):
        try:
            with open(args.out, "r") as f:
                results = json.load(f)
        except Exception:
            results = {}

    for idx, cfg in configs_to_run:
        tag = f"lr{cfg['learning_rate']}_ent{cfg['ent_coef']}_steps{cfg['n_steps']}_seed{args.seed}"
        model_path = f"models/hparam_sweep/rppo_{tag}.zip"
        print(f"\n================ Running Config {idx + 1}/{len(combinations)}: {tag} ================", flush=True)

        set_global_determinism(args.seed)
        env = SchoolIRSEnv()

        params = dict(config.RPPO_PARAMS)
        params["learning_rate"] = cfg["learning_rate"]
        params["ent_coef"] = cfg["ent_coef"]
        params["n_steps"] = cfg["n_steps"]
        params["seed"] = args.seed

        model = RecurrentPPO(env=env, verbose=1, tensorboard_log="./logs/hparam_sweep/", **params)
        model.learn(total_timesteps=args.timesteps, progress_bar=False)
        model.save(model_path)
        print(f"Saved model to {model_path}", flush=True)

        stats = evaluate_model(model, episodes=args.eval_episodes)
        print(f"Result {tag}: Mean={stats['mean']:.1f} +/- {stats['std']:.1f} | Med={stats['median']:.1f} [IQR={stats['iqr']:.1f}]", flush=True)

        results[tag] = {
            "config_id": idx,
            "params": cfg,
            "seed": args.seed,
            "timesteps": args.timesteps,
            "eval_stats": stats,
            "model_path": model_path,
        }

        # Update JSON incrementally
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\n[DONE] Sweep finished. Results saved to {args.out}")


if __name__ == "__main__":
    main()
