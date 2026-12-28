"""Unified command-line entry point for training and evaluation.

Examples
--------
Train the RecurrentPPO defender for one seed::

    python run.py train --agent rppo --seed 0 --timesteps 500000

Train the memoryless MLP-PPO baseline::

    python run.py train --agent mlpppo --seed 0 --timesteps 500000

Evaluate a saved model (or the static playbook) over N episodes::

    python run.py evaluate --agent rppo --model models/rppo_seed0.zip --episodes 50
    python run.py evaluate --agent playbook --episodes 50

Every run is made deterministic via ``seeding.set_global_determinism`` and the
environment's seeded ``reset``; identical seeds reproduce identical trajectories.
"""

from __future__ import annotations

import argparse

import numpy as np

import config
from environment import SchoolIRSEnv
from baseline_agent import StaticPlaybookAgent
from seeding import set_global_determinism


def _make_env(seed: int, hosts: int = 6, mask: bool = False,
              stack: int = 1, belief: bool = False) -> SchoolIRSEnv:
    """Construct and seed a fresh environment instance.

    For ``hosts == 6`` and ``mask`` disabled the canonical environment is used;
    otherwise the scalable, optionally action-masked environment is returned.
    """
    if hosts != 6 or mask:
        from scalable_env import ScalableIRSEnv
        env = ScalableIRSEnv(n_hosts=hosts, apply_mask=mask)
    else:
        env = SchoolIRSEnv(use_belief=belief)
    if stack and stack > 1:
        from frame_stack import FlatFrameStack
        env = FlatFrameStack(env, stack)
    env.reset(seed=seed)
    return env


def _apply_sensor_overrides(args: argparse.Namespace) -> None:
    """Push --beta/--p-omit into every module that holds its own copy.

    ``environment.py`` and ``belief_estimator.py`` do ``from config import ...``,
    so they bind the values at import time. Assigning only ``config.X`` leaves them
    at their defaults and the run silently trains at the nominal operating point
    while the filename and the log claim otherwise. Must be called BEFORE the env
    is constructed.
    """
    import environment as _env_mod
    overrides = {}
    if getattr(args, "beta", None) is not None:
        overrides["INVESTIGATE_FN_RATE"] = args.beta
        overrides["FALSE_NEGATIVE_RATE"] = args.beta
    if getattr(args, "p_omit", None) is not None:
        overrides["OMISSION_RATE"] = args.p_omit
    if not overrides:
        return
    mods = [config, _env_mod]
    try:
        import belief_estimator as _be
        mods.append(_be)
    except ImportError:
        pass
    for name, value in overrides.items():
        for m in mods:
            if hasattr(m, name):
                setattr(m, name, value)
        print("  [sensor] %s = %s" % (name, value))
    # Fail loudly rather than training a mislabelled checkpoint.
    for name, value in overrides.items():
        if hasattr(_env_mod, name):
            assert getattr(_env_mod, name) == value, (
                "environment.%s did not take the override" % name)


def _apply_n_steps(params: dict, n_steps) -> None:
    """Override the rollout length, and prove it took.

    n_steps is the BPTT horizon per update, so it is the knob most directly
    implicated in the claim that recurrence is hard to optimise here.
    """
    if n_steps is None:
        return
    params["n_steps"] = int(n_steps)
    assert params["n_steps"] == int(n_steps)
    print("  [optim] n_steps = %d" % int(n_steps), flush=True)


def _apply_lr(params: dict, lr) -> None:
    """Override the learning rate, and prove it took.

    Printed in the same style as the [sensor] lines so a cluster log can be
    audited for it; an absent [optim] line means the run used the config default.
    """
    if lr is None:
        return
    params["learning_rate"] = float(lr)
    assert params["learning_rate"] == float(lr)
    print("  [optim] learning_rate = %g" % float(lr), flush=True)


def _run_tag(args: argparse.Namespace) -> str:
    """Suffix encoding any non-default sensor/stack setting.

    Without this, `train --p-omit 0.3` writes models/rppo_seed0.zip and destroys
    the nominal checkpoint that every published number depends on.
    """
    tag = ""
    b = getattr(args, "beta", None)
    o = getattr(args, "p_omit", None)
    k = getattr(args, "stack", 1) or 1
    if o:
        tag += "_pomit%g" % o
    if b:
        tag += "_beta%g" % b
    if k > 1:
        tag += "_stack%d" % k
    if getattr(args, "belief", False):
        tag += "_belief"
    lr = getattr(args, "lr", None)
    if lr:
        tag += "_lr%g" % lr
    if getattr(args, "cell", "lstm") == "gru":
        tag += "_gru"
    ns = getattr(args, "n_steps", None)
    if ns:
        tag += "_ns%d" % ns
    return tag


def train(args: argparse.Namespace) -> None:
    """Train one or more defender models and save them."""
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO

    num_seeds = getattr(args, "num_seeds", 1)

    for s in range(args.seed, args.seed + num_seeds):
        if num_seeds > 1:
            print(f"\n{'='*40}\nTraining Seed {s} / {args.seed + num_seeds - 1}\n{'='*40}")
            
        set_global_determinism(s)
        # Sensor rates must be applied BEFORE the env is built.
        _apply_sensor_overrides(args)
        env = _make_env(s, getattr(args, "hosts", 6), getattr(args, "mask", False),
                        getattr(args, "stack", 1), getattr(args, "belief", False))

        if getattr(args, "mask", False):
            # Unbiased masked training: logit masking at the policy level
            if args.agent == "mlpppo":
                from sb3_contrib import MaskablePPO
                from sb3_contrib.common.wrappers import ActionMasker

                def _mask_fn(e):
                    return e.action_masks()

                env = ActionMasker(env, _mask_fn)
                model = MaskablePPO(
                    policy="MlpPolicy", env=env, verbose=1, tensorboard_log="./logs/",
                    learning_rate=config.MLP_PPO_PARAMS["learning_rate"],
                    n_steps=config.MLP_PPO_PARAMS["n_steps"],
                    batch_size=config.MLP_PPO_PARAMS["batch_size"],
                    n_epochs=config.MLP_PPO_PARAMS["n_epochs"],
                    gamma=config.MLP_PPO_PARAMS["gamma"],
                    gae_lambda=config.MLP_PPO_PARAMS["gae_lambda"],
                    clip_range=config.MLP_PPO_PARAMS["clip_range"],
                    ent_coef=config.MLP_PPO_PARAMS["ent_coef"],
                    seed=s,
                )
                model.learn(total_timesteps=args.timesteps, progress_bar=True)
                out = args.out if (args.out and num_seeds == 1) else f"models/{args.agent}_maskppo_n{getattr(args,'hosts',6)}{_run_tag(args)}_seed{s}.zip"
                model.save(out)
                print(f"Saved model to {out}")
                continue
            elif args.agent == "rppo":
                from sb3_contrib import RecurrentPPO
                from masked_recurrent_policy import MaskedRecurrentActorCriticPolicy

                params = dict(config.RPPO_PARAMS)
                params["seed"] = s
                params["policy"] = MaskedRecurrentActorCriticPolicy
                model = RecurrentPPO(
                    env=env,
                    verbose=1,
                    tensorboard_log="./logs/",
                    **params
                )
                model.learn(total_timesteps=args.timesteps, progress_bar=True)
                out = args.out if (args.out and num_seeds == 1) else f"models/{args.agent}_maskppo_n{getattr(args,'hosts',6)}{_run_tag(args)}_seed{s}.zip"
                model.save(out)
                print(f"Saved model to {out}")
                continue

        if args.agent == "rppo":
            params = dict(config.RPPO_PARAMS)
            params["seed"] = s
            _apply_lr(params, getattr(args, "lr", None))
            _apply_n_steps(params, getattr(args, "n_steps", None))
            if getattr(args, "cell", "lstm") == "gru":
                from gru_policy import GRUActorCriticPolicy
                params["policy"] = GRUActorCriticPolicy
                print("  [arch] recurrent cell = GRU", flush=True)
            model = RecurrentPPO(env=env, verbose=1, tensorboard_log="./logs/", **params)
        elif args.agent == "mlpppo":
            params = dict(config.MLP_PPO_PARAMS)
            params["seed"] = s
            _apply_lr(params, getattr(args, "lr", None))
            _apply_n_steps(params, getattr(args, "n_steps", None))
            model = PPO(env=env, verbose=1, tensorboard_log="./logs/", **params)
        else:  # pragma: no cover - argparse restricts choices
            raise ValueError(f"Unknown trainable agent: {args.agent}")

        model.learn(total_timesteps=args.timesteps, progress_bar=True)
        hosts_suffix = f"_n{getattr(args,'hosts',6)}" if getattr(args,'hosts',6) != 6 else ""
        out = args.out if (args.out and num_seeds == 1) else f"models/{args.agent}{hosts_suffix}{_run_tag(args)}_seed{s}.zip"
        model.save(out)
        print(f"Saved model to {out}")


def _evaluate_recurrent(model, env: SchoolIRSEnv, episodes: int) -> list[float]:
    """Roll out a recurrent policy with correct LSTM-state handling."""
    rewards: list[float] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        lstm_state = None
        ep_start = np.ones((1,), dtype=bool)
        ep_reward, done = 0.0, False
        while not done:
            action, lstm_state = model.predict(
                obs[np.newaxis, :],
                state=lstm_state,
                episode_start=ep_start,
                deterministic=True,
            )
            ep_start = np.zeros((1,), dtype=bool)
            obs, reward, terminated, truncated, _ = env.step(action[0])
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    return rewards


def _evaluate_maskable(model, env, episodes: int) -> list[float]:
    """Roll out a MaskablePPO policy with action_masks correctly supplied.

    This function MUST be used instead of ``_evaluate_simple`` whenever the
    model is a ``MaskablePPO`` instance; omitting the mask causes the argmax
    to select invalid actions (non-alerting hosts), producing large accumulated
    penalties at scale (N >= 16).
    """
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


def _evaluate_playbook(agent: StaticPlaybookAgent, env: SchoolIRSEnv, episodes: int) -> list[float]:
    """Roll out the static playbook agent."""
    rewards: list[float] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        agent.reset()
        ep_start = np.ones((1,), dtype=bool)
        ep_reward, done = 0.0, False
        while not done:
            action, _ = agent.predict(obs, episode_start=ep_start)
            ep_start = np.zeros((1,), dtype=bool)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    return rewards


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate one or more models or the playbook and print mean +/- SD reward."""
    num_seeds = getattr(args, "num_seeds", 1)
    all_rewards = []

    if num_seeds > 1:
        print(f"\nEvaluating {num_seeds} seeds...")

    _apply_sensor_overrides(args)

    for s in range(args.seed, args.seed + num_seeds):
        set_global_determinism(s)
        env = _make_env(s, getattr(args, "hosts", 6), getattr(args, "mask", False),
                        getattr(args, "stack", 1), getattr(args, "belief", False))

        if getattr(args, "mask", False):
            model_path = args.model if (args.model and num_seeds == 1) else f"models/{args.agent}_maskppo_n{getattr(args,'hosts',6)}{_run_tag(args)}_seed{s}.zip"
            if args.agent == "mlpppo":
                from sb3_contrib import MaskablePPO
                from sb3_contrib.common.wrappers import ActionMasker
                model = MaskablePPO.load(model_path)
                # IMPORTANT: env must expose action_masks() for _evaluate_maskable
                # Wrap with ActionMasker if not already wrapped
                if not hasattr(env, 'action_masks'):
                    env = ActionMasker(env, lambda e: e.action_masks())
                rewards = _evaluate_maskable(model, env, args.episodes)
            elif args.agent == "rppo":
                from sb3_contrib import RecurrentPPO
                from masked_recurrent_policy import MaskedRecurrentActorCriticPolicy
                model = RecurrentPPO.load(
                    model_path,
                    custom_objects={"policy_class": MaskedRecurrentActorCriticPolicy}
                )
                rewards = _evaluate_recurrent(model, env, args.episodes)
        elif args.agent == "playbook":
            agent = StaticPlaybookAgent(obs_channels=env.obs_channels)
            rewards = _evaluate_playbook(agent, env, args.episodes)
        elif args.agent == "rppo":
            from sb3_contrib import RecurrentPPO
            hosts_suffix = f"_n{getattr(args,'hosts',6)}" if getattr(args,'hosts',6) != 6 else ""
            model_path = args.model if (args.model and num_seeds == 1) else f"models/rppo{hosts_suffix}{_run_tag(args)}_seed{s}.zip"
            model = RecurrentPPO.load(model_path)
            rewards = _evaluate_recurrent(model, env, args.episodes)
        elif args.agent == "mlpppo":
            from stable_baselines3 import PPO
            hosts_suffix = f"_n{getattr(args,'hosts',6)}" if getattr(args,'hosts',6) != 6 else ""
            model_path = args.model if (args.model and num_seeds == 1) else f"models/mlpppo{hosts_suffix}{_run_tag(args)}_seed{s}.zip"
            model = PPO.load(model_path)
            rewards = _evaluate_simple(model, env, args.episodes)
        else:  # pragma: no cover
            raise ValueError(f"Unknown agent: {args.agent}")
            
        seed_arr = np.asarray(rewards, dtype=np.float64)
        if num_seeds > 1:
            print(f"  > Seed {s} | reward_mean: {seed_arr.mean():.2f} | reward_sd: {seed_arr.std(ddof=1):.2f}")

        all_rewards.extend(rewards)

    arr = np.asarray(all_rewards, dtype=np.float64)
    print(f"\n{'='*60}")
    print(
        f"[OVERALL RESULTS] agent={args.agent} seeds={num_seeds} episodes_per_seed={args.episodes}\n"
        f"Total Reward Mean: {arr.mean():.2f}\n"
        f"Total Reward SD:   {arr.std(ddof=1):.2f}"
    )
    print(f"{'='*60}\n")


def _evaluate_simple(model, env: SchoolIRSEnv, episodes: int) -> list[float]:
    """Roll out a feed-forward (non-recurrent), non-masked policy.

    .. warning::
        Do NOT use this function for ``MaskablePPO`` models at scale (N >= 16).
        Use :func:`_evaluate_maskable` instead, which correctly supplies
        ``action_masks`` to ``model.predict()``.
    """
    rewards: list[float] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    return rewards


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(description="IRS-RL training/evaluation driver.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a defender model.")
    p_train.add_argument("--agent", choices=["rppo", "mlpppo"], required=True)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--num-seeds", type=int, default=1, help="Number of sequential seeds to train")
    p_train.add_argument("--timesteps", type=int, default=config.TOTAL_TIMESTEPS)
    p_train.add_argument("--out", type=str, default="")
    p_train.add_argument("--hosts", type=int, default=6)
    p_train.add_argument("--mask", action="store_true")
    p_train.add_argument("--beta", type=float, default=None,
                         help="investigation false-negative rate in [0,1)")
    p_train.add_argument("--p-omit", type=float, default=None, dest="p_omit",
                         help="alert omission rate for compromised hosts in [0,1)")
    p_train.add_argument("--cell", choices=["lstm", "gru"], default="lstm",
                         help="recurrent cell for --agent rppo")
    p_train.add_argument("--n-steps", type=int, default=None, dest="n_steps",
                         help="override the rollout length (BPTT horizon)")
    p_train.add_argument("--lr", type=float, default=None,
                         help="override the agent learning rate "
                              "(default: config.*_PPO_PARAMS)")
    p_train.add_argument("--stack", type=int, default=1,
                         help="stack the last k observations (memory without "
                              "recurrence; k=1 disables)")
    p_train.add_argument("--belief", action="store_true",
                         help="feed the Bayesian posterior as a 4th observation "
                              "channel (upper-bound baseline)")
    p_train.set_defaults(func=train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a model or the playbook.")
    p_eval.add_argument("--agent", choices=["rppo", "mlpppo", "playbook"], required=True)
    p_eval.add_argument("--model", type=str, default="")
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.add_argument("--num-seeds", type=int, default=1, help="Number of sequential seeds to evaluate")
    p_eval.add_argument("--episodes", type=int, default=config.BENCHMARK_EPISODES)
    p_eval.add_argument("--hosts", type=int, default=6)
    p_eval.add_argument("--mask", action="store_true")
    p_eval.add_argument("--beta", type=float, default=None)
    p_eval.add_argument("--p-omit", type=float, default=None, dest="p_omit",
                        help="alert omission rate for compromised hosts in [0,1)")
    p_eval.add_argument("--cell", choices=["lstm", "gru"], default="lstm",
                        help="must match the value used at training time")
    p_eval.add_argument("--n-steps", type=int, default=None, dest="n_steps",
                        help="must match the value used at training time")
    p_eval.add_argument("--lr", type=float, default=None,
                        help="must match the value used at training time "
                             "(selects the checkpoint name)")
    p_eval.add_argument("--stack", type=int, default=1,
                        help="must match the value used at training time")
    p_eval.add_argument("--belief", action="store_true",
                        help="must match the value used at training time")
    p_eval.set_defaults(func=evaluate)
    return parser


def main() -> None:
    """Parse arguments and dispatch to the selected sub-command."""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
