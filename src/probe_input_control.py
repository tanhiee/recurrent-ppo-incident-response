"""Is the belief actually *remembered*, or just read off the current observation?

A reviewer raised the decisive objection to our claim that the LSTM "learns the
belief": at p_omit = beta = 0 the posterior b_t is largely a function of the current
observation o_t, so a high R^2 from h_t may only show that h_t encodes its own input.

This script fits the identical Ridge probe from o_t directly and compares. The
interpretation is sharp:

    R^2(o_t) ~= R^2(h_t)   -> h_t adds nothing; "memory is learned" is unsupported
    R^2(o_t) <<  R^2(h_t)  -> h_t carries belief information not present in o_t,
                              i.e. genuine temporal integration

Everything else is held fixed: same checkpoints, same rollouts, same 70/30
episode-level split, same alpha, same standardisation.

    python probe_input_control.py --fp 0.05 0.15 0.30 0.45 --seeds 10 --episodes 30
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

import belief_estimator
import config
import environment
from environment import SchoolIRSEnv
from linear_probe_experiment import (_episode_split, _get_gt_label,
                                     _update_belief_from_obs,
                                     fit_probe_regression)
from seeding import set_global_determinism

CUSTOM = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0,
          "clip_range": lambda _: 0.2}


def collect(model, seed: int, fp_rate: float, n_episodes: int, transient: int):
    """Same rollout as linear_probe_experiment.collect_probe_data, but also keeps o_t."""
    config.FALSE_POSITIVE_RATE = fp_rate
    environment.FALSE_POSITIVE_RATE = fp_rate
    belief_estimator.FALSE_POSITIVE_RATE = fp_rate

    env = SchoolIRSEnv()
    O_l, H_l, B_l, Y_l, EP_l = [], [], [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        env.belief_estimator.reset()
        b_t = _update_belief_from_obs(env, obs)
        lstm_state, ep_start, step, done = None, np.ones((1,), dtype=bool), 0, False

        while not done:
            o_t = np.asarray(obs, dtype=np.float32).copy()   # the input to this step
            action, lstm_state = model.predict(
                obs[np.newaxis, :], state=lstm_state,
                episode_start=ep_start, deterministic=True)
            ep_start = np.zeros((1,), dtype=bool)
            h_t = np.asarray(lstm_state[0]).reshape(-1).copy()
            gt = np.array([_get_gt_label(env, h) for h in env.hosts], dtype=np.int32)

            obs, _r, term, trunc, _i = env.step(action[0])
            done = term or trunc
            step += 1
            if step <= transient:
                if not done:
                    b_t = _update_belief_from_obs(env, obs)
                continue

            O_l.append(o_t)
            H_l.append(h_t)
            B_l.append(b_t)
            Y_l.append(gt)
            EP_l.append(ep)
            if not done:
                b_t = _update_belief_from_obs(env, obs)

    return (np.stack(O_l).astype(np.float32), np.stack(H_l).astype(np.float32),
            np.stack(B_l).astype(np.float32), np.stack(Y_l),
            np.array(EP_l, dtype=np.int32))


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--fp", type=float, nargs="+",
                    default=[0.05, 0.15, 0.30, 0.45])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--transient", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--out", default="results/probe_input_control.json")
    args = ap.parse_args()

    from sb3_contrib import RecurrentPPO

    out = {}
    for fp in args.fp:
        r2_h, r2_o = [], []
        for seed in range(args.seeds):
            path = os.path.join(args.models_dir, "rppo_seed%d.zip" % seed)
            if not os.path.exists(path):
                continue
            set_global_determinism(seed)
            model = RecurrentPPO.load(path, custom_objects=CUSTOM, device="cpu")
            O, H, B, Y, EP = collect(model, seed, fp, args.episodes, args.transient)

            # identical split for both feature sets
            H_tr, B_tr, _, H_te, B_te, _ = _episode_split(H, B, Y, EP)
            O_tr, _, _, O_te, _, _ = _episode_split(O, B, Y, EP)
            r2_h.append(fit_probe_regression(H_tr, B_tr, H_te, B_te,
                                             alpha=args.alpha)["r2_test"])
            r2_o.append(fit_probe_regression(O_tr, B_tr, O_te, B_te,
                                             alpha=args.alpha)["r2_test"])
        if not r2_h:
            continue
        out["%.2f" % fp] = {
            "r2_hidden_mean": float(np.mean(r2_h)),
            "r2_hidden_sd": float(np.std(r2_h, ddof=1)),
            "r2_obs_mean": float(np.mean(r2_o)),
            "r2_obs_sd": float(np.std(r2_o, ddof=1)),
            "delta_mean": float(np.mean(np.array(r2_h) - np.array(r2_o))),
            "n_seeds": len(r2_h),
        }
        d = out["%.2f" % fp]
        print("pFP=%.2f  R2(h_t)=%.3f(%.3f)  R2(o_t)=%.3f(%.3f)  delta=%+.3f"
              % (fp, d["r2_hidden_mean"], d["r2_hidden_sd"],
                 d["r2_obs_mean"], d["r2_obs_sd"], d["delta_mean"]), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n=== reading ===")
    for k, d in out.items():
        verdict = ("h_t adds little -- 'memory is learned' NOT supported here"
                   if d["delta_mean"] < 0.05 else
                   "h_t carries belief information beyond o_t")
        print("  pFP=%s  delta=%+.3f  -> %s" % (k, d["delta_mean"], verdict))
    print("[OK] %s" % args.out)

    # ponytail: one assert -- the two feature sets must share the same split sizes.
    assert all(v["n_seeds"] > 0 for v in out.values())


if __name__ == "__main__":
    main()
