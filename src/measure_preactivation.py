"""Measure LSTM cell pre-activation norms ||z_t|| from trained checkpoints.

Proposition 1 (Claim 2) predicts representation degradation *via saturation*: the
mechanism requires the pre-activations feeding the cell's ``tanh`` to grow large
enough that units approach the hypercube vertices and the local Jacobian
``1 - tanh^2(z)`` collapses. That antecedent is an empirical question, and this
script measures it directly so the claim can be tested rather than assumed.

For an LSTM, ``h_t = o_t * tanh(c_t)``, so the quantity entering the saturating
nonlinearity is the cell state ``c_t``; we therefore report ``z_t := c_t``.
``RecurrentPPO.predict`` returns the recurrent state as ``(hidden, cell)``, from
which ``c_t`` is read without touching any private attribute.

Reported per noise level (matching the effective-rank protocol of
``gen_fig3_empirical.py``):

  * mean and SD of ``||z_t||_2`` over all retained timesteps,
  * the 90th percentile ``||z_t||_90``,
  * the mean per-unit RMS ``||z_t|| / sqrt(d)`` and the implied local gain
    ``1 - tanh^2(rms)``, which is the quantity that must approach 0 for the
    saturation route to be operative,
  * the fraction of individual coordinates that are actually saturated
    (``|tanh(z_j)| > 0.99``).

Usage
-----
    python measure_preactivation.py --fp 0.05 0.15 0.30 0.45 --episodes 10 \
        --transient 20 --csv results/preactivation_empirical.csv
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np

import config
import environment
from environment import SchoolIRSEnv
from seeding import set_global_determinism

SAT_THRESHOLD = 0.99  # |tanh(z_j)| above this counts as a saturated coordinate


def _rollout_cell_states(
    model,
    fp_rate: float,
    seed: int,
    n_episodes: int,
    transient: int,
) -> np.ndarray:
    """Roll out the policy and return the retained cell-state matrix.

    Returns
    -------
    Z : ndarray of shape (n_retained_steps, hidden_size)
        Cell states ``c_t`` for every timestep after the warm-up transient.
    """
    # Override the false-positive rate on both the module the env reads and the
    # config object, so the sweep is honoured regardless of import order.
    environment.FALSE_POSITIVE_RATE = fp_rate
    config.FALSE_POSITIVE_RATE = fp_rate

    env = SchoolIRSEnv()
    rows: list[np.ndarray] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        lstm_state = None
        ep_start = np.ones((1,), dtype=bool)
        done = False
        step = 0
        while not done:
            action, lstm_state = model.predict(
                obs[np.newaxis, :],
                state=lstm_state,
                episode_start=ep_start,
                deterministic=True,
            )
            ep_start = np.zeros((1,), dtype=bool)
            step += 1
            # lstm_state is (hidden, cell); cell is the tanh argument.
            if lstm_state is not None and step > transient:
                cell = np.asarray(lstm_state[1]).reshape(-1)
                rows.append(cell.copy())
            obs, _reward, terminated, truncated, _info = env.step(action[0])
            done = bool(terminated or truncated)

    if not rows:
        return np.zeros((0, 0), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _summarise(Z: np.ndarray) -> dict:
    """Return saturation diagnostics for a cell-state matrix."""
    norms = np.linalg.norm(Z, axis=1)
    d = Z.shape[1]
    rms = norms / np.sqrt(d)
    gain = 1.0 - np.tanh(rms) ** 2
    sat_frac = float(np.mean(np.abs(np.tanh(Z)) > SAT_THRESHOLD))
    return {
        "d": d,
        "n_steps": int(Z.shape[0]),
        "z_norm_mean": float(norms.mean()),
        "z_norm_sd": float(norms.std(ddof=1)) if len(norms) > 1 else 0.0,
        "z_norm_p90": float(np.percentile(norms, 90)),
        "per_unit_rms_mean": float(rms.mean()),
        "local_gain_mean": float(gain.mean()),
        "saturated_coord_frac": sat_frac,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Measure LSTM cell pre-activation norms from real checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--fp", type=float, nargs="+", default=[0.05, 0.15, 0.30, 0.45])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--transient", type=int, default=20)
    ap.add_argument("--csv", default="results/preactivation_empirical.csv")
    args = ap.parse_args()

    from sb3_contrib import RecurrentPPO

    # Older checkpoints were saved under a different Python/schedule pickle.
    custom_objects = {
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.2,
    }

    paths = []
    for s in range(args.seeds):
        p = os.path.join(args.models_dir, "rppo_seed%d.zip" % s)
        if os.path.exists(p):
            paths.append((s, p))
    if not paths:
        raise SystemExit("No rppo_seed*.zip found in %s" % args.models_dir)
    print("[INFO] found %d checkpoints" % len(paths))

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    rows_out = []

    for fp_rate in args.fp:
        per_seed = []
        for seed, path in paths:
            set_global_determinism(seed)
            random.seed(seed)
            np.random.seed(seed)
            model = RecurrentPPO.load(path, custom_objects=custom_objects, device="cpu")
            Z = _rollout_cell_states(
                model, fp_rate, seed, args.episodes, args.transient
            )
            st = _summarise(Z)
            st.update({"pFP": fp_rate, "seed": seed})
            per_seed.append(st)
            rows_out.append(st)
            print(
                "  pFP=%.2f seed=%d  ||z||=%.3f+-%.3f  p90=%.3f  "
                "rms/unit=%.4f  gain=%.4f  sat_frac=%.5f  (n=%d, d=%d)"
                % (
                    fp_rate, seed, st["z_norm_mean"], st["z_norm_sd"],
                    st["z_norm_p90"], st["per_unit_rms_mean"],
                    st["local_gain_mean"], st["saturated_coord_frac"],
                    st["n_steps"], st["d"],
                )
            )
        m = np.array([r["z_norm_mean"] for r in per_seed])
        p90 = np.array([r["z_norm_p90"] for r in per_seed])
        g = np.array([r["local_gain_mean"] for r in per_seed])
        sf = np.array([r["saturated_coord_frac"] for r in per_seed])
        print(
            "[pFP=%.2f] ACROSS SEEDS: ||z||=%.3f (SD %.3f) | p90=%.3f | "
            "gain=%.4f | saturated=%.4f%%"
            % (fp_rate, m.mean(), m.std(ddof=1), p90.mean(), g.mean(), 100 * sf.mean())
        )

    import csv as _csv

    fields = [
        "pFP", "seed", "d", "n_steps", "z_norm_mean", "z_norm_sd", "z_norm_p90",
        "per_unit_rms_mean", "local_gain_mean", "saturated_coord_frac",
    ]
    with open(args.csv, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r[k] for k in fields})
    print("[OK] wrote %s (%d rows)" % (args.csv, len(rows_out)))


if __name__ == "__main__":
    main()
