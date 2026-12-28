"""Generate the hidden-state geometry figure for Proposition 3 (rank collapse).

Loads a trained RecurrentPPO checkpoint, rolls out episodes at two false-positive
rates (in-distribution vs shifted), collects the LSTM hidden states, and produces
a 2-D projection (PCA, or t-SNE if scikit-learn is available) together with the
effective-rank statistic. The figure substantiates Proposition 3 empirically:
in-distribution states occupy a structured manifold; under shift they saturate
toward the hypercube vertices and lose effective rank.

Usage
-----
    python analyze_hidden_state.py --model <ckpt.zip> --hosts 6 \
        --fp 0.15 0.60 --episodes 20 --out figures/fig_tsne.pdf
"""

from __future__ import annotations

import argparse

import numpy as np


def effective_rank(matrix: np.ndarray) -> float:
    """Return the effective rank (singular-value-entropy) of ``matrix``."""
    s = np.linalg.svd(matrix - matrix.mean(0, keepdims=True), compute_uv=False)
    s = s[s > 1e-12]
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def collect_hidden_states(model, env, episodes: int) -> np.ndarray:
    """Roll out the recurrent policy and stack its LSTM hidden states."""
    states = []
    for _ in range(episodes):
        obs, _ = env.reset()
        lstm_state, done = None, False
        ep_start = np.ones((1,), dtype=bool)
        while not done:
            action, lstm_state = model.predict(
                obs[np.newaxis, :], state=lstm_state,
                episode_start=ep_start, deterministic=True,
            )
            # lstm_state[0] is the hidden state (n_layers, 1, hidden).
            states.append(np.asarray(lstm_state[0]).reshape(-1).copy())
            ep_start = np.zeros((1,), dtype=bool)
            obs, _, terminated, truncated, _ = env.step(action[0])
            done = terminated or truncated
    return np.stack(states)


def main() -> None:
    """Parse arguments, collect states at each FP rate, and save the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sb3_contrib import RecurrentPPO
    from scalable_env import ScalableIRSEnv

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hosts", type=int, default=6)
    ap.add_argument("--fp", type=float, nargs="+", default=[0.15, 0.60])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", default="figures/fig_tsne.pdf")
    args = ap.parse_args()

    model = RecurrentPPO.load(args.model)
    try:
        from sklearn.manifold import TSNE
        reducer = lambda x: TSNE(n_components=2, init="pca").fit_transform(x)
        method = "t-SNE"
    except ImportError:
        from numpy.linalg import svd
        def reducer(x):
            xc = x - x.mean(0, keepdims=True)
            u, s, vt = svd(xc, full_matrices=False)
            return xc @ vt[:2].T
        method = "PCA"

    fig, axes = plt.subplots(1, len(args.fp), figsize=(3.2 * len(args.fp), 3.0))
    if len(args.fp) == 1:
        axes = [axes]
    for ax, fp in zip(axes, args.fp):
        import config as _cfg
        _cfg.FALSE_POSITIVE_RATE = fp
        env = ScalableIRSEnv(n_hosts=args.hosts, apply_mask=False)
        H = collect_hidden_states(model, env, args.episodes)
        emb = reducer(H)
        ax.scatter(emb[:, 0], emb[:, 1], s=4, alpha=0.4)
        ax.set_title(f"p_FP={fp}  (erank={effective_rank(H):.2f})")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"LSTM hidden-state projection ({method})")
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
