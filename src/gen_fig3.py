"""
Generate Figure 3 (LSTM hidden-state rank collapse) for Proposition 1.

Fixes Python 3.11 incompatibility when loading older RecurrentPPO checkpoints
by passing custom_objects for clip_range and lr_schedule.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import numpy as np
import os

# ── suppress TF spam ────────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


def effective_rank(matrix: np.ndarray) -> float:
    """Effective rank = exp(H) where H is singular-value entropy."""
    s = np.linalg.svd(matrix - matrix.mean(0, keepdims=True), compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 1.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-30)).sum()))


def collect_hidden_states(model, env, episodes: int, fp_label: str) -> np.ndarray:
    """Roll out policy and collect LSTM hidden states."""
    states = []
    print(f"  Collecting {episodes} episodes at {fp_label}...", flush=True)
    for ep in range(episodes):
        obs, _ = env.reset()
        lstm_state, done = None, False
        ep_start = np.ones((1,), dtype=bool)
        step_count = 0
        while not done:
            action, lstm_state = model.predict(
                obs[np.newaxis, :],
                state=lstm_state,
                episode_start=ep_start,
                deterministic=True,
            )
            # lstm_state[0] shape: (n_layers, n_envs, hidden_size)
            h = np.asarray(lstm_state[0]).reshape(-1).copy()
            states.append(h)
            ep_start = np.zeros((1,), dtype=bool)
            obs, _, terminated, truncated, _ = env.step(action[0])
            done = terminated or truncated
            step_count += 1
            if step_count > 500:   # safety cap
                break
        if (ep + 1) % 5 == 0:
            print(f"    Episode {ep+1}/{episodes} done ({len(states)} states so far)", flush=True)
    print(f"  Collected {len(states)} total steps.", flush=True)
    return np.stack(states)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import to_rgba

    ap = argparse.ArgumentParser()
    ap.add_argument("--model",    required=True,           help="Path to .zip checkpoint")
    ap.add_argument("--hosts",    type=int,   default=6,   help="Number of hosts")
    ap.add_argument("--fp",       type=float, nargs="+",   default=[0.15, 0.60])
    ap.add_argument("--episodes", type=int,   default=20)
    ap.add_argument("--out",      default="figures/fig3_rank_collapse.pdf")
    ap.add_argument("--seeds",    type=int,   default=1,   help="Number of model seeds to average")
    args = ap.parse_args()

    # ── Load model with custom_objects to bypass Python version mismatch ──
    print("Loading RecurrentPPO model...", flush=True)
    from sb3_contrib import RecurrentPPO
    import stable_baselines3 as sb3

    custom_objects = {
        "clip_range":   lambda _: 0.2,
        "lr_schedule":  lambda _: 3e-4,
    }
    model_path = args.model
    try:
        model = RecurrentPPO.load(model_path, custom_objects=custom_objects)
        print("  Model loaded OK.", flush=True)
    except Exception as e:
        print(f"  Load failed: {e}", flush=True)
        sys.exit(1)

    # ── Choose dimensionality reducer ──────────────────────────────────────
    try:
        from sklearn.manifold import TSNE
        def reducer(x):
            perp = min(30, len(x) - 1)
            # sklearn >=1.2 renamed n_iter -> max_iter
            try:
                return TSNE(n_components=2, init="pca", perplexity=perp,
                            random_state=42, max_iter=300).fit_transform(x)
            except TypeError:
                return TSNE(n_components=2, init="pca", perplexity=perp,
                            random_state=42, n_iter=300).fit_transform(x)
        method = "t-SNE"
    except ImportError:
        def reducer(x):
            xc = x - x.mean(0, keepdims=True)
            _, _, vt = np.linalg.svd(xc, full_matrices=False)
            return xc @ vt[:2].T
        method = "PCA"
    print(f"Projection method: {method}", flush=True)

    # ── Collect hidden states for each FP condition ────────────────────────
    import importlib, config as _cfg

    fp_labels   = [f"p_FP = {fp:.2f}" for fp in args.fp]
    colors      = ["#2196F3", "#F44336"]   # blue = in-dist, red = shifted
    all_H       = []
    all_erank   = []

    for fp, label in zip(args.fp, fp_labels):
        print(f"\n-- Condition: {label} --", flush=True)
        _cfg.FALSE_POSITIVE_RATE = fp
        from scalable_env import ScalableIRSEnv
        env = ScalableIRSEnv(n_hosts=args.hosts, apply_mask=False)
        H = collect_hidden_states(model, env, args.episodes, label)
        er = effective_rank(H)
        print(f"  Effective rank: {er:.2f}", flush=True)
        all_H.append(H)
        all_erank.append(er)

    # ── Project ────────────────────────────────────────────────────────────
    print(f"\nRunning {method} projection...", flush=True)
    H_all = np.vstack(all_H)
    n_per = [len(h) for h in all_H]
    emb_all = reducer(H_all)
    splits = np.cumsum([0] + n_per)
    embeddings = [emb_all[splits[i]:splits[i+1]] for i in range(len(args.fp))]
    print("  Projection done.", flush=True)

    # ── Plot ───────────────────────────────────────────────────────────────
    fig_width = 3.5 * len(args.fp) + 0.4
    fig, axes = plt.subplots(1, len(args.fp),
                             figsize=(fig_width, 3.2),
                             facecolor="#0F0F1A")

    if len(args.fp) == 1:
        axes = [axes]

    for ax, emb, H, fp, label, color, erank in zip(
            axes, embeddings, all_H, args.fp, fp_labels, colors, all_erank):

        ax.set_facecolor("#15152A")
        ax.scatter(emb[:, 0], emb[:, 1],
                   s=6, alpha=0.55, color=color,
                   linewidths=0, rasterized=True)
        ax.set_title(f"{label}\n$\\mathcal{{R}}_{{eff}}$ = {erank:.2f}",
                     color="white", fontsize=9, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

    # shared legend
    from matplotlib.patches import Patch
    handles = [Patch(color=colors[i], label=fp_labels[i])
               for i in range(len(args.fp))]
    fig.legend(handles=handles, loc="lower center",
               ncol=len(args.fp), fontsize=8,
               facecolor="#15152A", labelcolor="white",
               edgecolor="none", bbox_to_anchor=(0.5, -0.05))

    fig.suptitle(f"LSTM hidden-state geometry ({method})\nProposition 1 — rank collapse under sensor shift",
                 color="white", fontsize=9, y=1.02)
    fig.tight_layout()

    # ── Save ───────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=200,
                facecolor=fig.get_facecolor())
    # also save PNG for easy viewing
    png_out = args.out.replace(".pdf", ".png")
    fig.savefig(png_out, bbox_inches="tight", dpi=200,
                facecolor=fig.get_facecolor())
    print(f"\n[OK] Saved PDF: {args.out}")
    print(f"[OK] Saved PNG: {png_out}")
    print(f"\nSummary:")
    for fp, er in zip(args.fp, all_erank):
        print(f"  p_FP={fp:.2f}: effective rank = {er:.3f}")


if __name__ == "__main__":
    main()
