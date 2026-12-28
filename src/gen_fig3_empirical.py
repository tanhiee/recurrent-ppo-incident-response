"""
gen_fig3_empirical.py — Measure LSTM hidden-state effective rank from real checkpoints.

Protocol (matches Appendix F spec in manuscript):
  - pFP ∈ {0.05, 0.15, 0.30, 0.45}  (+ optional 0.60)
  - 10 RPPO checkpoints: rppo_seed0.zip … rppo_seed9.zip
  - Per (seed × pFP): run EPISODES episodes of T_MAX=200 steps each
  - Discard first TRANSIENT=20 steps per episode (LSTM warm-up)
  - Stack remaining hidden states → matrix H  (shape: [n_states, 64])
  - Compute erank(H) = exp(−Σ σ̄_k log σ̄_k)  on mean-centred H
  - Report mean ± SD across 10 seeds

Outputs
-------
  figures/fig3_rank_collapse.pdf / .png  — 3-panel figure replacing the old synthetic one
  results/erank_empirical.csv            — raw per-seed numbers for reproducibility
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Fix Windows console encoding (cp1252 cannot handle Unicode arrows etc.)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Suppress TF/oneDNN spam
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import argparse
import csv
import os
import numpy as np

# ────────────────────────────────────────────────────────────────────────────
# Helper: effective rank
# ────────────────────────────────────────────────────────────────────────────

def effective_rank(H: np.ndarray) -> float:
    """
    erank(H) = exp(−Σ_k σ̄_k log σ̄_k)
    where σ̄_k = σ_k / Σ σ_k  are the normalized singular values of
    mean-centred H.  Returns 1.0 for degenerate (all-zero) matrices.
    """
    Hc = H - H.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Hc, compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 1.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-30)).sum()))


# ────────────────────────────────────────────────────────────────────────────
# Rollout: collect hidden states from one (model, env) pair
# ────────────────────────────────────────────────────────────────────────────

def collect_hidden_states(
    model,
    env,
    episodes: int,
    transient: int,
    seed_offset: int = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Run `episodes` full episodes.  Discard the first `transient` steps of each
    episode and collect every subsequent LSTM hidden state and action.

    Returns
    -------
    H : np.ndarray, shape (n_states, hidden_dim)
        Matrix of collected hidden-state vectors.
    entropy : float
        Empirical Shannon entropy of the chosen actions (base 2).
    """
    states: list[np.ndarray] = []
    actions_taken: list[int] = []

    for ep in range(episodes):
        # seed each episode deterministically so the run is reproducible
        obs, _ = env.reset(seed=seed_offset * 1000 + ep)
        lstm_state = None
        ep_start = np.ones((1,), dtype=bool)
        step_idx = 0

        done = False
        while not done:
            action, lstm_state = model.predict(
                obs[np.newaxis, :],
                state=lstm_state,
                episode_start=ep_start,
                deterministic=True,
            )
            ep_start = np.zeros((1,), dtype=bool)

            # lstm_state[0]: (n_layers, n_envs, hidden_size)
            h = np.asarray(lstm_state[0]).reshape(-1).copy()  # shape: (hidden_dim,)

            # skip transient steps
            if step_idx >= transient:
                states.append(h)
                actions_taken.append(action[0])

            obs, _, terminated, truncated, _ = env.step(action[0])
            done = terminated or truncated
            step_idx += 1

        if verbose and (ep + 1) % 5 == 0:
            print(f"      ep {ep+1}/{episodes} — collected {len(states)} states so far",
                  flush=True)

    H = np.stack(states) if states else np.zeros((1, 64))
    
    # Compute empirical action entropy
    flat_actions = np.concatenate(actions_taken) if actions_taken else np.zeros(1, dtype=int)
    counts = np.bincount(flat_actions, minlength=3)
    probs = counts / counts.sum()
    entropy = -float(np.sum(probs * np.log2(probs + 1e-30)))
    
    return H, entropy


# ────────────────────────────────────────────────────────────────────────────
# Build 3-panel figure
# ────────────────────────────────────────────────────────────────────────────

def build_figure(
    fp_levels: list[float],
    erank_mean: np.ndarray,
    erank_sd: np.ndarray,
    all_H_by_fp: dict[float, np.ndarray],
    erank_per_seed: dict[float, list[float]],
    entropy_per_seed: dict[float, list[float]],
    out_path: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import to_rgba

    PALETTE = {
        0.05: "#0277BD",   # blue (darkened for white backgrounds)
        0.15: "#2196F3",   # blue  (in-distribution reference)
        0.30: "#FF7043",   # deep orange
        0.45: "#E53935",   # red   (severe OOD)
        0.60: "#880E4F",   # dark maroon (extended)
    }
    # Print-friendly: a dark canvas does not survive greyscale printing.
    DARK_BG   = "#FFFFFF"
    PANEL_BG  = "#FFFFFF"
    GRID_CLR  = "#B0B0B8"
    TEXT_CLR  = "#101014"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": PANEL_BG,
        "figure.facecolor": DARK_BG,
        "text.color": TEXT_CLR,
        "axes.labelcolor": TEXT_CLR,
        "xtick.color": TEXT_CLR,
        "ytick.color": TEXT_CLR,
        "axes.edgecolor": GRID_CLR,
        "grid.color": GRID_CLR,
        "grid.alpha": 0.4,
    })

    fig = plt.figure(figsize=(18, 4.8), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.36, left=0.05,
                            right=0.97, top=0.78, bottom=0.16)

    ax_erank = fig.add_subplot(gs[0])
    ax_sv    = fig.add_subplot(gs[1])
    ax_pca   = fig.add_subplot(gs[2])
    ax_entropy = fig.add_subplot(gs[3])

    colors_ordered = [PALETTE.get(fp, "#AAAAAA") for fp in fp_levels]

    # ── Panel (a): erank vs p_FP ──────────────────────────────────────────
    ci95 = 1.96 * erank_sd / np.sqrt(len(list(erank_per_seed.values())[0]))
    ax_erank.plot(fp_levels, erank_mean, "o-", color="#00E5FF", lw=2.0,
                  ms=7, zorder=5, label="Mean erank")
    ax_erank.fill_between(fp_levels,
                           erank_mean - ci95, erank_mean + ci95,
                           color="#00E5FF", alpha=0.18, zorder=3)
    # scatter individual seeds
    for fp_i, fp in enumerate(fp_levels):
        seeds_vals = erank_per_seed[fp]
        ax_erank.scatter([fp] * len(seeds_vals), seeds_vals,
                         color=colors_ordered[fp_i], alpha=0.45,
                         s=18, zorder=4, edgecolors="none")

    ax_erank.set_xlabel("$p_{\\mathrm{FP}}$", fontsize=10)
    ax_erank.set_ylabel("Effective rank erank($H$)", fontsize=9)
    ax_erank.set_title("(a) Effective rank vs. FP rate\n(mean ± 95% CI, K=10 seeds)",
                        fontsize=9, color=TEXT_CLR, pad=8)
    ax_erank.set_xticks(fp_levels)
    ax_erank.grid(True, ls="--", lw=0.5)
    ax_erank.set_facecolor(PANEL_BG)

    # ── Panel (b): Normalized singular-value spectra ──────────────────────
    for fp, H_fp in sorted(all_H_by_fp.items()):
        Hc = H_fp - H_fp.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Hc, compute_uv=False)
        sv_norm = sv / sv.sum()
        clr = PALETTE.get(fp, "#AAAAAA")
        lw  = 2.0 if fp in (0.15, 0.45) else 1.2
        ls  = "-" if fp == 0.15 else ("--" if fp == 0.45 else ":")
        ax_sv.semilogy(np.arange(1, len(sv_norm) + 1), sv_norm + 1e-10,
                       color=clr, lw=lw, ls=ls,
                       label=f"$p_{{\\mathrm{{FP}}}}={fp:.2f}$")

    ax_sv.set_xlabel("Singular value index $k$", fontsize=10)
    ax_sv.set_ylabel("Normalised $\\bar{\\sigma}_k$ (log scale)", fontsize=9)
    ax_sv.set_title("(b) Singular-value spectra\n(pooled over 10 seeds)",
                    fontsize=9, color=TEXT_CLR, pad=8)
    ax_sv.legend(fontsize=7.5, facecolor=PANEL_BG, labelcolor=TEXT_CLR,
                 edgecolor="none", loc="upper right")
    ax_sv.grid(True, ls="--", lw=0.5)
    ax_sv.set_facecolor(PANEL_BG)

    # ── Panel (c): PCA projection of hidden states ────────────────────────
    # Compare in-distribution (pFP=0.15) vs OOD (pFP=0.45)
    fp_in  = 0.15
    fp_ood = 0.45
    if fp_in in all_H_by_fp and fp_ood in all_H_by_fp:
        H_in  = all_H_by_fp[fp_in]
        H_ood = all_H_by_fp[fp_ood]
        # Joint PCA: fit on pooled data, project each separately
        H_pool = np.vstack([H_in, H_ood])
        Hp_c   = H_pool - H_pool.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Hp_c, full_matrices=False)
        pc1, pc2 = Vt[0], Vt[1]

        proj_in  = (H_in  - H_pool.mean(axis=0)) @ np.column_stack([pc1, pc2])
        proj_ood = (H_ood - H_pool.mean(axis=0)) @ np.column_stack([pc1, pc2])

        # subsample for readability
        N_show = min(800, len(proj_in), len(proj_ood))
        idx_in  = np.random.default_rng(0).choice(len(proj_in),  N_show, replace=False)
        idx_ood = np.random.default_rng(0).choice(len(proj_ood), N_show, replace=False)

        ax_pca.scatter(proj_in[idx_in,  0], proj_in[idx_in,  1],
                       s=5, alpha=0.4, color=PALETTE[fp_in],
                       label=f"$p_{{\\mathrm{{FP}}}}={fp_in}$ (in-dist)",
                       linewidths=0, rasterized=True)
        ax_pca.scatter(proj_ood[idx_ood, 0], proj_ood[idx_ood, 1],
                       s=5, alpha=0.4, color=PALETTE[fp_ood],
                       label=f"$p_{{\\mathrm{{FP}}}}={fp_ood}$ (OOD)",
                       linewidths=0, rasterized=True)
        ax_pca.set_xlabel("PC 1", fontsize=10)
        ax_pca.set_ylabel("PC 2", fontsize=10)
        ax_pca.set_title("(c) PCA of hidden states\n(in-dist vs. OOD)",
                          fontsize=9, color=TEXT_CLR, pad=8)
        ax_pca.legend(fontsize=7.5, facecolor=PANEL_BG, labelcolor=TEXT_CLR,
                      edgecolor="none", loc="upper right")
        ax_pca.grid(True, ls="--", lw=0.5)
    ax_pca.set_facecolor(PANEL_BG)

    # ── Panel (d): Empirical Action Entropy vs erank (Negative Correlation) ──
    # Panel (d) reports the association over ALL nine noise levels, which is
    # the n=90 figure the manuscript quotes. The other panels show the four
    # levels the rollouts were collected at; pooling only those gave n=40 here
    # and made the figure disagree with the text.
    _9fp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results", "erank_empirical_9fp.csv")
    all_eranks, all_entropies, panel_d_by_fp = [], [], {}
    if os.path.exists(_9fp):
        import csv as _csv
        for _r in _csv.DictReader(open(_9fp)):
            _f, _e, _h = (float(_r["pFP"]), float(_r["erank"]),
                          float(_r["action_entropy"]))
            all_eranks.append(_e)
            all_entropies.append(_h)
            panel_d_by_fp.setdefault(_f, [[], []])
            panel_d_by_fp[_f][0].append(_e)
            panel_d_by_fp[_f][1].append(_h)
    else:
        for fp in fp_levels:
            all_eranks.extend(erank_per_seed[fp])
            all_entropies.extend(entropy_per_seed[fp])
            panel_d_by_fp[fp] = [list(erank_per_seed[fp]),
                                 list(entropy_per_seed[fp])]
    all_eranks = np.array(all_eranks)
    all_entropies = np.array(all_entropies)

    from scipy.stats import pearsonr, spearmanr
    r_coeff, p_val = pearsonr(all_eranks, all_entropies)
    rho_coeff, rho_p = spearmanr(all_eranks, all_entropies)

    for fp in sorted(panel_d_by_fp):
        _e, _h = panel_d_by_fp[fp]
        ax_entropy.scatter(
            _e, _h, color=PALETTE.get(fp, "#9E9E9E"), alpha=0.75, s=22,
            label=(f"$p_{{\\mathrm{{FP}}}}={fp:.2f}$"
                   if fp in PALETTE else None)
        )
    # Fit regression line
    m, b = np.polyfit(all_eranks, all_entropies, 1)
    x_range = np.linspace(all_eranks.min() - 0.5, all_eranks.max() + 0.5, 100)
    ax_entropy.plot(x_range, m * x_range + b, color="#F9A825", lw=1.5, ls="--", label="Fit")

    ax_entropy.set_xlabel("Effective rank erank($H$)", fontsize=10)
    ax_entropy.set_ylabel("Empirical Action Entropy (bits)", fontsize=9)
    # The Pearson association is NOT significant pooled over the 90 cells;
    # print what was measured, never a hardcoded threshold.
    ax_entropy.set_title(
        f"(d) Action Entropy vs. erank\n"
        f"Pearson $r$={r_coeff:.3f} ($p$={p_val:.3f}), "
        f"Spearman $\\rho$={rho_coeff:.3f} ($p$={rho_p:.3f}); "
        f"$n$={len(all_eranks)} cells",
                         fontsize=9, color=TEXT_CLR, pad=8)
    ax_entropy.legend(fontsize=7.5, facecolor=PANEL_BG, labelcolor=TEXT_CLR,
                      edgecolor="none", loc="lower left")
    ax_entropy.grid(True, ls="--", lw=0.5)
    ax_entropy.set_facecolor(PANEL_BG)

    # ── Super-title ───────────────────────────────────────────────────────
    fig.suptitle(
        "Empirical LSTM hidden-state & action entropy analysis (rollout from trained checkpoints)\n"
        "Proposition 1 — effective rank RISES under false-positive shift, "
        "while linear belief decodability falls",
        color=TEXT_CLR, fontsize=10.5, y=0.96, fontweight="bold"
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=DARK_BG)
    png_out = out_path.replace(".pdf", ".png")
    fig.savefig(png_out, dpi=200, bbox_inches="tight", facecolor=DARK_BG)
    print(f"\n[OK] PDF → {out_path}")
    print(f"[OK] PNG → {png_out}")

    # Also sync to root figures directory if running inside src
    import shutil
    root_fig_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "figures"))
    if os.path.exists(root_fig_dir):
        shutil.copy2(out_path, os.path.join(root_fig_dir, os.path.basename(out_path)))
        shutil.copy2(png_out, os.path.join(root_fig_dir, os.path.basename(png_out)))
        print(f"[OK] Synced to root figures → {root_fig_dir}")

    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Measure effective rank of LSTM hidden states from real checkpoints."
    )
    ap.add_argument(
        "--models_dir", default="models",
        help="Directory containing rppo_seed{i}.zip files."
    )
    ap.add_argument(
        "--fp", type=float, nargs="+",
        default=[0.05, 0.15, 0.30, 0.45],
        help="False-positive rates to sweep."
    )
    ap.add_argument(
        "--episodes", type=int, default=10,
        help="Episodes per (seed × pFP) condition."
    )
    ap.add_argument(
        "--transient", type=int, default=20,
        help="Steps to discard at episode start (LSTM warm-up)."
    )
    ap.add_argument(
        "--hosts", type=int, default=6,
        help="Number of hosts (must match the checkpoint's training config)."
    )
    ap.add_argument(
        "--out", default="figures/fig3_rank_collapse.pdf",
        help="Output figure path."
    )
    ap.add_argument(
        "--csv", default="results/erank_empirical.csv",
        help="Output CSV path for raw per-seed numbers."
    )
    args = ap.parse_args()

    # ── Discover checkpoints ──────────────────────────────────────────────
    from sb3_contrib import RecurrentPPO
    custom_objects = {
        "clip_range":  lambda _: 0.2,
        "lr_schedule": lambda _: 5e-4,
    }

    checkpoint_paths: list[str] = []
    for seed_i in range(10):
        ckpt = os.path.join(args.models_dir, f"rppo_seed{seed_i}.zip")
        if os.path.isfile(ckpt):
            checkpoint_paths.append(ckpt)
    if not checkpoint_paths:
        print(f"[ERROR] No rppo_seed*.zip files found in '{args.models_dir}'.", flush=True)
        sys.exit(1)
    print(f"Found {len(checkpoint_paths)} checkpoint(s): {[os.path.basename(c) for c in checkpoint_paths]}", flush=True)

    # ── Sweep ────────────────────────────────────────────────────────────
    import config as _cfg

    # erank_per_seed[fp] = [erank_seed0, erank_seed1, ...]
    erank_per_seed: dict[float, list[float]] = {fp: [] for fp in args.fp}
    # entropy_per_seed[fp] = [entropy_seed0, entropy_seed1, ...]
    entropy_per_seed: dict[float, list[float]] = {fp: [] for fp in args.fp}
    # collect pooled H for each fp (for SV spectrum and PCA)
    all_H_by_fp: dict[float, np.ndarray] = {}
    H_pool_by_fp: dict[float, list[np.ndarray]] = {fp: [] for fp in args.fp}

    total_conditions = len(checkpoint_paths) * len(args.fp)
    done_count = 0

    for ckpt_idx, ckpt_path in enumerate(checkpoint_paths):
        seed_label = f"seed{ckpt_idx}"
        print(f"\n{'='*58}", flush=True)
        print(f"  Loading checkpoint [{ckpt_idx+1}/{len(checkpoint_paths)}]: {os.path.basename(ckpt_path)}", flush=True)
        print(f"{'='*58}", flush=True)

        try:
            model = RecurrentPPO.load(ckpt_path, custom_objects=custom_objects)
            print(f"  Model loaded OK.", flush=True)
        except Exception as exc:
            print(f"  [WARN] Failed to load {ckpt_path}: {exc}  — skipping.", flush=True)
            continue

        for fp in args.fp:
            done_count += 1
            print(f"\n  -- pFP={fp:.2f}  ({done_count}/{total_conditions}) --", flush=True)

            # patch the module-level config so the env picks it up
            _cfg.FALSE_POSITIVE_RATE = fp

            from environment import SchoolIRSEnv
            # re-import to pick up patched config
            import importlib, environment as _env_mod
            importlib.reload(_env_mod)
            env = _env_mod.SchoolIRSEnv()

            H, entropy = collect_hidden_states(
                model=model,
                env=env,
                episodes=args.episodes,
                transient=args.transient,
                seed_offset=ckpt_idx,
                verbose=True,
            )
            env.close()

            n_states = H.shape[0]
            er = effective_rank(H)
            print(f"  → n_states={n_states},  erank={er:.4f},  entropy={entropy:.4f}", flush=True)

            erank_per_seed[fp].append(er)
            entropy_per_seed[fp].append(entropy)
            H_pool_by_fp[fp].append(H)

    # ── Aggregate ────────────────────────────────────────────────────────
    print(f"\n{'='*58}", flush=True)
    print("  RESULTS SUMMARY", flush=True)
    print(f"{'='*58}", flush=True)

    fp_levels    = sorted(args.fp)
    erank_mean   = np.array([np.mean(erank_per_seed[fp]) for fp in fp_levels])
    erank_sd     = np.array([np.std(erank_per_seed[fp],  ddof=1) for fp in fp_levels])

    for fp, mu, sd in zip(fp_levels, erank_mean, erank_sd):
        vals = erank_per_seed[fp]
        ent_vals = entropy_per_seed[fp]
        ent_mu = np.mean(ent_vals)
        ent_sd = np.std(ent_vals, ddof=1)
        print(f"  pFP={fp:.2f}: erank = {mu:.3f} ± {sd:.3f} | entropy = {ent_mu:.3f} ± {ent_sd:.3f}  "
              f"[min={min(vals):.3f}, max={max(vals):.3f}, n={len(vals)}]", flush=True)

    # Pool H for each fp level
    for fp in fp_levels:
        chunks = H_pool_by_fp[fp]
        if chunks:
            all_H_by_fp[fp] = np.vstack(chunks)

    # ── Write CSV ────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pFP", "seed_idx", "erank", "action_entropy"])
        for fp in fp_levels:
            for i, er in enumerate(erank_per_seed[fp]):
                ent = entropy_per_seed[fp][i]
                writer.writerow([fp, i, f"{er:.6f}", f"{ent:.6f}"])
    print(f"\n[OK] CSV → {args.csv}", flush=True)

    # ── Build figure ─────────────────────────────────────────────────────
    build_figure(
        fp_levels=fp_levels,
        erank_mean=erank_mean,
        erank_sd=erank_sd,
        all_H_by_fp=all_H_by_fp,
        erank_per_seed=erank_per_seed,
        entropy_per_seed=entropy_per_seed,
        out_path=args.out,
    )

    print("\n[DONE] All outputs written.", flush=True)
    print("Paste these numbers into the manuscript:", flush=True)
    for fp, mu, sd in zip(fp_levels, erank_mean, erank_sd):
        ent_vals = entropy_per_seed[fp]
        ent_mu = np.mean(ent_vals)
        ent_sd = np.std(ent_vals, ddof=1)
        print(f"  pFP={fp:.2f}  →  erank = {mu:.2f} ± {sd:.2f} | action_entropy = {ent_mu:.2f} ± {ent_sd:.2f}", flush=True)


if __name__ == "__main__":
    main()
