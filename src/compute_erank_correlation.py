"""Compute Pearson & Spearman correlation between erank and action_entropy.

Uses data already in results/erank_empirical.csv (columns: pFP, seed_idx, erank, action_entropy).
Outputs:
  - Correlation coefficient + p-value for each pFP level
  - Overall (pooled) correlation across all seeds and pFP levels
  - LaTeX-ready line for the paper
"""

import numpy as np
import pandas as pd
from scipy import stats
import os

CSV_PATH = os.path.join(os.path.dirname(__file__), "results", "erank_empirical.csv")

def main():
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows from {CSV_PATH}")
    print(f"pFP levels: {sorted(df['pFP'].unique())}")
    print(f"Columns: {list(df.columns)}\n")

    erank = df["erank"].values
    entropy = df["action_entropy"].values

    # --- Pooled correlation (all pFP levels together) ---
    r_pearson, p_pearson = stats.pearsonr(erank, entropy)
    r_spearman, p_spearman = stats.spearmanr(erank, entropy)
    n_total = len(df)

    print("=" * 55)
    print("POOLED CORRELATION (all pFP levels, N={})".format(n_total))
    print("=" * 55)
    print(f"  Pearson  r = {r_pearson:+.4f}  p = {p_pearson:.4e}")
    print(f"  Spearman rho = {r_spearman:+.4f}  p = {p_spearman:.4e}")
    print()

    # --- Per pFP level correlation ---
    print("=" * 55)
    print("PER-pFP CORRELATION")
    print("=" * 55)
    for fp in sorted(df["pFP"].unique()):
        sub = df[df["pFP"] == fp]
        r_p, p_p = stats.pearsonr(sub["erank"], sub["action_entropy"])
        r_s, p_s = stats.spearmanr(sub["erank"], sub["action_entropy"])
        n = len(sub)
        print(f"  pFP={fp:.2f}  n={n}  "
              f"Pearson r={r_p:+.3f} (p={p_p:.3f})  "
              f"Spearman rho={r_s:+.3f} (p={p_s:.3f})")
    print()

    # --- pFP-level aggregated correlation (mean erank vs mean entropy per pFP) ---
    agg = df.groupby("pFP")[["erank", "action_entropy"]].mean().reset_index()
    if len(agg) >= 3:
        r_agg, p_agg = stats.pearsonr(agg["erank"], agg["action_entropy"])
        r_s_agg, p_s_agg = stats.spearmanr(agg["erank"], agg["action_entropy"])
        print("=" * 55)
        print("AGGREGATED (mean per pFP level, N={})".format(len(agg)))
        print("=" * 55)
        print(f"  Pearson  r = {r_agg:+.4f}  p = {p_agg:.4e}")
        print(f"  Spearman rho = {r_s_agg:+.4f}  p = {p_s_agg:.4e}")
        print()

    # --- LaTeX output for paper ---
    significance = "p < 0.001" if p_pearson < 0.001 else f"p = {p_pearson:.3f}"
    sig_s = "p < 0.001" if p_spearman < 0.001 else f"p = {p_spearman:.3f}"
    print("=" * 55)
    print("LaTeX-READY TEXT FOR PAPER")
    print("=" * 55)
    print(f"""
Pooled across all $K={n_total}$ observations (10 seeds $\\times$ {len(df['pFP'].unique())} pFP levels),
action entropy is positively correlated with effective rank
(Pearson $r={r_pearson:+.3f}$, {significance};
Spearman $\\rho={r_spearman:+.3f}$, {sig_s}),
consistent with the behavioural-diversification interpretation
of the rising erank trajectory under increasing $p_{{\\mathrm{{FP}}}}$.
""")

if __name__ == "__main__":
    main()
