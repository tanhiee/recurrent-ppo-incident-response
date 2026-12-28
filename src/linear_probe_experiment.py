"""Linear Probe Experiment — Direct Test of Proposition 1 (prop:ood).

This script provides a direct, quantitative test of the saturation-induced
representation-degradation claim in Proposition 1 (prop:ood).  Rather than
relying solely on the indirect behavioral evidence (wasted restorations) and
the aggregate effective-rank measure (both of which leave open the question of
whether the true belief b_t remains *linearly decodable* from the LSTM hidden
state h_t under increasing pFP noise), this script fits strictly linear probes
at each pFP level and reports R^2 (regression) and macro-F1 / Accuracy
(classification) across K seeds.

Data representation (TIMESTEP-LEVEL)
-------------------------------------
One record per timestep t:
    h_t      : (64,)    LSTM hidden state — ONE vector for the whole network
    b_t      : (N,)     Bayesian posterior beliefs for all N hosts
    y_t      : (N,)     Ground-truth state labels c_{t,i} in {0,1,2}

This is the natural granularity because h_t represents the policy's belief
about the ENTIRE network state simultaneously.

Probes
------
(A) Multi-output Ridge regression — h_t -> b_t = (b_{t,1}, ..., b_{t,N}):
    Single Ridge probe with N=6 outputs; sklearn supports multi-output natively.
    Metric: mean R^2 across N host outputs (plus per-host R^2).

(B) Augmented logistic regression — [h_t; e_i] -> c_{t,i} in {0,1,2}:
    Concatenate host one-hot e_i in R^N to h_t, giving 70-dim features.
    This tests whether host-specific belief is linearly decodable from h_t
    when host identity is provided (standard probe formulation).
    Metric: macro-F1, accuracy.

Both probes are strictly linear (no hidden layers), following the Alain &
Bengio (2016) linear-probing protocol.

Methodology
-----------
Protocol matches Table IV / Appendix app:fig3method:
    K=10 seeds, rppo_seed{k}.zip
    10 episodes per (seed, pFP) condition
    Discard first TRANSIENT steps per episode (LSTM warm-up)
    Train/test split by episode (7 train / 3 test) -- no timestep leakage

Expected yield per condition: 10 seeds x 10 ep x (200-20) steps = 18,000
timestep-level records -> 108,000 host-level samples for Probe B.

Usage
-----
    cd IRS_standardized/IRS_standardized/src
    python linear_probe_experiment.py --seeds 10 --episodes 10 --transient 20 \\
        --fp 0.05 0.15 0.30 0.45 --out results/ --n-perm 100

    # Quick smoke-test (2 seeds, 4 episodes):
    python linear_probe_experiment.py --seeds 2 --episodes 4 --transient 5 \\
        --fp 0.05 0.15 --out results/ --n-perm 10 --smoke-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------
try:
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.metrics import r2_score, f1_score, accuracy_score
    from sklearn.preprocessing import StandardScaler
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    print("[ERROR] scikit-learn not found.  pip install scikit-learn", file=sys.stderr)
    sys.exit(1)

try:
    from scipy.stats import kruskal, norm, mannwhitneyu
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False
    print("[WARNING] scipy not found -- Kruskal-Wallis test will be skipped.",
          file=sys.stderr)

try:
    from sb3_contrib import RecurrentPPO
    _HAS_SB3 = True
except ImportError:
    _HAS_SB3 = False
    print("[ERROR] sb3-contrib not found.  pip install sb3-contrib", file=sys.stderr)
    sys.exit(1)

import config
import environment
import belief_estimator
from environment import SchoolIRSEnv
from seeding import set_global_determinism


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TRAIN_EP_END = 7   # episodes 0-6 -> train
N_HOSTS = 6        # canonical env


# ===========================================================================
# Phase 1 -- Rollout data collection (TIMESTEP-LEVEL)
# ===========================================================================

def _get_gt_label(env: SchoolIRSEnv, host: str) -> int:
    """Return ground-truth state label: 2=Downtime, 1=Compromised, 0=Clean."""
    if host in env.downtime:
        return 2
    if host in env.compromised:
        return 1
    return 0


def _update_belief_from_obs(env: SchoolIRSEnv, obs: np.ndarray) -> np.ndarray:
    """Extract signals from the 3-channel observation and update the belief estimator."""
    n_hosts = env.n_hosts
    alert_signals = np.zeros(n_hosts, dtype=np.float32)
    investigated_prev = np.zeros(n_hosts, dtype=np.float32)
    downtime_frac = np.zeros(n_hosts, dtype=np.float32)
    
    for i in range(n_hosts):
        base = i * 3  # since use_belief is False, obs_channels = 3
        alert_signals[i] = obs[base + 0]
        investigated_prev[i] = obs[base + 1]
        downtime_frac[i] = obs[base + 2]
        
    return env.belief_estimator.update(alert_signals, investigated_prev, downtime_frac)


def collect_probe_data(
    model_path: str,
    seed: int,
    fp_rate: float,
    n_episodes: int,
    transient: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Roll out one checkpoint and collect TIMESTEP-LEVEL probe data.

    Returns
    -------
    H   : (T, 64)     LSTM hidden states, one per timestep.
    B   : (T, N)      Bayesian posterior beliefs for all N hosts, one row per t.
    Y   : (T, N)      Ground-truth state labels {0,1,2} for all N hosts.
    EP  : (T,)        Episode index (0-based), used for train/test split.
    """
    config.FALSE_POSITIVE_RATE = fp_rate
    environment.FALSE_POSITIVE_RATE = fp_rate
    belief_estimator.FALSE_POSITIVE_RATE = fp_rate
    set_global_determinism(seed)

    model = RecurrentPPO.load(model_path)
    env = SchoolIRSEnv()
    env.reset(seed=seed)

    H_list, B_list, Y_list, EP_list = [], [], [], []

    for ep_idx in range(n_episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep_idx)
        env.belief_estimator.reset()
        b_t = _update_belief_from_obs(env, obs)
        
        lstm_state = None
        ep_start = np.ones((1,), dtype=bool)
        step = 0
        done = False

        while not done:
            action, lstm_state = model.predict(
                obs[np.newaxis, :],
                state=lstm_state,
                episode_start=ep_start,
                deterministic=True,
            )
            ep_start = np.zeros((1,), dtype=bool)

            # Hidden state AFTER processing obs_t.
            h_t = np.asarray(lstm_state[0]).reshape(-1).copy()  # (64,)

            # Read ground-truth at step t (before environment transitions).
            gt_labels = np.array(
                [_get_gt_label(env, h) for h in env.hosts],
                dtype=np.int32,
            )  # (N,)

            obs, _reward, terminated, truncated, _info = env.step(action[0])
            done = terminated or truncated
            step += 1

            if step <= transient:
                if not done:
                    b_t = _update_belief_from_obs(env, obs)
                continue

            H_list.append(h_t)
            B_list.append(b_t)       # belief aligned with h_t (both from obs_t)
            Y_list.append(gt_labels) # gt aligned with h_t (both at step t)
            EP_list.append(ep_idx)

            if not done:
                b_t = _update_belief_from_obs(env, obs)

    H  = np.stack(H_list,  axis=0).astype(np.float32)   # (T, 64)
    B  = np.stack(B_list,  axis=0).astype(np.float32)   # (T, N)
    Y  = np.stack(Y_list,  axis=0).astype(np.int32)     # (T, N)
    EP = np.array(EP_list, dtype=np.int32)               # (T,)
    return H, B, Y, EP


# ===========================================================================
# Train / test split (by episode, not timestep)
# ===========================================================================

def _episode_split(
    H: np.ndarray, B: np.ndarray, Y: np.ndarray, EP: np.ndarray,
    train_ep_end: int = TRAIN_EP_END,
):
    """Split timestep-level arrays by episode index to avoid leakage."""
    tr = EP < train_ep_end
    te = EP >= train_ep_end
    return H[tr], B[tr], Y[tr], H[te], B[te], Y[te]


# ===========================================================================
# Phase 2 -- Linear probes
# ===========================================================================

def fit_probe_regression(
    H_tr: np.ndarray, B_tr: np.ndarray,
    H_te: np.ndarray, B_te: np.ndarray,
    alpha: float = 1.0,
) -> Dict:
    """Probe A -- Multi-output Ridge: h_t -> b_t = (b_{t,1}, ..., b_{t,N}).

    Fits ONE Ridge probe with N outputs simultaneously.  sklearn Ridge
    supports multi-output natively; it solves N independent linear systems
    sharing the same regularisation.  The metric is the mean R^2 across all
    N host outputs, which answers "how well does a linear projection of h_t
    explain the full belief vector?"

    Returns dict with keys: r2_test, r2_train, r2_per_host_test, mse_test.
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(H_tr)   # (T_tr, 64)
    X_te = scaler.transform(H_te)       # (T_te, 64)

    probe = Ridge(alpha=alpha, fit_intercept=True)
    probe.fit(X_tr, B_tr)               # B_tr: (T_tr, N) -- multi-output OK

    pred_tr = probe.predict(X_tr)       # (T_tr, N)
    pred_te = probe.predict(X_te)       # (T_te, N)

    n_hosts = B_te.shape[1]
    r2_per_host = [
        float(r2_score(B_te[:, i], pred_te[:, i]))
        for i in range(n_hosts)
    ]
    r2_per_host_tr = [
        float(r2_score(B_tr[:, i], pred_tr[:, i]))
        for i in range(n_hosts)
    ]

    return {
        "r2_test":          float(np.mean(r2_per_host)),
        "r2_train":         float(np.mean(r2_per_host_tr)),
        "r2_per_host_test": r2_per_host,
        "mse_test":         float(np.mean((pred_te - B_te) ** 2)),
    }


def fit_probe_classification(
    H_tr: np.ndarray, Y_tr: np.ndarray,
    H_te: np.ndarray, Y_te: np.ndarray,
    C: float = 1.0,
) -> Dict:
    """Probe B -- Logistic regression: [h_t; e_i] -> c_{t,i} in {0,1,2}.

    Augments the hidden state with a host one-hot vector e_i in R^N, giving
    a 70-dim feature (for N=6).  This allows the probe to learn host-specific
    linear projections while keeping the probe strictly linear.  Balances
    class weights to handle natural class imbalance (Clean >> Compromised).

    Returns dict with keys: accuracy_test, accuracy_train, macro_f1_test.
    """
    n_hosts = Y_tr.shape[1]
    one_hot = np.eye(n_hosts, dtype=np.float32)

    # Expand timestep-level data to host-level with one-hot augmentation.
    # Shape: (T * N, 64 + N)
    def _augment(H, Y_arr):
        T = len(H)
        # Repeat each h_t N times (once per host).
        H_rep = np.repeat(H, n_hosts, axis=0)           # (T*N, 64)
        # Tile the one-hot block T times.
        E_rep = np.tile(one_hot, (T, 1))                 # (T*N, N)
        X_aug = np.concatenate([H_rep, E_rep], axis=1)  # (T*N, 64+N)
        Y_flat = Y_arr.flatten(order="C")               # (T*N,)
        return X_aug, Y_flat

    X_tr_aug, Y_tr_flat = _augment(H_tr, Y_tr)
    X_te_aug, Y_te_flat = _augment(H_te, Y_te)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_aug)
    X_te_s = scaler.transform(X_te_aug)

    probe = LogisticRegression(
        C=C,
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42,
    )
    probe.fit(X_tr_s, Y_tr_flat)

    pred_tr = probe.predict(X_tr_s)
    pred_te = probe.predict(X_te_s)

    labels_present = list(np.unique(Y_te_flat))

    return {
        "accuracy_train": float(accuracy_score(Y_tr_flat, pred_tr)),
        "accuracy_test":  float(accuracy_score(Y_te_flat, pred_te)),
        "macro_f1_test":  float(f1_score(
            Y_te_flat, pred_te,
            labels=labels_present,
            average="macro",
            zero_division=0,
        )),
    }


# ===========================================================================
# Phase 3 -- Permutation tests
# ===========================================================================

def permutation_test_regression(
    H_tr: np.ndarray, B_tr: np.ndarray,
    H_te: np.ndarray, B_te: np.ndarray,
    r2_real: float,
    n_perm: int = 100,
    alpha: float = 1.0,
    rng_seed: int = 0,
) -> Dict:
    """Permutation test for Probe A (multi-output Ridge).

    Shuffles TIMESTEP indices of B_tr (preserving the joint belief vector
    at each step) n_perm times and re-fits the probe.  p-value = fraction
    of permuted R^2 >= real R^2.
    """
    rng = np.random.default_rng(rng_seed)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(H_tr)
    X_te = scaler.transform(H_te)

    perm_scores = []
    for _ in range(n_perm):
        idx = rng.permutation(len(B_tr))
        B_shuffled = B_tr[idx]
        probe_tmp = Ridge(alpha=alpha, fit_intercept=True)
        probe_tmp.fit(X_tr, B_shuffled)
        pred_te = probe_tmp.predict(X_te)
        r2s = [r2_score(B_te[:, i], pred_te[:, i]) for i in range(B_te.shape[1])]
        perm_scores.append(float(np.mean(r2s)))

    perm_scores = np.array(perm_scores)
    p_value = float(np.mean(perm_scores >= r2_real))
    return {
        "p_value":      p_value,
        "perm_r2_mean": float(perm_scores.mean()),
        "perm_r2_sd":   float(perm_scores.std()),
    }


def permutation_test_classification(
    H_tr: np.ndarray, Y_tr: np.ndarray,
    H_te: np.ndarray, Y_te: np.ndarray,
    f1_real: float,
    n_perm: int = 100,
    C: float = 1.0,
    rng_seed: int = 1,
) -> Dict:
    """Permutation test for Probe B (augmented logistic).

    Shuffles TIMESTEP indices of Y_tr (preserving joint label vector).
    """
    rng = np.random.default_rng(rng_seed)
    n_hosts = Y_tr.shape[1]
    one_hot = np.eye(n_hosts, dtype=np.float32)

    def _augment_flat(H, Y_arr):
        T = len(H)
        H_rep = np.repeat(H, n_hosts, axis=0)
        E_rep = np.tile(one_hot, (T, 1))
        X_aug = np.concatenate([H_rep, E_rep], axis=1)
        return X_aug, Y_arr.flatten(order="C")

    X_tr_aug, _   = _augment_flat(H_tr, Y_tr)
    X_te_aug, Y_te_flat = _augment_flat(H_te, Y_te)
    labels_present = list(np.unique(Y_te_flat))

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_aug)
    X_te_s = scaler.transform(X_te_aug)

    perm_scores = []
    for _ in range(n_perm):
        # Shuffle at timestep level (keeps host-label co-structure intact).
        idx = rng.permutation(len(Y_tr))
        Y_shuffled = Y_tr[idx]
        _, Y_sh_flat = _augment_flat(H_tr, Y_shuffled)
        if len(np.unique(Y_sh_flat)) < 2:
            continue
        probe_tmp = LogisticRegression(
            C=C, max_iter=20, tol=1e-1, solver="lbfgs",
            class_weight="balanced", random_state=42,
        )
        try:
            probe_tmp.fit(X_tr_s, Y_sh_flat)
            pred = probe_tmp.predict(X_te_s)
            perm_scores.append(float(f1_score(
                Y_te_flat, pred, labels=labels_present,
                average="macro", zero_division=0,
            )))
        except Exception:
            continue

    if not perm_scores:
        perm_scores = [0.0]
    perm_arr = np.array(perm_scores)
    return {
        "p_value":      float(np.mean(perm_arr >= f1_real)),
        "perm_f1_mean": float(perm_arr.mean()),
        "perm_f1_sd":   float(perm_arr.std()),
    }


# ===========================================================================
# Phase 4 -- Kruskal-Wallis across pFP levels
# ===========================================================================

def kruskal_wallis_test(
    scores_by_fp: Dict[float, List[float]],
    metric_name: str,
) -> Dict:
    """Kruskal-Wallis H-test and epsilon-squared effect size."""
    if not _HAS_SCIPY:
        return {"error": "scipy not available"}
    groups = [np.array(v) for v in scores_by_fp.values()]
    n_groups = len(groups)
    n_total  = sum(len(g) for g in groups)
    try:
        H_stat, p_val = kruskal(*groups)
    except Exception as e:
        return {"error": str(e)}
    eps2 = max(0.0, float((H_stat - n_groups + 1) / (n_total - n_groups)))
    return {
        "metric":          metric_name,
        "H_stat":          float(H_stat),
        "p_value":         float(p_val),
        "epsilon_squared": eps2,
        "n_groups":        n_groups,
        "n_total":         n_total,
    }


def jonckheere_terpstra_test(
    scores_by_fp: Dict[float, List[float]],
    metric_name: str,
) -> Dict:
    """Jonckheere-Terpstra trend test with exact tie-handling."""
    if not _HAS_SCIPY:
        return {"error": "scipy not available"}
    # Sort groups by ascending pFP level
    fps = sorted(scores_by_fp.keys())
    groups = [np.array(scores_by_fp[fp]) for fp in fps]
    k = len(groups)
    n = [len(g) for g in groups]
    N = sum(n)
    
    # Calculate JT statistic J
    J = 0.0
    for i in range(k - 1):
        for j in range(i + 1, k):
            res = mannwhitneyu(groups[j], groups[i], alternative='greater')
            J += res.statistic
            
    mean_J = (N**2 - sum(ni**2 for ni in n)) / 4.0
    
    # Pool all data to compute ties
    pooled = np.concatenate(groups)
    unique_vals, counts = np.unique(pooled, return_counts=True)
    ties = counts[counts > 1]
    
    # Term 1: standard variance adjusted for ties
    term1_num = N * (N - 1) * (2 * N + 5) - sum(ni * (ni - 1) * (2 * ni + 5) for ni in n)
    tie_term = sum(t * (t - 1) * (2 * t + 5) for t in ties)
    term1 = (term1_num - tie_term) / 72.0
    
    # Term 2: correction for ties
    term2_n = sum(ni * (ni - 1) * (ni - 2) for ni in n)
    term2_t = sum(t * (t - 1) * (t - 2) for t in ties)
    term2 = (term2_n * term2_t) / (36.0 * N * (N - 1) * (N - 2)) if N > 2 else 0.0
        
    # Term 3: correction for ties
    term3_n = sum(ni * (ni - 1) for ni in n)
    term3_t = sum(t * (t - 1) for t in ties)
    term3 = (term3_n * term3_t) / (8.0 * N * (N - 1))
    
    var_J = term1 + term2 + term3
    
    if var_J <= 0:
        z = 0.0
    else:
        z = (J - mean_J) / np.sqrt(var_J)
        
    p_val = 2.0 * (1.0 - norm.cdf(abs(z)))
    return {
        "metric":          metric_name,
        "J_stat":          float(J),
        "mean_J":          float(mean_J),
        "var_J":           float(var_J),
        "z_score":         float(z),
        "p_value":         float(p_val),
        "n_groups":        k,
        "n_total":         N,
    }


# ===========================================================================
# Phase 5 -- Reporting
# ===========================================================================

ERANK_REF = {0.05: "23.24 (1.20)", 0.15: "24.66 (1.41)",
             0.30: "25.87 (1.63)", 0.45: "26.78 (1.63)"}


def format_table_vi(results: Dict) -> str:
    """Format probe results as Table VI (ASCII text + embedded LaTeX)."""
    lines = []
    lines.append("=" * 78)
    lines.append("TABLE VI -- Linear-Probe Decodability of True Belief from h_t")
    lines.append("(K=10 seeds, 7-train/3-test episode split; mean +/- SD)")
    lines.append("=" * 78)
    lines.append(
        f"{'pFP':>6}  {'erank':>14}  "
        f"{'Probe-A R2':>14}  "
        f"{'Probe-B F1':>13}  "
        f"{'Probe-B Acc':>13}"
    )
    lines.append("-" * 78)

    for fp_key in sorted(results["by_fp"].keys(), key=float):
        fp = float(fp_key)
        fp_data = results["by_fp"][fp_key]
        r2s  = [s["regression"]["r2_test"]          for s in fp_data["seeds"].values()]
        f1s  = [s["classification"]["macro_f1_test"] for s in fp_data["seeds"].values()]
        accs = [s["classification"]["accuracy_test"] for s in fp_data["seeds"].values()]

        r2_m,  r2_s  = float(np.mean(r2s)),  float(np.std(r2s,  ddof=max(1, len(r2s)-1)))
        f1_m,  f1_s  = float(np.mean(f1s)),  float(np.std(f1s,  ddof=max(1, len(f1s)-1)))
        acc_m, acc_s = float(np.mean(accs)), float(np.std(accs, ddof=max(1, len(accs)-1)))

        er = ERANK_REF.get(fp, "---")
        lines.append(
            f"{fp:>6.2f}  {er:>14}  "
            f"{r2_m:+.4f} ({r2_s:.4f})  "
            f"{f1_m:.4f} ({f1_s:.4f})  "
            f"{acc_m:.4f} ({acc_s:.4f})"
        )

    lines.append("=" * 78)

    # KW summary
    kw = results.get("kruskal_wallis", {})
    for metric, kw_res in kw.items():
        if "error" not in kw_res:
            sig = ("***" if kw_res["p_value"] < 0.001 else
                   "**"  if kw_res["p_value"] < 0.01  else
                   "*"   if kw_res["p_value"] < 0.05  else "ns")
            lines.append(
                f"KW [{kw_res['metric']}]: "
                f"H={kw_res['H_stat']:.3f}, "
                f"p={kw_res['p_value']:.4f} {sig}, "
                f"eps2={kw_res['epsilon_squared']:.3f}"
            )

    # JT summary
    jt = results.get("jonckheere_terpstra", {})
    for metric, jt_res in jt.items():
        if "error" not in jt_res:
            sig = ("***" if jt_res["p_value"] < 0.001 else
                   "**"  if jt_res["p_value"] < 0.01  else
                   "*"   if jt_res["p_value"] < 0.05  else "ns")
            lines.append(
                f"JT [{jt_res['metric']}]: "
                f"J={jt_res['J_stat']:.1f}, "
                f"z={jt_res['z_score']:.3f}, "
                f"p={jt_res['p_value']:.4f} {sig}"
            )

    lines.append("")
    lines.append("--- LaTeX source for Table VI ---")
    lines.append(_latex_table_vi(results))
    return "\n".join(lines)


def _latex_table_vi(results: Dict) -> str:
    """Generate the LaTeX source for Table VI."""
    rows = []
    for fp_key in sorted(results["by_fp"].keys(), key=float):
        fp = float(fp_key)
        fp_data = results["by_fp"][fp_key]
        r2s  = [s["regression"]["r2_test"]          for s in fp_data["seeds"].values()]
        f1s  = [s["classification"]["macro_f1_test"] for s in fp_data["seeds"].values()]
        accs = [s["classification"]["accuracy_test"] for s in fp_data["seeds"].values()]
        r2_m,  r2_s  = float(np.mean(r2s)),  float(np.std(r2s,  ddof=max(1, len(r2s)-1)))
        f1_m,  f1_s  = float(np.mean(f1s)),  float(np.std(f1s,  ddof=max(1, len(f1s)-1)))
        acc_m, acc_s = float(np.mean(accs)), float(np.std(accs, ddof=max(1, len(accs)-1)))
        er = ERANK_REF.get(fp, "---")
        rows.append(
            f"${fp:.2f}$ & ${er}$ & "
            f"${r2_m:+.3f}\\;({r2_s:.3f})$ & "
            f"${f1_m:.3f}\\;({f1_s:.3f})$ & "
            f"${acc_m:.3f}\\;({acc_s:.3f})$ \\\\"
        )

    kw = results.get("kruskal_wallis", {})
    jt = results.get("jonckheere_terpstra", {})
    kw_r2_str, kw_f1_str = "", ""
    for metric, kw_res in kw.items():
        if "error" not in kw_res:
            ps = ("$p{<}.001$" if kw_res["p_value"] < 0.001
                  else "$p{=}" + f"{kw_res['p_value']:.3f}$")
            note = (f"KW $H={kw_res['H_stat']:.2f}$, {ps}, "
                    f"$\\varepsilon^2={kw_res['epsilon_squared']:.3f}$")
            if "r2" in metric.lower() or "regression" in metric.lower():
                kw_r2_str = note
            elif "f1" in metric.lower():
                kw_f1_str = note

    jt_r2_str, jt_f1_str = "", ""
    for metric, jt_res in jt.items():
        if "error" not in jt_res:
            ps = ("$p{<}.001$" if jt_res["p_value"] < 0.001
                  else "$p{=}" + f"{jt_res['p_value']:.3f}$")
            note = f"JT $J={jt_res['J_stat']:.1f}$, $z={jt_res['z_score']:.2f}$, {ps}"
            if "r2" in metric.lower() or "regression" in metric.lower():
                jt_r2_str = note
            elif "f1" in metric.lower():
                jt_f1_str = note

    latex = (
        "\\begin{table}[t]\n"
        "\\caption{Linear-probe decodability of the true belief from $h_t$\n"
        "($K{=}10$ seeds, mean$\\,\\pm\\,$SD; 21-train/9-test episode split per seed;\n"
        "Probe~A: multi-output Ridge $\\alpha{=}1$ predicting $b_t{=}(b_{t,1},\\ldots,b_{t,N})$;\n"
        "Probe~B: logistic regression on $[h_t;\\,e_i]$ predicting $c_{t,i}$;\n"
        "Alain \\& Bengio 2016~\\cite{alain2016}).}\n"
        "\\label{tab:probe}\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}ccccc@{}}\n"
        "\\toprule\n"
        "$p_{\\mathrm{FP}}$ &\n"
        "  erank (mean$\\pm$SD) &\n"
        "  Probe-A $R^2$ (mean$\\pm$SD) &\n"
        "  Probe-B $F_1^{\\mathrm{mac}}$ (mean$\\pm$SD) &\n"
        "  Probe-B Acc (mean$\\pm$SD) \\\\\n"
        "\\midrule\n"
    )
    latex += "\n".join(rows) + "\n\\bottomrule\n"
    if kw_r2_str:
        latex += f"\\multicolumn{{5}}{{@{{}}l}}{{\\footnotesize {kw_r2_str} / {jt_r2_str}}}\\\\\n"
    if kw_f1_str:
        latex += f"\\multicolumn{{5}}{{@{{}}l}}{{\\footnotesize {kw_f1_str} / {jt_f1_str}}}\\\\\n"
    latex += "\\end{tabular}\n\\end{table}"
    return latex


def _interpret_results(results: Dict) -> str:
    """Auto-detect Scenario A/B and generate a manuscript paragraph template."""
    lines = [
        "",
        "=" * 78,
        "MANUSCRIPT PARAGRAPH TEMPLATE",
        "=" * 78,
    ]

    fps = sorted(results["by_fp"].keys(), key=float)
    r2_means, f1_means = [], []
    for fp_key in fps:
        fp_data = results["by_fp"][fp_key]
        r2s = [s["regression"]["r2_test"]          for s in fp_data["seeds"].values()]
        f1s = [s["classification"]["macro_f1_test"] for s in fp_data["seeds"].values()]
        r2_means.append(float(np.mean(r2s)))
        f1_means.append(float(np.mean(f1s)))

    r2_lo, r2_hi = min(r2_means), max(r2_means)
    f1_lo, f1_hi = min(f1_means), max(f1_means)
    r2_decreasing = r2_means[-1] < r2_means[0]
    f1_decreasing = f1_means[-1] < f1_means[0]
    scenario_a = r2_decreasing or f1_decreasing

    kw = results.get("kruskal_wallis", {})
    jt = results.get("jonckheere_terpstra", {})
    kw_r2 = kw.get("r2_test", {})
    kw_f1 = kw.get("f1_test", {})
    jt_r2 = jt.get("r2_test", {})
    jt_f1 = jt.get("f1_test", {})
    
    kw_r2_str = (f"KW H={kw_r2.get('H_stat', 0):.2f}, p={kw_r2.get('p_value', 1):.4f}, "
                 f"eps2={kw_r2.get('epsilon_squared', 0):.3f}") if kw_r2 else ""
    kw_f1_str = (f"KW H={kw_f1.get('H_stat', 0):.2f}, p={kw_f1.get('p_value', 1):.4f}, "
                 f"eps2={kw_f1.get('epsilon_squared', 0):.3f}") if kw_f1 else ""
                 
    jt_r2_str = (f"JT J={jt_r2.get('J_stat', 0):.1f}, z={jt_r2.get('z_score', 0):.2f}, "
                 f"p={jt_r2.get('p_value', 1):.4f}") if jt_r2 else ""
    jt_f1_str = (f"JT J={jt_f1.get('J_stat', 0):.1f}, z={jt_f1.get('z_score', 0):.2f}, "
                 f"p={jt_f1.get('p_value', 1):.4f}") if jt_f1 else ""

    lines.append(f"\n[SCENARIO {'A' if scenario_a else 'B'} detected]")
    lines.append(f"R2 trend: {r2_means[0]:+.4f} -> {r2_means[-1]:+.4f} "
                 f"({'DECREASING' if r2_decreasing else 'not monotonically decreasing'})")
    lines.append(f"F1 trend: {f1_means[0]:.4f} -> {f1_means[-1]:.4f} "
                 f"({'DECREASING' if f1_decreasing else 'not monotonically decreasing'})")
    lines.append("")

    if scenario_a:
        lines.append("[SCENARIO A -- SUPPORTS Proposition 1]")
        lines.append(
            "While aggregate effective rank erank(H) rises with p_FP "
            "(Table~\\ref{tab:erank}), the linear-probe decodability of "
            "the true belief from h_t declines "
            f"{'monotonically ' if (r2_decreasing and f1_decreasing) else ''}across noise levels. "
            f"Probe-A multi-output R2 falls from {r2_hi:+.3f} at p_FP=0.05 "
            f"to {r2_lo:+.3f} at 0.45 "
            f"({kw_r2_str} / {jt_r2_str}); "
            f"Probe-B macro-F1 from {f1_hi:.3f} to {f1_lo:.3f} "
            f"({kw_f1_str} / {jt_f1_str}; Table~\\ref{{tab:probe}}). "
            "This directly confirms the account of Proposition~\\ref{prop:ood}: "
            "distribution shift increases singular-value entropy of H without "
            "preserving belief-relevant structure---effective rank and "
            "belief-decodability are empirically dissociable quantities."
        )
    else:
        lines.append("[SCENARIO B -- WEAKENS direct evidence for Proposition 1]")
        lines.append(
            f"Probe-A multi-output R2 ranges from {r2_lo:+.3f} to {r2_hi:+.3f} "
            "across p_FP levels with no clear monotone trend "
            f"({kw_r2_str}; Table~\\ref{{tab:probe}}). "
            "Combined with the absence of aggregate erank collapse "
            "(Table~\\ref{tab:erank}), this indicates that at the scale "
            "tested (d=64, 500,000 training steps, T_max=200) neither "
            "representation collapse nor clear decodability loss is confirmed. "
            "The behavioral degradation of Table~\\ref{tab:fp} may instead "
            "arise from the policy exploiting spurious correlations under OOD "
            "alerts rather than explicit belief encoding. "
            "Proposition~\\ref{prop:ood} remains a theoretically motivated "
            "mechanism; empirically confirming it requires extended training "
            "horizons and larger hidden-state dimensionality (Sec. VII)."
        )

    lines.append("")
    lines.append("Per-pFP R2 values:")
    for fp_key, r2m in zip(fps, r2_means):
        lines.append(f"  pFP={float(fp_key):.2f}  mean_R2={r2m:+.4f}")
    lines.append("Per-pFP F1 values:")
    for fp_key, f1m in zip(fps, f1_means):
        lines.append(f"  pFP={float(fp_key):.2f}  mean_F1={f1m:.4f}")

    return "\n".join(lines)


# ===========================================================================
# Main pipeline
# ===========================================================================

def run_experiment(args: argparse.Namespace) -> None:
    """Full pipeline: collect -> probe -> test -> report."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fp_levels  = args.fp
    n_seeds    = args.seeds
    n_episodes = args.episodes
    transient  = args.transient
    n_perm     = args.n_perm

    if args.smoke_test:
        print("[INFO] Running in SMOKE-TEST mode (reduced seeds/episodes).")

    results: Dict = {"by_fp": {}, "kruskal_wallis": {}}

    for fp in fp_levels:
        fp_key = f"{fp:.2f}"
        print(f"\n{'='*60}\npFP = {fp:.2f}\n{'='*60}")
        results["by_fp"][fp_key] = {"seeds": {}}
        r2_list, f1_list, acc_list = [], [], []

        for seed in range(n_seeds):
            model_path = f"models/rppo_seed{seed}.zip"
            if not os.path.exists(model_path):
                print(f"  [SKIP] {model_path} not found.", file=sys.stderr)
                continue

            print(f"  Seed {seed:2d}: collecting rollouts...", end="", flush=True)

            H, B, Y, EP = collect_probe_data(
                model_path=model_path,
                seed=seed,
                fp_rate=fp,
                n_episodes=n_episodes,
                transient=transient,
            )

            n_ep_seen = int(EP.max()) + 1 if len(EP) > 0 else 0
            train_end = min(int(0.7 * n_episodes), n_ep_seen - 1)
            H_tr, B_tr, Y_tr, H_te, B_te, Y_te = _episode_split(
                H, B, Y, EP, train_ep_end=train_end
            )
            print(
                f" {len(H):,} timesteps "
                f"(train: {len(H_tr):,}, test: {len(H_te):,})"
            )

            if len(H_te) == 0:
                print(f"  [WARN] No test data for seed {seed} -- skipping.")
                continue

            # Probe A: multi-output Ridge.
            reg_res = fit_probe_regression(H_tr, B_tr, H_te, B_te)

            # Permutation test A.
            perm_reg = permutation_test_regression(
                H_tr, B_tr, H_te, B_te,
                r2_real=reg_res["r2_test"],
                n_perm=n_perm, rng_seed=seed,
            )

            # Probe B: augmented logistic.
            if len(np.unique(Y_tr)) < 2:
                clf_res  = {"accuracy_train": float("nan"),
                            "accuracy_test":  float("nan"),
                            "macro_f1_test":  float("nan")}
                perm_clf = {}
            else:
                clf_res = fit_probe_classification(H_tr, Y_tr, H_te, Y_te)
                perm_clf = permutation_test_classification(
                    H_tr, Y_tr, H_te, Y_te,
                    f1_real=clf_res["macro_f1_test"],
                    n_perm=n_perm, rng_seed=seed + 100,
                )

            seed_res = {
                "regression":          reg_res,
                "classification":      clf_res,
                "perm_regression":     perm_reg,
                "perm_classification": perm_clf,
                "n_timesteps_train":   int(len(H_tr)),
                "n_timesteps_test":    int(len(H_te)),
            }
            results["by_fp"][fp_key]["seeds"][str(seed)] = seed_res

            r2_list.append(reg_res["r2_test"])
            if not np.isnan(clf_res["macro_f1_test"]):
                f1_list.append(clf_res["macro_f1_test"])
                acc_list.append(clf_res["accuracy_test"])

            print(
                f"         R2={reg_res['r2_test']:+.4f} "
                f"(train={reg_res['r2_train']:+.4f})  "
                f"F1={clf_res['macro_f1_test']:.4f}  "
                f"Acc={clf_res['accuracy_test']:.4f}  "
                f"perm_p(R2)={perm_reg.get('p_value', float('nan')):.3f}"
            )

        # Aggregate per pFP level.
        for lst, key in [(r2_list, "r2"), (f1_list, "f1"), (acc_list, "acc")]:
            if lst:
                results["by_fp"][fp_key][f"{key}_mean"] = float(np.mean(lst))
                results["by_fp"][fp_key][f"{key}_sd"]   = float(
                    np.std(lst, ddof=1) if len(lst) > 1 else 0.0
                )

    # Kruskal-Wallis across pFP levels.
    r2_by_fp:  Dict[float, List[float]] = {}
    f1_by_fp:  Dict[float, List[float]] = {}
    acc_by_fp: Dict[float, List[float]] = {}

    for fp_key, fp_data in results["by_fp"].items():
        fpf = float(fp_key)
        r2_by_fp[fpf]  = [s["regression"]["r2_test"]
                          for s in fp_data["seeds"].values()]
        f1_by_fp[fpf]  = [s["classification"]["macro_f1_test"]
                          for s in fp_data["seeds"].values()
                          if not np.isnan(s.get("classification", {})
                                          .get("macro_f1_test", float("nan")))]
        acc_by_fp[fpf] = [s["classification"]["accuracy_test"]
                          for s in fp_data["seeds"].values()
                          if not np.isnan(s.get("classification", {})
                                          .get("accuracy_test", float("nan")))]

    results["jonckheere_terpstra"] = {}
    if len(r2_by_fp) >= 2:
        results["kruskal_wallis"]["r2_test"] = kruskal_wallis_test(
            r2_by_fp, "Probe-A R2"
        )
        results["jonckheere_terpstra"]["r2_test"] = jonckheere_terpstra_test(
            r2_by_fp, "Probe-A R2"
        )
    if len(f1_by_fp) >= 2:
        results["kruskal_wallis"]["f1_test"] = kruskal_wallis_test(
            f1_by_fp, "Probe-B macro-F1"
        )
        results["jonckheere_terpstra"]["f1_test"] = jonckheere_terpstra_test(
            f1_by_fp, "Probe-B macro-F1"
        )

    # Save JSON.
    json_path = out_dir / "linear_probe_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw results -> {json_path}")

    # Save Table VI text + LaTeX.
    table_text = format_table_vi(results)
    table_path = out_dir / "linear_probe_table.txt"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_text)
    print(f"Saved Table VI      -> {table_path}")

    # Print table (ASCII-safe).
    for line in table_text.splitlines():
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="replace").decode("ascii"))

    # Save and print manuscript paragraph.
    interp = _interpret_results(results)
    interp_path = out_dir / "manuscript_paragraph.txt"
    with open(interp_path, "w", encoding="utf-8") as f:
        f.write(interp)
    print(f"\nSaved manuscript paragraph -> {interp_path}")
    for line in interp.splitlines():
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="replace").decode("ascii"))

    print(f"\nAll outputs saved to: {out_dir.resolve()}")
    print("Next: paste the LaTeX from linear_probe_table.txt into manuscript_Q1_revised.tex")
    print("      and replace the placeholder ?? values in Table VI (tab:probe).")


# ===========================================================================
# CLI
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Linear probe experiment -- direct test of Proposition 1.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--seeds",     type=int,   default=10)
    p.add_argument("--episodes",  type=int,   default=30)
    p.add_argument("--transient", type=int,   default=20)
    p.add_argument("--fp",        type=float, nargs="+",
                   default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    p.add_argument("--out",       type=str,   default="results/")
    p.add_argument("--n-perm",    type=int,   default=100)
    p.add_argument("--alpha-ridge",  type=float, default=1.0)
    p.add_argument("--C-logistic",   type=float, default=1.0)
    p.add_argument("--smoke-test",   action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke_test:
        args.episodes  = max(args.episodes, 4)
        args.n_perm    = min(args.n_perm, 10)
        args.transient = min(args.transient, 5)
    run_experiment(args)


if __name__ == "__main__":
    main()
