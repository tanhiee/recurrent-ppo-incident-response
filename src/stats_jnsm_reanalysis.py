"""Seed-level reanalysis of EXISTING results for the JNSM revision.

No agent is trained or evaluated here. Every input is a released result file or
a cluster training log; every output goes to results/stats_jnsm_reanalysis.json.

  A. Confirmatory family: exact one-sided Mann--Whitney tests on seed means,
     with the Bonferroni threshold for the whole family.
  B. False-alert sweep at the seed level: per-seed OLS slope of the seed mean
     return against p_FP, tested across seeds (the paper previously reported
     only pooled medians for this sweep).
  C. Collapse census: one uniform criterion (a seed whose mean deterministic
     return is negative) applied to every learned-agent condition.
  D. Crossover beta* between Recurrent PPO and the playbook: point estimates
     with the uniform collapse criterion, plus a seed-level bootstrap CI.
  E. Learning curves at N=6 from the training logs (rollout ep_rew_mean):
     is the final checkpoint on a plateau?
  F. Effective rank vs action entropy: within-seed (repeated-measures)
     correlation instead of pooling 90 non-independent cells.
  G. Frame-stacking table: recompute the paired Wilcoxon W+ of MLP-PPO vs
     Recurrent PPO separately for the rollout and deterministic metrics, and
     count ties (rollout returns are logged to 3 significant digits).

Run from src/:  python stats_jnsm_reanalysis.py [--logs DIR]
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def load(name):
    with open(os.path.join(RES, name), encoding='utf8') as f:
        return json.load(f)


def mwu_greater(x, y):
    """Exact one-sided Mann--Whitney: x stochastically greater than y."""
    r = stats.mannwhitneyu(x, y, alternative='greater', method='exact')
    n, m = len(x), len(y)
    delta = (2 * r.statistic - n * m) / (n * m)
    return {'U': float(r.statistic), 'p_one_sided': float(r.pvalue),
            'cliffs_delta': float(delta), 'n': n, 'm': m,
            'wins': f'{sum(a > b for a, b in zip(x, y))}/{min(n, m)} (paired by index)'}


def wplus(diff):
    d = np.asarray(diff, float)
    d = d[d != 0]
    ranks = stats.rankdata(np.abs(d))
    return float(ranks[d > 0].sum())


def wilcoxon(x, y=None, alternative='two-sided'):
    d = np.asarray(x, float) - (0 if y is None else np.asarray(y, float))
    r = stats.wilcoxon(d, alternative=alternative, method='exact')
    return {'W_plus': wplus(d), 'p': float(r.pvalue), 'alternative': alternative,
            'n_positive': int((d > 0).sum()), 'n': int(len(d))}


# --------------------------------------------------------------------------- A
def confirmatory():
    c6 = load('canonical_n6.json')['agents']
    sc = load('canonical_scalability.json')
    pom = load('pomit_indistribution_retrain.json')['deterministic_50ep_eval_seeds_0_to_6']
    fs = load('frame_stack_ablation.json')
    b4 = load('beta_retrain.json')['per_seed']
    seeds = lambda a: c6[a]['per_seed_means']
    fam = {
        'N6 playbook > RPPO': mwu_greater(seeds('playbook'), seeds('rppo')),
        'N16 playbook > RPPO': mwu_greater(sc['N16']['agents']['playbook']['per_seed_means'],
                                           sc['N16']['agents']['rppo']['per_seed_means']),
        'N24 playbook > RPPO': mwu_greater(sc['N24']['agents']['playbook']['per_seed_means'],
                                           sc['N24']['agents']['rppo']['per_seed_means']),
        'N6 MLP-PPO > RPPO': mwu_greater(seeds('mlpppo'), seeds('rppo')),
        'N16 MLP-PPO > RPPO': mwu_greater(sc['N16']['agents']['mlpppo']['per_seed_means'],
                                          sc['N16']['agents']['rppo']['per_seed_means']),
        'N24 MLP-PPO > RPPO': mwu_greater(sc['N24']['agents']['mlpppo']['per_seed_means'],
                                          sc['N24']['agents']['rppo']['per_seed_means']),
        'p_omit=0.30 retrain MLP-PPO > RPPO (deterministic)':
            mwu_greater(pom['mlpppo']['per_seed_means'], pom['rppo']['per_seed_means']),
        'frame stack k=2 > RPPO (deterministic, seeds 0-8)':
            mwu_greater(fs['stack_k2']['deterministic_50ep_eval']['per_seed_means'],
                        fs['rppo_deterministic_50ep_baseline_0_to_8']['per_seed_means']),
        'beta=0.4 MLP-PPO > playbook (7 matched)':
            mwu_greater(b4['mlpppo']['returns'], b4['playbook']['returns']),
        'beta=0.4 MLP-PPO > RPPO':
            mwu_greater(b4['mlpppo']['returns'], b4['rppo']['returns']),
    }
    m, alpha = len(fam), 0.05
    pmax = max(v['p_one_sided'] for v in fam.values())
    return {'tests': fam, 'm': m, 'family_alpha': alpha, 'sidedness': 'one-sided',
            'bonferroni_threshold': alpha / m, 'max_p': pmax,
            'all_significant_after_bonferroni': bool(pmax < alpha / m)}


# --------------------------------------------------------------------------- B
def fp_seed_level():
    per = defaultdict(list)          # (agent, pFP, seed) -> returns
    wasted = defaultdict(list)
    with open(os.path.join(RES, 'fp_robustness_episodes.csv'), encoding='utf8') as f:
        for r in csv.DictReader(f):
            k = (r['agent'], float(r['pFP']), int(r['seed']))
            per[k].append(float(r['return']))
            wasted[k].append(float(r['wasted']))
    agents = sorted({k[0] for k in per})
    levels = sorted({k[1] for k in per})
    seeds = sorted({k[2] for k in per})
    out = {'levels': levels, 'n_seeds': len(seeds), 'episodes_per_cell': len(per[next(iter(per))])}
    slopes, rel = {}, {}
    for a in agents:
        sl, rd = [], []
        for s in seeds:
            y = [np.mean(per[(a, p, s)]) for p in levels]
            sl.append(float(np.polyfit(levels, y, 1)[0]))
            rd.append(float((y[-1] - y[0]) / abs(y[0])))
        slopes[a], rel[a] = sl, rd
        out[a] = {'slope_per_unit_pFP': {'median': float(np.median(sl)), 'mean': float(np.mean(sl)),
                                         'n_negative': int(sum(v < 0 for v in sl))},
                  'per_seed_relative_change_0.05_to_0.45': {'median': float(np.median(rd)),
                                                             'min': float(min(rd)), 'max': float(max(rd))},
                  'slope_vs_zero': wilcoxon(sl, alternative='less'),
                  'per_seed_slopes': sl}
    out['rppo_vs_mlpppo_slopes_unpaired'] = {
        k: float(v) for k, v in zip(('U', 'p_one_sided'),
                                    stats.mannwhitneyu(slopes['rppo'], slopes['mlpppo'],
                                                       alternative='less', method='exact'))}
    out['rppo_vs_mlpppo_slopes_paired'] = wilcoxon(slopes['rppo'], slopes['mlpppo'], alternative='less')
    out['rppo_vs_playbook_slopes_unpaired'] = {
        k: float(v) for k, v in zip(('U', 'p_one_sided'),
                                    stats.mannwhitneyu(slopes['rppo'], slopes['playbook'],
                                                       alternative='less', method='exact'))}
    out['rppo_vs_mlpppo_relative_change_unpaired'] = {
        k: float(v) for k, v in zip(('U', 'p_one_sided'),
                                    stats.mannwhitneyu(rel['rppo'], rel['mlpppo'],
                                                       alternative='less', method='exact'))}
    return out


# --------------------------------------------------------------------------- C
def collapse_census():
    c6 = load('canonical_n6.json')['agents']
    sc = load('canonical_scalability.json')
    pom = load('pomit_indistribution_retrain.json')['deterministic_50ep_eval_seeds_0_to_6']
    b4 = load('beta_retrain.json')['per_seed']
    a5 = load('a5_beta_crossover.json')['by_beta']
    fs = load('frame_stack_ablation.json')
    cond = {
        'rppo': {'N6': c6['rppo']['per_seed_means'],
                 'N16': sc['N16']['agents']['rppo']['per_seed_means'],
                 'N24': sc['N24']['agents']['rppo']['per_seed_means'],
                 'p_omit=0.30': pom['rppo']['per_seed_means'],
                 'beta=0.4': b4['rppo']['returns'],
                 'beta=0.5': a5['0.50']['per_seed_means'],
                 'beta=0.6': a5['0.60']['per_seed_means']},
        'mlpppo': {'N6': c6['mlpppo']['per_seed_means'],
                   'N16': sc['N16']['agents']['mlpppo']['per_seed_means'],
                   'N24': sc['N24']['agents']['mlpppo']['per_seed_means'],
                   'p_omit=0.30': pom['mlpppo']['per_seed_means'],
                   'beta=0.4': b4['mlpppo']['returns']},
        'frame_stack': {'k=2': fs['stack_k2']['deterministic_50ep_eval']['per_seed_means'],
                        'k=4': fs['stack_k4']['deterministic_50ep_eval']['per_seed_means']},
    }
    out = {'criterion': 'seed mean deterministic return < 0'}
    for agent, d in cond.items():
        tot = col = 0
        rows = {}
        for c, v in d.items():
            bad = [i for i, x in enumerate(v) if x < 0]
            rows[c] = {'n_seeds': len(v), 'collapsed_seed_indices': bad,
                       'collapsed_values': [v[i] for i in bad]}
            tot += len(v)
            col += len(bad)
        out[agent] = {'conditions': rows, 'collapsed': col, 'total_runs': tot}
    # Fisher exact test, RPPO vs MLP-PPO collapse counts over all trained runs.
    r, mlp = out['rppo'], out['mlpppo']
    table = [[r['collapsed'], r['total_runs'] - r['collapsed']],
             [mlp['collapsed'] + out['frame_stack']['collapsed'],
              mlp['total_runs'] + out['frame_stack']['total_runs']
              - mlp['collapsed'] - out['frame_stack']['collapsed']]]
    out['fisher_rppo_vs_feedforward'] = {'table': table,
                                         'p_one_sided': float(stats.fisher_exact(table, 'greater')[1])}
    return out


# --------------------------------------------------------------------------- D
def crossover(levels, diff):
    """First beta at which diff (RPPO - playbook) turns from <=0 to >0 (linear)."""
    for (b0, d0), (b1, d1) in zip(zip(levels, diff), zip(levels[1:], diff[1:])):
        if d0 <= 0 < d1:
            return b0 + (b1 - b0) * (-d0) / (d1 - d0)
    return float('nan') if diff[-1] <= 0 else levels[0]


def beta_star(B=20000, rng_seed=0):
    c6 = load('canonical_n6.json')['agents']
    b4 = load('beta_retrain.json')['per_seed']
    a5 = load('a5_beta_crossover.json')['by_beta']
    sw = load('beta_sweep.json')['by_beta']
    levels = [0.0, 0.4, 0.5, 0.6]
    rppo = [np.array(c6['rppo']['per_seed_means']), np.array(b4['rppo']['returns']),
            np.array(a5['0.50']['per_seed_means']), np.array(a5['0.60']['per_seed_means'])]
    pb = [np.array(sw[k]['playbook']['per_seed_means']) for k in ('0.00', '0.40', '0.50', '0.60')]

    def est(r, p, kind):
        if kind == 'mean_all':
            rv = [x.mean() for x in r]
        elif kind == 'mean_noncollapsed':
            rv = [x[x >= 0].mean() if (x >= 0).any() else -np.inf for x in r]
        else:
            rv = [np.median(x) for x in r]
        pv = [np.median(x) if kind == 'median' else x.mean() for x in p]
        return crossover(levels, [a - b for a, b in zip(rv, pv)])

    rng = np.random.default_rng(rng_seed)
    out = {'levels': levels, 'rppo_seeds_per_level': [len(x) for x in rppo],
           'playbook_seeds_per_level': [len(x) for x in pb], 'B': B,
           'collapse_criterion': 'seed mean < 0 (same criterion as the collapse census)',
           'note': 'RPPO seeds at different beta are separate training runs, so seeds are '
                   'resampled independently within each (agent, beta) cell.'}
    for kind in ('mean_noncollapsed', 'median', 'mean_all'):
        point = est(rppo, pb, kind)
        boots = []
        for _ in range(B):
            r = [x[rng.integers(0, len(x), len(x))] for x in rppo]
            p = [x[rng.integers(0, len(x), len(x))] for x in pb]
            boots.append(est(r, p, kind))
        boots = np.array(boots)
        ok = boots[~np.isnan(boots)]
        out[kind] = {'point': float(point),
                     'ci95_percentile': [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))],
                     'boot_median': float(np.median(ok)),
                     'frac_no_crossover_by_0.6': float(np.isnan(boots).mean())}
    return out


# --------------------------------------------------------------------------- E
NUM = r'(-?[0-9.]+(?:e[+-]?[0-9]+)?)'


def parse_log(path):
    """Return a list (one per seed) of (timesteps, ep_rew_mean) arrays."""
    runs, cur, rew = [], [], None
    with open(path, encoding='utf8', errors='replace') as f:
        for line in f:
            m = re.search(r'ep_rew_mean\s*\|\s*' + NUM, line)
            if m:
                rew = float(m.group(1))
                continue
            m = re.search(r'total_timesteps\s*\|\s*' + NUM, line)
            if m and rew is not None:
                t = int(float(m.group(1)))
                if cur and t < cur[-1][0]:
                    runs.append(np.array(cur))
                    cur = []
                cur.append((t, rew))
                rew = None
    if cur:
        runs.append(np.array(cur))
    return runs


def learning_curves(log_dir):
    files = {'rppo': 'train_10seeds_76146.log', 'mlpppo': 'train_mlppo_10seeds_76173.log'}
    out, curves = {}, {}
    for agent, fn in files.items():
        runs = parse_log(os.path.join(log_dir, fn))
        curves[agent] = runs
        last10, prev10, slope25, final = [], [], [], []
        for r in runs:
            n = len(r)
            y = r[:, 1]
            last10.append(y[int(0.9 * n):].mean())
            prev10.append(y[int(0.8 * n):int(0.9 * n)].mean())
            tail = r[int(0.75 * n):]
            slope25.append(float(stats.theilslopes(tail[:, 1], tail[:, 0] / 1e5)[0]))
            final.append(float(y[-1]))
        out[agent] = {
            'log': fn, 'n_seeds': len(runs), 'points_per_seed': [len(r) for r in runs],
            'final_points': final,
            'mean_last10pct': [float(v) for v in last10],
            'mean_prev10pct': [float(v) for v in prev10],
            'change_last_vs_prev10pct': wilcoxon(last10, prev10),
            'per_seed_change_last_minus_prev10pct': [float(a - b) for a, b in zip(last10, prev10)],
            'theil_sen_slope_last25pct_per_100k_steps': {
                'per_seed': slope25, 'median': float(np.median(slope25)),
                'test_vs_zero': wilcoxon(slope25)},
            'peak_point_mean': float(np.mean([r[:, 1].max() for r in runs])),
            'timestep_of_peak_median': float(np.median([r[np.argmax(r[:, 1]), 0] for r in runs])),
        }
    return out, curves


def plot_curves(curves, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Same agent colours as Figs. 2-4 of the paper; series also differ in dash
    # and are direct-labeled.
    style = {'mlpppo': ('#0277BD', '-', 'MLP-PPO'), 'rppo': ('#C62828', '--', 'Recurrent PPO')}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for agent in ('mlpppo', 'rppo'):
        col, ls, name = style[agent]
        runs = curves[agent]
        n = min(len(r) for r in runs)
        t = runs[0][:n, 0] / 1e3
        Y = np.stack([r[:n, 1] for r in runs])
        med = np.median(Y, 0)
        q1, q3 = np.percentile(Y, 25, 0), np.percentile(Y, 75, 0)
        ax.fill_between(t, q1, q3, color=col, alpha=0.15, lw=0)
        ax.plot(t, med, color=col, lw=1.5, ls=ls)
        ax.annotate(name, (t[-1], med[-1]), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=8, color='#333333')
    ax.set_xlabel('Training steps (thousands)')
    ax.set_ylabel('Rollout return (last 100 episodes)')
    ax.set_ylim(-12500, 5000)
    ax.set_xlim(0, 590)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.replace('.pdf', '.png'), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- F
def erank_entropy():
    by = defaultdict(list)
    with open(os.path.join(RES, 'erank_empirical_9fp.csv'), encoding='utf8') as f:
        for r in csv.DictReader(f):
            by[int(r['seed_idx'])].append((float(r['erank']), float(r['action_entropy'])))
    rho = []
    for s in sorted(by):
        e, h = zip(*by[s])
        rho.append(float(stats.spearmanr(e, h)[0]))
    return {'within_seed_spearman': rho, 'median': float(np.median(rho)),
            'n_positive': int(sum(r > 0 for r in rho)), 'test_vs_zero': wilcoxon(rho)}


# --------------------------------------------------------------------------- G
def framestack_check(log_dir):
    fs = load('frame_stack_ablation.json')
    mlp_det = fs['statistical_comparison_vs_mlpppo']['mlp_baseline_seeds_0_to_8']['values']
    rppo_det = fs['rppo_deterministic_50ep_baseline_0_to_8']['per_seed_means']
    rppo_roll = fs['rppo_training_rollout_baseline']['per_seed_returns_0_to_8']
    mlp_runs = parse_log(os.path.join(log_dir, 'train_mlppo_10seeds_76173.log'))
    mlp_roll = [float(r[-1, 1]) for r in mlp_runs][:9]
    out = {'mlp_rollout_final_seeds_0_8': mlp_roll,
           'deterministic': wilcoxon(mlp_det, rppo_det, 'greater'),
           'rollout': wilcoxon(mlp_roll, rppo_roll, 'greater'),
           'mwu_deterministic': mwu_greater(mlp_det, rppo_det),
           'mwu_rollout': mwu_greater(mlp_roll, rppo_roll),
           'cross_group_ties_rollout': {
               'k2': len(set(fs['stack_k2']['per_seed_returns']) & set(rppo_roll)),
               'k4': len(set(fs['stack_k4']['per_seed_returns']) & set(rppo_roll)),
               'mlp': len(set(mlp_roll) & set(rppo_roll))}}
    ties = {}
    for name, a, b in (('k2_rollout', fs['stack_k2']['per_seed_returns'], rppo_roll),
                       ('k4_rollout', fs['stack_k4']['per_seed_returns'], rppo_roll),
                       ('mlp_rollout', mlp_roll, rppo_roll)):
        allv = list(a) + list(b)
        ties[name] = {'tied_values_within_pooled_sample': len(allv) - len(set(allv)),
                      'tied_abs_paired_differences':
                          len(np.abs(np.subtract(a, b))) - len(set(np.abs(np.subtract(a, b))))}
    out['ties'] = ties
    return out


# --------------------------------------------------------------------------- H
def round3():
    """Round-3 review: paired Wilcoxon beside every confirmatory Mann--Whitney,
    seed-level test for the belief filter, tail risk at N=6, omission means."""
    c6 = load('canonical_n6.json')['agents']
    sc = load('canonical_scalability.json')
    pom = load('pomit_indistribution_retrain.json')['deterministic_50ep_eval_seeds_0_to_6']
    fs = load('frame_stack_ablation.json')
    b4 = load('beta_retrain.json')['per_seed']
    pairs = {
        'N6 playbook > RPPO': (c6['playbook']['per_seed_means'], c6['rppo']['per_seed_means']),
        'N6 MLP-PPO > RPPO': (c6['mlpppo']['per_seed_means'], c6['rppo']['per_seed_means']),
        'N16 playbook > RPPO': (sc['N16']['agents']['playbook']['per_seed_means'], sc['N16']['agents']['rppo']['per_seed_means']),
        'N16 MLP-PPO > RPPO': (sc['N16']['agents']['mlpppo']['per_seed_means'], sc['N16']['agents']['rppo']['per_seed_means']),
        'N24 playbook > RPPO': (sc['N24']['agents']['playbook']['per_seed_means'], sc['N24']['agents']['rppo']['per_seed_means']),
        'N24 MLP-PPO > RPPO': (sc['N24']['agents']['mlpppo']['per_seed_means'], sc['N24']['agents']['rppo']['per_seed_means']),
        'p_omit=0.30 MLP-PPO > RPPO': (pom['mlpppo']['per_seed_means'], pom['rppo']['per_seed_means']),
        'frame stack k=2 > RPPO': (fs['stack_k2']['deterministic_50ep_eval']['per_seed_means'],
                                   fs['rppo_deterministic_50ep_baseline_0_to_8']['per_seed_means']),
        'beta=0.4 MLP-PPO > playbook': (b4['mlpppo']['returns'], b4['playbook']['returns']),
        'beta=0.4 MLP-PPO > RPPO': (b4['mlpppo']['returns'], b4['rppo']['returns']),
    }
    fam = {k: {'mann_whitney': mwu_greater(a, b), 'wilcoxon': wilcoxon(a, b, 'greater')}
           for k, (a, b) in pairs.items()}
    n6_family = [k for k in fam if not k.startswith(('N16', 'N24'))]
    m = len(n6_family)
    out = {'family_without_N16_N24': n6_family, 'm': m, 'bonferroni_threshold': 0.05 / m,
           'max_mwu_p_in_family': max(fam[k]['mann_whitney']['p_one_sided'] for k in n6_family),
           'tests': fam}
    # belief filter (A7): only per-seed means were recorded
    a7 = load('a7_belief_oracle.json')
    bel = [float(x) for x in a7['per_seed_means']]
    mlp = c6['mlpppo']['per_seed_means']
    out['belief_filter_vs_mlpppo'] = {
        'mann_whitney': {k: float(v) for k, v in zip(('U', 'p_two_sided'),
                         stats.mannwhitneyu(bel, mlp, alternative='two-sided', method='exact'))},
        'wilcoxon_paired': wilcoxon(bel, mlp, 'two-sided')}
    # tail risk at N=6 from the per-episode file
    ep = defaultdict(list)
    with open(os.path.join(RES, 'canonical_n6_episodes.csv'), encoding='utf8') as f:
        for r in csv.DictReader(f):
            ep[r['agent']].append(float(r['return']))
    pb_min = min(ep['playbook'])
    out['tail_n6'] = {a: {'p5': float(np.percentile(v, 5)),
                          'cvar5': float(np.mean(np.sort(v)[:max(1, int(0.05 * len(v)))])),
                          'frac_below_playbook_min': float(np.mean(np.array(v) < pb_min)),
                          'n': len(v)} for a, v in ep.items()}
    out['tail_n6']['playbook_min'] = pb_min
    # omission sweep: means beside medians
    om = {}
    with open(os.path.join(RES, 'omission_summary.csv'), encoding='utf8') as f:
        for r in csv.DictReader(f):
            om.setdefault(r['agent'], {})[r['p_omit']] = {'median': float(r['median']),
                                                          'mean': float(r['mean']),
                                                          'sd': float(r['sd'])}
    out['omission_mean_change_0_to_0.5'] = {
        a: {'mean_0': v['0.0']['mean'], 'mean_0.5': v['0.5']['mean'],
            'rel_change': (v['0.5']['mean'] - v['0.0']['mean']) / abs(v['0.0']['mean']),
            'sd_0': v['0.0']['sd'], 'sd_0.5': v['0.5']['sd']} for a, v in om.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default=os.path.join(ROOT, 'final_evidence', 'logs'))
    ap.add_argument('--fig', default=os.path.join(HERE, 'figures', 'learning_curves_n6.pdf'))
    a = ap.parse_args()
    lc, curves = learning_curves(a.logs)
    res = {'A_confirmatory_family': confirmatory(),
           'B_fp_sweep_seed_level': fp_seed_level(),
           'C_collapse_census': collapse_census(),
           'D_beta_star': beta_star(),
           'E_learning_curves_n6': lc,
           'F_erank_entropy_within_seed': erank_entropy(),
           'G_framestack_wilcoxon': framestack_check(a.logs),
           'H_round3': round3()}
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    plot_curves(curves, a.fig)
    with open(os.path.join(RES, 'stats_jnsm_reanalysis.json'), 'w', encoding='utf8') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:200])
    print('wrote results/stats_jnsm_reanalysis.json and', a.fig)


if __name__ == '__main__':
    main()
