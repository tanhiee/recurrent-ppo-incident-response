# Reproducibility package

Manuscript: *The Cost of Recurrent PPO under a Shared Configuration in Alert-Driven Incident Response: Seed-Level Analysis under Sensor Noise.*

Every quantitative claim in the paper is produced by a script in `code/` and stored in
`results/`. No number in the manuscript is hand-entered, estimated, or rounded from
memory. This file maps each claim to the script and the file that produced it.

```
manuscript/   main.tex, supplementary.tex
code/         38 Python scripts + requirements.txt
results/      17 data files (JSON/CSV) — the authority for every number
models/       62 trained checkpoints
figures/      the 4 figures the manuscript includes
```

## Setup

```bash
pip install -r code/requirements.txt
cd code                      # all scripts expect to run from here
# results/ and models/ must sit alongside code/ — the scripts use relative paths
```

## Claim → script → data

| Manuscript element | Script | Data file |
|---|---|---|
| **Table: canonical $N{=}6$ benchmark** (3 agents, unmasked) | `eval_canonical_n6.py` | `canonical_n6.json`, `canonical_n6_episodes.csv` |
| **Table: false-positive robustness** (3 agents, 4 levels) | `measure_fp_robustness.py` | `fp_robustness_summary.csv`, `fp_robustness_episodes.csv` |
| **Table: alert-omission sweep** (3 agents, 6 levels) | `measure_omission_sweep.py` | `omission_summary.csv`, `omission_episodes.csv` |
| **Table: scalability $N\in\{16,24\}$** | `eval_scalability_per_episode.py` | `canonical_scalability.json` / `scalability_episodes.csv` |
| **Playbook variants under beta** (`published`, `aggressive`, `k=1`, `k=2`, `selective_server_preempt`) | `playbook_variants.py`, `sweep_playbook_variants.py`, `eval_r2_r3_checkpoints.py` | `playbook_variants.json`, `playbook_variants_episodes.csv` |
| **Beta sweep, playbook exact** | `measure_beta_sweep.py`, `gen_fig_beta_crossover.py` | `beta_sweep.json`, `beta_sweep_episodes.csv` |
| **A4: beta=0.4 in-distribution retraining** | `run_A4_beta_retrain.sh`, `stats_beta.py` | `beta_retrain.json`, `beta_retrain_tests.json` |
| **A5: beta in {0.5, 0.6} in-distribution retraining & crossover** | `run_A5_beta_crossover.sh`, `eval_r2_r3_checkpoints.py` | `a5_beta_crossover.json`, `beta_behavioral_analysis.json` |
| **A7: Factored mean-field belief-filter MLP-PPO** | `run_A7_oracle.sh`, `belief_oracle.py` | `a7_belief_meanfield.json` (legacy alias `a7_belief_oracle.json`), `logs/A7_belief_meanfield_86853.log` |
| **Feed-forward erank control** | `erank_mlp_control.py` | `erank_mlp_control.json` |
| **Unpaired between-agent tests, effect sizes** | `stats_unpaired.py` | `stats_unpaired.json` |
| **Seed-level hierarchy test + Fig. seed-level** | `stats_seed_level.py`, `gen_fig_seed_level.py` | `stats_seed_level.json` |
| **A2: in-distribution retraining at $p_\text{omit}=0.30$** (rollout + 50-ep deterministic) | `run_A2_pomit_retrain.sh`, `eval_r2_r3_checkpoints.py` | `pomit_indistribution_retrain.json` |
| **A2 evaluation anchor** (seed 0, deterministic) | `run.py evaluate` | `pomit_eval_anchor_seed0.json` |
| **A3: frame-stack ablation, $k\in\{2,4\}$** (rollout + 50-ep deterministic vs RPPO & MLP-PPO) | `run_A3_stack_ablation.sh`, `frame_stack.py`, `eval_r2_r3_checkpoints.py` | `frame_stack_ablation.json` |
| **Table: linear-probe decodability** ($R^2$, macro-$F_1$, accuracy, erank) | `linear_probe_experiment.py` | `linear_probe_results.json` |
| **Table: pre-activation norms and saturation** | `measure_preactivation.py` | `preactivation_empirical.csv` |
| **Figure: effective rank / hidden state** | `gen_fig3_empirical.py` | `erank_empirical_9fp.csv` |
| **Figure: FP robustness** | `gen_fig2_fp_robustness.py` | reads `fp_robustness_summary.csv` |
| Bound constants $C_1,C_2,C_3,R_{\max}$ | `compute_bound_constants.py` | `bound_constants.json` |
| Target-variance control (repeated measures: MSE vs implied variance) | `stats_target_variance.py` / `probe_confound_control.py` | `stats_target_variance.json` / `probe_confound_control.json` |
| Probe-from-observation control ($R^2(h_t)$ vs $R^2(o_t)$) | `probe_input_control.py` | `probe_input_control.json` |
| All trend tests (per-seed slopes, Wilcoxon, Page's $L$) | `stats_repeated_measures.py` | `stats_repeated_measures.json` |
| erank–action-entropy correlation | `compute_erank_correlation.py` | `erank_empirical_9fp.csv` |
| Zero ground-truth leakage | `audit_ground_truth_access.py`, `test_mask_leakage.py` | assertions (exit 0) |

## Headline numbers and where to read them

| Claim | Value | File |
|---|---|---|
| $N{=}6$ median: MLP-PPO / playbook / RPPO | 4666.7 / 4599.4 / 3790.3 | `canonical_n6.json` |
| RPPO degradation over $p_{\mathrm{FP}}$ | $-75.9\%$ (3878.3 → 934.3) | `fp_robustness_summary.csv` |
| MLP-PPO degradation, same sweep | $-2.8\%$ (4662.2 → 4533.3) | same |
| RPPO degradation over $p_{\mathrm{omit}}$ | $-62.9\%$ (3728.4 → 1383.3) | `omission_summary.csv` |
| MLP-PPO degradation, same sweep | $-3.6\%$ (4649.5 → 4479.9) | same |
| Effective rank rises | 23.37 → 26.76 | `erank_empirical_9fp.csv` |
| Probe $R^2$ falls | 0.804 → 0.599 | `linear_probe_results.json` |
| Probe $R^2$ margin of $h_t$ over $o_t$ | +0.050 → +0.097 | `probe_input_control.json` |
| Saturated LSTM coordinates | 0.0000% at every noise level | `preactivation_empirical.csv` |
| Trend tests (all) | 10/10 or 8/10 seeds, Wilcoxon $p=0.002$–$0.010$ | `stats_repeated_measures.json` |

## Reproduction

```bash
python eval_canonical_n6.py            --seeds 10 --episodes 50
python eval_scalability_per_episode.py --seeds 10 --episodes 50 --scales 16 24
python measure_fp_robustness.py        --seeds 10 --episodes 50 \
                                       --agents rppo mlpppo playbook
python measure_omission_sweep.py       --seeds 10 --episodes 20 \
                                       --agents playbook rppo mlpppo
python linear_probe_experiment.py      --seeds 10 --episodes 30 --transient 20
python measure_preactivation.py        --fp 0.05 0.15 0.30 0.45 --episodes 10
python probe_input_control.py          --seeds 10 --episodes 30
python probe_confound_control.py       # reads the probe JSON, no rollouts
python stats_target_variance.py        # repeated-measures test on target variance
python stats_repeated_measures.py      # reads the JSONs/CSVs, no rollouts
python compute_bound_constants.py
python audit_ground_truth_access.py && python test_mask_leakage.py
```

### Two controls added after review

`erank_mlp_control.py` applies the LSTM erank protocol unchanged to MLP-PPO's
penultimate layer. Rank rises 27.60 -> 30.14, 10/10 seeds, p=0.002 -- HIGHER
than the LSTM's 23.37 -> 26.76. The rank rise is therefore a generic response
to a noisier input, not a recurrence phenomenon. The manuscript says so and
narrows the dissociation to the conjunction (rank up AND decodability down)
within the recurrent policy.

`stats_unpaired.py` replaces the paired Wilcoxon as the primary between-agent
test, since the runs are independent and the playbook is never trained. The
result is stronger, not weaker: Mann-Whitney p <= 0.0014 with Cliff's delta =
+1.00 everywhere except MLP-PPO at N=6 (+0.80); a 100k-relabelling permutation
test agrees.

### Playbook variants: is the beta collapse a strawman?

Reviewers asked whether the published playbook's collapse under beta is an artefact
of a weak rule. `sweep_playbook_variants.py` answers it with two stronger rules,
neither of them trained, so all curves are exact.

    beta    published   aggressive    k=1     k=2
    0.00       4594.0       -742.4   1856.0  2891.2
    0.40       3341.4       -742.4   1769.8  2532.9
    0.50       2177.1       -742.4   1725.4  2432.2
    0.80     -23359.9       -742.4   1645.2  1891.9

Half right. Giving up on the confirmation after k=2 attempts prevents the
catastrophe (-35% over beta in [0,0.8] against the published rule's -608%), so the
unbounded waiting IS what produces the collapse. But restoring on first alert
without investigating is not the missing baseline: flat at -742.4 everywhere,
because it pays 113.89 wasted restorations per episode at p_FP=0.15. And the
conclusion survives: the best hand-written rule at each level still falls below the
recurrent policy's measured 3081.9 from beta=0.5 (2432.2).

The manuscript therefore claims only that beta degrades HAND-WRITTEN control faster
than learned control. It does NOT claim memory pays -- the memoryless MLP-PPO leads
the recurrent policy at every level measured.

CAUTION for anyone extending playbook_variants.py: the give-up counter must survive
a silent step. A missed confirmation looks exactly like silence, and an earlier
version reset the counter there, which made the adaptive rule collapse back into
the published one (identical numbers at every beta). The self-check in
`playbook_variants.demo()` now covers that case.

### Beta sweep and the crossing

`measure_beta_sweep.py` exploits an asymmetry: the playbook is never trained, so its
curve is EXACT at every beta for the cost of evaluation alone, while the learned
agents would need retraining at each level. It reproduces the canonical benchmark at
beta=0 to the digit (playbook 4594.0) and the independent A4 job at beta=0.4 to
0.18% (3341.4 vs 3335.4).

    beta   0.0     0.1     0.2     0.3     0.4     0.5     0.6      0.9
    pb   4594.0  4441.2  4222.5  3854.3  3341.4  2177.1  -264.7  -68830.9

The decline is convex, not linear: a linear reading of the 0.0 and 0.4 anchors
predicts 2706 at beta=0.6 against a measured -265. Mechanism, from the episode file:
wasted restorations are exactly 0.00 at EVERY level, so the playbook never restores
a clean host -- it never obtains the confirming investigation, genuine compromises
go unremediated, and the age-capped penalty accumulates.

Holding the recurrent policy at its measured beta=0.4 level (3081.9), the curves
cross at beta ~ 0.42. THIS IS A CONDITIONAL: the recurrent curve is measured in
distribution at beta=0 and 0.4 only. `run_A5_beta_crossover.sh` is sized to test it
inside one 24 h job (7 seeds x {0.5, 0.6} x rppo only = 14 train+eval blocks at the
~96 min/block rate measured from the A4 log).

### A4: beta = 0.4 -- EXECUTED

`run_A4_beta_retrain.sh` ran as job 86054 (`A4_beta_86054.log`). 36 `[sensor]
INVESTIGATE_FN_RATE = 0.4` lines confirm the rate took effect; all 21 result blocks
are `episodes_per_seed=50` DETERMINISTIC evaluations, so A4 has cleaner provenance
than A2/A3 (which report training ep_rew_mean). 7 of 10 seeds completed before the
wall-clock limit cancelled the job at seed 7; the rest are excluded, not selected.

    playbook 3335.4 +/- 102.5   mlpppo 3956.5 +/- 206.2   rppo 3081.9 +/- 276.0

MLP-PPO beats the recurrent policy 7/7 (U=49, p=0.0003, Cliff's delta=+1.00, 22.1%).
The negative result therefore survives the regime built to overturn it. The
hierarchy reorders: against beta=0, playbook -27.4%, mlpppo -8.8%, rppo -3.4%, so
the playbook's lead collapses 30.6% -> 7.6% (delta +1.00 -> +0.55, p=0.049).

NOT run in this job: the learning-rate sweep and the GRU control (0 `[optim]` and 0
`[arch]` lines). The optimization-tax hypothesis therefore remains untested.

### A4 scripts: lr sweep and GRU still prepared, not run

`run_A4_beta_retrain.sh` and `stats_beta.py` are released ready to run but
produce **no number in this manuscript**, because the job has not executed.
A4 retrains all agents at `INVESTIGATE_FN_RATE` beta=0.4 -- the regime where a
single investigation no longer settles a host's status and recurrence is
predicted to help -- and runs the minimum recurrent-specific learning-rate
sweep (1e-4, 2.5e-4) plus the GRU control. `stats_beta.py` aborts if the job
logs lack the `[sensor] INVESTIGATE_FN_RATE` line, since without it the run
silently used nominal semantics.

`run.py` gained a real `--lr` flag for this (`run._apply_lr`): it overrides the
configured learning rate, asserts the override took, prints `[optim]
learning_rate = ...`, and is encoded by `_run_tag()`. Before this flag there
was no way to change the learning rate from the command line at all.

`gru_policy.py` supplies the GRU cell the reviewers asked for. sb3-contrib hardcodes
`nn.LSTM` and threads a 2-tuple `(h, c)` state through its buffers, so rather than
fork it, `GRUAsLSTM` wraps `nn.GRU` behind the LSTM signature: it accepts `(h, c)`,
uses only `h`, and returns `c` untouched. The recurrence is pure GRU (verified by a
self-check that perturbs `c` and asserts the output is unchanged) and every
downstream shape is preserved. Reach it with `run.py --cell gru`; `_run_tag()`
appends `_gru`, so it cannot overwrite the nominal LSTM checkpoints. Verified to
train and save end to end at `--timesteps 2048`; **no GRU number appears in the
manuscript**, because no full run has been done.

### A2 / A3 metric definition -- read before comparing against other tables

`run_A2_pomit_retrain.sh` and `run_A3_stack_ablation.sh` call `run.py train`
only; neither performs an evaluation pass. The `per_seed_returns` arrays in
`pomit_indistribution_retrain.json` and `frame_stack_ablation.json` are therefore
the **final training `ep_rew_mean`** reported by the Stable-Baselines3 logger at
the end of each run, extracted from the job logs `A2_pomit_85326.log` and
`A3_stack_85330.log`. Two consequences:

1. They are rollout returns under the **exploring stochastic policy during
   training**, not `predict(deterministic=True)` returns over a fixed episode
   budget. They are printed at three significant figures, which is why every
   value is a multiple of ten. They are **not** on the same scale as
   `canonical_n6.json`, `fp_robustness_summary.csv` or `omission_summary.csv`.
2. The gap is measurable. For nominal $N{=}6$ Recurrent PPO, the final training
   `ep_rew_mean` of `archive_pre_fix/train_10seeds_76146.log` and the
   deterministic 50-episode per-seed means of `canonical_n6.json` correlate at
   $r=0.946$ across all ten seeds, but training understates evaluation by
   $25.1\%$ on average (mean $2390.0$ vs $3189.4$). Any comparison that mixes
   the two metrics is biased by roughly that amount.

Seed counts differ from the usual $K{=}10$ for cluster reasons, not selection:
A2 completed seeds $0$--$6$ ($n{=}7$); A3 completed seeds $0$--$8$ ($n{=}9$),
its tenth $k{=}2$ run having been cancelled by the SLURM wall-clock limit after
$8{,}448$ of $500{,}000$ steps (`A3_stack_85330.log`, final line).

Determinism is enforced by `seeding.set_global_determinism`, covering the Python,
NumPy and PyTorch generators and the seeded environment reset. **Bitwise
reproducibility holds on CPU only**: some sequential LSTM/CUDA gradient kernels remain
non-deterministic regardless of seeding, so all reported figures were produced on CPU.

Not indexed above, and not used by any table or figure in the manuscript:
`canonical_eval_50ep.json` -- an earlier $N{=}6$ evaluation, superseded by
`canonical_n6.json` and retained for completeness only.

The job log for these controls is released as `A4_probe_ctl_84810.log`.
Note that its `margin_over_obs` series ($+0.112$, $+0.141$, $+0.145$, $+0.161$)
is LARGER at every rate than the LSTM's margin over $o_t$ ($+0.050$, $+0.089$,
$+0.090$, $+0.097$ in `probe_input_control.json`), which is why the manuscript
withdraws the growing-margin result as evidence for recurrence specifically.
The two are measured on different policies' rollouts, so the gap itself is
confounded; separating them needs a shared visited-state set, not run.

`probe_comprehensive_controls.json` is **not** an orphan: it carries the three
structural probe controls of Section V-B (`mlp_depth_control`,
`trained_per_fp_control`, `noise_vs_shift_analysis`), generated by
`probe_controls_experiment.py`. Note that its `r2_obs_mean` is measured on
**MLP-PPO rollouts** (`collect_features_mlp`), so it differs from the
`r2_obs_mean` of `probe_input_control.json`, which reads the recurrent policy's
trajectories; the manuscript states this explicitly.

`pomit_eval_anchor_seed0.json` holds the single-seed deterministic evaluation
that anchors the A2 training metric (`run.py evaluate --p-omit 0.3 --episodes 50`).

Three scripts carry their own `assert`-based self-check and can be run directly to
validate their logic: `frame_stack.py`, `probe_confound_control.py`,
`compute_bound_constants.py`.

## Scope limits, stated plainly

- **Checkpoints are trained at $p_{\mathrm{omit}}=0$ and $p_{\mathrm{FP}}=0.15$.** Both
  sweeps are therefore out-of-distribution evaluations. Retraining at
  $p_{\mathrm{omit}}>0$ is the principal open experiment; `run.py train --p-omit`
  supports it and `run_a2_local.py` / `run_queue.py` drive it, but it has not been run
  and no numbers for it appear in the paper.
- **The observation-delay axis $D$ of $g(\cdot)$ was never run.** No numbers for it are
  reported anywhere.
- **No external cyber-range evaluation.** The CybORG correspondence in the manuscript is
  a conceptual argument, not measured transfer.
- **$N{=}6$ MLP-PPO checkpoints** (`models/mlpppo_seed{0..9}.zip`) were trained before a
  later refactor of the alert logic. That refactor is exactly backward compatible at the
  defaults used here (verified over 40,000 steps), so these checkpoints evaluate
  identically to when they were trained.
- **Statistics are computed at the seed level.** The same 10 checkpoints appear at every
  noise level, so trends are tested as repeated measures (per-seed slope + Wilcoxon),
  never with independent-groups tests.

## HPC SLURM Execution Scripts (A1–A6)

For high-throughput execution on cluster environments (e.g., SLURM partition `normal`), the following standalone scripts and drivers are provided:

- `run_A1_scalability_per_episode.sh` / `eval_scalability_per_episode.py`: Generates per-episode CSVs and pooled 500-episode statistics for Table VIII ($N=16, 24$).
- `run_A2_pomit_retrain.sh`: In-distribution retraining under alert omission ($p_{\mathrm{omit}}=0.30$) across 10 seeds.
- `run_A3_stack_ablation.sh`: Feed-forward memory baseline via observation frame-stacking ($k \in \{2, 4\}$).
- `run_A4_probe_controls.sh` / `probe_controls_experiment.py`: Section V-B linear-probe controls (MLP penultimate representation, in-distribution per-$p_{\mathrm{FP}}$ probes, sensor noise level vs. distribution shift).
- `run_A5_rppo_hparam_sweep.sh` / `rppo_hyperparameter_sweep.py`: Grid search over 12 hyperparameter configurations for Recurrent PPO.
- `run_A6_retrain_n6_mlpppo.sh`: Retraining canonical $N=6$ MLP-PPO models directly under current codebase.

## Round 2 & Round 3 Additions (A5, A7, Deterministic A2/A3, Behavioral Decomposition)

- **A5 ($\beta \in \{0.5, 0.6\}$ crossover & behavioral decomposition):** Stored in `results/a5_beta_crossover.json` and `results/beta_behavioral_analysis.json` (generated by `code/eval_r2_r3_checkpoints.py` from `models/rppo_beta{0.5,0.6}_seed{0..6}.zip` and `logs/A5_beta_86348.log`). Documents the exact crossover $\beta^* \in [0.42, 0.51]$ between the confirmation-based Static Playbook and Recurrent PPO ($\beta^*_{\mathrm{med}} \approx 0.420$ on median-to-median interpolation, $\beta^*_{\mathrm{conv}} \approx 0.426$ on converged-seed means, $\beta^*_{\mathrm{mean}} \approx 0.513$ on all-7-seed means), while noting that MLP-PPO already overtakes the Static Playbook in $\beta \in (0, 0.4)$ ($\approx 0.14$ on 7-seed means, $\approx 0.08$ on medians). Also records the theoretical additional confirmation delay $\Delta T(\beta) = 2\beta/(1-\beta)$ steps and both definitions of investigations per true restoration (strictly post-compromise: `0.89 -> 1.53 -> 1.88 -> 2.35`, and active alert-confirmation cycle including same-step pre-infection FP checks: `1.00 -> 1.65 -> 2.00 -> 2.46`).
- **A7 (Factored mean-field belief-filter MLP-PPO):** Stored in `results/a7_belief_meanfield.json` (with legacy alias `results/a7_belief_oracle.json`, from `logs/A7_belief_meanfield_86853.log` / `logs/A7_oracle_86853.log` and `models/mlpppo_belief_seed{0..9}.zip`; note that `oracle` in script filenames is a legacy code label for the factored mean-field filter `BayesianBeliefEstimator`, not an exact joint posterior). Achieves `4646.1 +/- 58.1` (seed-level median `4654.2 [58.4]`), beating Recurrent PPO on `10/10` seeds ($W^+=55, p=0.0020$) and MLP-PPO on `9/10` seeds ($W^+=53, p=0.0059$).
- **Deterministic 50-episode evaluations for A2 and A3:** Stored in `results/pomit_indistribution_retrain.json` (`deterministic_50ep_eval_seeds_0_to_6`) and `results/frame_stack_ablation.json` (`deterministic_50ep_eval` and `statistical_comparison_vs_mlpppo`), computed directly from the saved `.zip` checkpoints via `code/verify_pure_py_inference.py` and `code/eval_r2_r3_checkpoints.py`.

## Round 4 (RC2-M1 / RC2-M2): N=24 collapse audit — existing artifacts only

- **Script:** `code/n24_collapse_audit.py` (standard library only; parses TensorBoard event files directly).
  Run: `python n24_collapse_audit.py --logdir ../logs/tensorboard --results ../results/canonical_scalability.json --out ../results/n24_collapse_audit.json`.
- **Inputs:** `results/canonical_scalability.json` (deterministic 50-ep per-seed means) and `logs/tensorboard/RecurrentPPO_67..69` (training rollout `ep_rew_mean`, seeds 0..2; the only N=24 Recurrent PPO rollout logs retained — `RecurrentPPO_70..75` are byte-for-byte repeats of the same three trajectories).
- **Output:** `results/n24_collapse_audit.json`. Reproduces every number of the N=24 paragraph of Section V-F: collapsed seeds 4, 8, 9; non-collapsed 7 seeds `6281.0 +/- 1136.6`, median `5824.5 [1042.4]`; seeds 0..2 deterministic `7031.7 +/- 1387.8`, rollout peak `7784.1 +/- 153.3`, final `7519.1 +/- 413.6`; MaskablePPO on matched seeds `10049.7 +/- 770.2`; exact one-sided Mann-Whitney `p = 2.9e-4` (U=49, 7v7) and `p = 5.1e-5` (U=70, 7v10).
- **Removed claim:** an earlier draft reported a stochastic (`deterministic=False`) re-evaluation of all 10 N=24 checkpoints (`7184.6 +/- 632.4`) and per-seed action probabilities. No script or result file for it existed, so it was removed from every manuscript version on 2026-11-22. The cause of the collapse on seeds 4, 8, 9 is stated as undetermined.

## Not included

TensorBoard run directories (except `logs/tensorboard/RecurrentPPO_67..69`, see Round 4)
and the bulk of the raw SLURM progress-bar output are omitted; available on request.
Note: `logs/train_eval_n24_76329.log` is the **pre-fix** N=24 run (rewards ~13,000,
checkpoints identical to `archive_pre_fix/`), kept as a historical record only; no
N=24 number in the manuscript comes from it.

