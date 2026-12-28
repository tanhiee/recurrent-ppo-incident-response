#!/bin/bash
# =============================================================================
# A4 -- the decisive test: an environment where memory is actually REQUIRED.
#
# Why this run exists. At the nominal operating point a compromised host alerts
# every step with probability 1 - p_omit, so silence certifies cleanliness and a
# stateless investigate/restore rule is near-optimal. Reviewers have correctly
# objected that "recurrent ranks last" is then close to true by construction, and
# that the p_omit axis does not escape it either: at p_omit = 0.3 a compromised
# host still re-alerts at 0.7 per step, so the evidence accumulates for free and
# the agent never has to REMEMBER anything.
#
# beta = INVESTIGATE_FN_RATE breaks exactly that. With beta > 0 an investigated
# compromised host returns a NEGATIVE reading with probability beta, so a single
# clean reading no longer settles the question: the agent must combine the current
# reading with how many times it has already investigated that host. That is a
# genuine sufficient-statistic problem, and it is the regime in which POMDP theory
# predicts recurrence should WIN.
#
# Either outcome is publishable and both strengthen the paper:
#   recurrent wins  -> "memory pays exactly when the alert certificate breaks",
#                      which converts the negative result into a scoping law
#   recurrent loses -> the negative result survives in the regime designed to
#                      favour it, which is far stronger than the present evidence
#
# Pair it with a lower learning rate for the recurrent agent: the N=24 curves peak
# near +7500 and then collapse, which is the signature of too high an lr, and no
# recurrent-specific sweep has ever been run. LR_SWEEP below does the minimum one.
#
# Checkpoints land as models/{agent}_beta0.4_seed{i}.zip via run._run_tag(), so the
# nominal checkpoints every published number depends on are never overwritten.
# Verify after the run:   ls models/*beta*
# A correct run prints    [sensor] INVESTIGATE_FN_RATE = 0.4
# If that line is absent the run used nominal semantics and is worthless.
# =============================================================================
#SBATCH --job-name=A4_beta
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --output=A4_beta_s%a_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

SEED=${SLURM_ARRAY_TASK_ID:-0}
BETA=${BETA:-0.4}
STEPS=${STEPS:-500000}

echo "=========================================================="
echo "A4 beta retrain  seed=$SEED  beta=$BETA  steps=$STEPS  $(date)"
echo "=========================================================="

for AGENT in rppo mlpppo
do
    echo "--- $AGENT (seed $SEED, beta $BETA) ---"
    python run.py train --agent "$AGENT" --seed "$SEED" \
        --beta "$BETA" --timesteps "$STEPS"
    echo "--- evaluating $AGENT (seed $SEED, beta $BETA) ---"
    python run.py evaluate --agent "$AGENT" --seed "$SEED" \
        --beta "$BETA" --episodes 50
done

echo "--- playbook reference (no training needed) ---"
python run.py evaluate --agent playbook --seed "$SEED" --beta "$BETA" --episodes 50

# --- minimum recurrent-specific lr sweep, seed 0 only -----------------------
# Answers "is the tax just a bad learning rate?". Runs only on the first array
# task so it costs one extra slot, not ten.
if [ "$SEED" = "0" ] && [ "${LR_SWEEP:-1}" = "1" ]; then
    for LR in 1e-4 2.5e-4
    do
        echo "--- rppo lr=$LR (seed 0, beta $BETA) ---"
        # --lr is a real flag (run._apply_lr): it prints "[optim] learning_rate"
        # and _run_tag() encodes it, so the nominal checkpoints stay safe.
        python run.py train --agent rppo --seed 0 \
            --beta "$BETA" --lr "$LR" --timesteps "$STEPS"
        python run.py evaluate --agent rppo --seed 0 \
            --beta "$BETA" --lr "$LR" --episodes 50
    done
fi

# --- GRU control, seed 0 only --------------------------------------------
# Isolates the CELL TYPE from "recurrence" in general: same training loop, one
# gate fewer, no cell state (gru_policy.GRUAsLSTM). Without this the paper cannot
# say whether the penalty attaches to recurrence or to the LSTM specifically.
if [ "$SEED" = "0" ] && [ "${GRU:-1}" = "1" ]; then
    echo "--- rppo GRU (seed 0, beta $BETA) ---"
    python run.py train --agent rppo --cell gru --seed 0         --beta "$BETA" --timesteps "$STEPS"
    python run.py evaluate --agent rppo --cell gru --seed 0         --beta "$BETA" --episodes 50
fi

echo "=== DONE seed $SEED: $(date) ==="
ls -la models/ | grep "beta" || echo "WARNING: no tagged checkpoint written"
