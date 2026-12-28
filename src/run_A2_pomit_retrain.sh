#!/bin/bash
# =============================================================================
# A2 -- Retrain IN-DISTRIBUTION at p_omit > 0.
#
# Why: the omission result currently in the paper is an OUT-OF-DISTRIBUTION
# transfer test (checkpoints trained at p_omit = 0, evaluated at p_omit > 0). It
# therefore cannot answer the paper's central question -- whether memory pays once
# alert omission is part of the training distribution. This job trains it properly.
#
# Either outcome strengthens the paper:
#   memory still loses -> the negative result holds in-distribution (strong)
#   memory wins        -> "memory matters exactly when the alert certificate breaks"
#                         (a sharper positive result)
#
# Checkpoints are written as models/{agent}_pomit0.3_seed{i}.zip -- the _run_tag()
# suffix keeps them from overwriting the nominal checkpoints every published
# number depends on. Verify after the run:  ls models/*_pomit*
# =============================================================================
#SBATCH --job-name=A2_pomit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00                 # 2 agents x ~40 min per seed, 1 seed per array task
#SBATCH --array=0-9                     # one array task per seed -> ~45 min wall clock
#SBATCH --output=A2_pomit_s%a_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

SEED=${SLURM_ARRAY_TASK_ID:-0}
P_OMIT=${P_OMIT:-0.3}
STEPS=${STEPS:-500000}

echo "=========================================================="
echo "A2 retrain  seed=$SEED  p_omit=$P_OMIT  steps=$STEPS  $(date)"
echo "=========================================================="

for AGENT in rppo mlpppo
do
    echo "--- $AGENT (seed $SEED, p_omit $P_OMIT) ---"
    python run.py train \
        --agent "$AGENT" \
        --seed "$SEED" \
        --p-omit "$P_OMIT" \
        --timesteps "$STEPS"
    # The [sensor] lines in the log MUST show OMISSION_RATE = $P_OMIT.
    # If they do not, the run trained at the nominal point and is worthless.
done

echo "=== DONE seed $SEED: $(date) ==="
ls -la models/ | grep "pomit" || echo "WARNING: no tagged checkpoint written"
