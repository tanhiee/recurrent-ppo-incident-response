#!/bin/bash
# =============================================================================
# A3 -- Frame-stacking ablation: memory WITHOUT recurrence.
#
# Why: comparing RecurrentPPO against MLP-PPO varies architecture and optimizer
# dynamics at the same time, so it cannot establish that the recurrent policy loses
# because of an OPTIMIZATION cost rather than because history is simply worthless.
# Stacking the last k observations gives an MLP policy history while keeping
# backpropagation feed-forward, which separates the two:
#
#   flat in k                  -> history carries no usable signal (task near-myopic)
#   rises with k, still > RPPO -> history IS useful and recurrence is the problem
#
# k=1 needs no run: it is the existing models/mlpppo_seed{i}.zip baseline
# (archive_pre_fix/models/ for N=6).
#
# Checkpoints: models/mlpppo_stack{k}_seed{i}.zip
# =============================================================================
#SBATCH --job-name=A3_stack
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00                 # 2 values of k x ~35 min per seed
#SBATCH --array=0-9
#SBATCH --output=A3_stack_s%a_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

SEED=${SLURM_ARRAY_TASK_ID:-0}
STEPS=${STEPS:-500000}

echo "=========================================================="
echo "A3 frame-stack  seed=$SEED  steps=$STEPS  $(date)"
echo "=========================================================="

for K in 2 4
do
    echo "--- mlpppo stack=$K (seed $SEED) ---"
    python run.py train \
        --agent mlpppo \
        --seed "$SEED" \
        --stack "$K" \
        --timesteps "$STEPS"
done

# Optional: a recurrent control at the same observation width isolates the
# architecture from the input representation. Uncomment to add ~35 min per seed.
# python run.py train --agent rppo --seed "$SEED" --stack 4 --timesteps "$STEPS"

echo "=== DONE seed $SEED: $(date) ==="
ls -la models/ | grep "stack" || echo "WARNING: no stacked checkpoint written"
