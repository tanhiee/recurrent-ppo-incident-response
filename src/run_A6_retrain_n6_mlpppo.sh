#!/bin/bash
# =============================================================================
# A6 -- Retrain MLP-PPO at N=6 with current codebase (10 seeds).
#
# Resolves reviewer requirement:
# "Huan luyen lai checkpoint MLP-PPO tai N = 6 bang ma hien hanh de loai bo nghi van
#  ve viec duoc huan luyen truoc mot lan tai cau truc ma."
#
# Checkpoints saved to: models/mlpppo_seed{0..9}.zip
# =============================================================================
#SBATCH --job-name=A6_mlp_n6
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-9
#SBATCH --output=A6_mlp_n6_s%a_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

SEED=${SLURM_ARRAY_TASK_ID:-0}
STEPS=${STEPS:-500000}

echo "=========================================================="
echo "A6 Retrain MLP-PPO N=6  seed=$SEED  steps=$STEPS  $(date)"
echo "=========================================================="

python run.py train \
    --agent mlpppo \
    --seed "$SEED" \
    --timesteps "$STEPS"

echo "=== DONE seed $SEED: $(date) ==="
ls -lh models/mlpppo_seed${SEED}.zip
