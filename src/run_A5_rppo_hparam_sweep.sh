#!/bin/bash
# =============================================================================
# A5 -- Recurrent PPO Hyperparameter Sweep on N=6.
#
# Sweeps 12 configurations:
#   lr in {1e-4, 3e-4, 5e-4}
#   ent_coef in {0.0, 0.01}
#   n_steps in {128, 256}
#
# Resolves reviewer requirement:
# "Tinh chinh sieu tham so rieng cho Recurrent PPO (toc do hoc, he so entropy,
#  do dai rollout) va bao cao ca cau hinh tot nhat."
# =============================================================================
#SBATCH --job-name=A5_hparam
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-11
#SBATCH --output=A5_hparam_cfg%a_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

CFG_ID=${SLURM_ARRAY_TASK_ID:-0}
STEPS=${STEPS:-500000}

echo "=========================================================="
echo "A5 RPPO Hyperparameter Sweep  Config=$CFG_ID  steps=$STEPS  $(date)"
echo "=========================================================="

python rppo_hyperparameter_sweep.py \
    --config-id "$CFG_ID" \
    --timesteps "$STEPS" \
    --seed 0 \
    --eval-episodes 30 \
    --out "results/rppo_hyperparameter_sweep.json"

echo "=== DONE config $CFG_ID: $(date) ==="
