#!/bin/bash
# =============================================================================
# A1 -- Scalability per-episode evaluation (N=16 and N=24, 10 seeds x 50 eps).
#
# Generates:
#   - results/scalability_episodes.csv (3000 episode rows)
#   - results/canonical_scalability.json (pooled 500-ep medians [IQR] matching Table VII)
#
# Resolves reviewer requirement:
# "Tinh lai Bang VIII theo cung dinh nghia voi Bang VII (trung vi tren tap gop)
#  va phat hanh tep theo tung tap cho N = 16, N = 24."
# =============================================================================
#SBATCH --job-name=A1_scale_ep
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=A1_scale_ep_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

echo "=========================================================="
echo "A1 Scalability Per-Episode Evaluation $(date)"
echo "=========================================================="

python eval_scalability_per_episode.py \
    --scales 16 24 \
    --seeds 10 \
    --episodes 50 \
    --out-csv results/scalability_episodes.csv \
    --out-json results/canonical_scalability.json

echo "=== DONE A1: $(date) ==="
ls -lh results/scalability_episodes.csv results/canonical_scalability.json
