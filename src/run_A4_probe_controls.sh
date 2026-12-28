#!/bin/bash
# =============================================================================
# A4 -- Section V-B Comprehensive Linear-Probe Controls.
#
# Resolves reviewer requirement:
# "Thuc hien bon doi chung da neu tai Muc V-B:
#   1. Do lop an cua MLP (penultimate layer) de tach recurrence khoi depth.
#   2. Do huan luyen rieng theo tung p_FP (in-distribution evaluation).
#   3. Danh gia theo muc nhieu cam bien so voi do lech phan bo."
#
# Generates:
#   - results/probe_comprehensive_controls.json
# =============================================================================
#SBATCH --job-name=A4_probe_ctl
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=A4_probe_ctl_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

echo "=========================================================="
echo "A4 Section V-B Linear Probe Controls $(date)"
echo "=========================================================="

python probe_controls_experiment.py \
    --seeds 10 \
    --episodes 30 \
    --transient 20 \
    --fp 0.05 0.15 0.30 0.45 \
    --out results/probe_comprehensive_controls.json

echo "=== DONE A4: $(date) ==="
cat results/probe_comprehensive_controls.json
