#!/bin/bash
# =============================================================================
# A7 -- the oracle upper bound: how much is memory worth AT MOST?
# =============================================================================
#SBATCH --job-name=A7_oracle
#SBATCH --partition=gpu               # Chạy trên cụm GPU
#SBATCH --gres=gpu:1                 # Bắt buộc xin 1 GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G                     # RAM 8G tối ưu
# KHÔNG CÓ --time ĐỂ CHẠY KHÔNG GIỚI HẠN
#SBATCH --output=A7_oracle_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

STEPS=${STEPS:-500000}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
EPISODES=${EPISODES:-50}
BETA=${BETA:-}            # optional: repeat the bound at an unreliable primitive

EXTRA=""
if [ -n "$BETA" ]; then EXTRA="--beta $BETA"; fi

echo "=========================================================="
echo "A7 oracle  seeds=[$SEEDS]  steps=$STEPS  beta=[${BETA:-nominal}]  $(date)"
echo "=========================================================="

for SEED in $SEEDS
do
    echo "--- mlpppo+belief (oracle) seed $SEED --- $(date)"
    python run.py train --agent mlpppo --belief --seed "$SEED" \
        $EXTRA --timesteps "$STEPS"
        
    echo "--- evaluating oracle seed $SEED ---"
    python run.py evaluate --agent mlpppo --belief --seed "$SEED" \
        $EXTRA --episodes "$EPISODES"
done

echo "=== DONE $(date) ==="
ls -la models/ | grep "belief" || echo "WARNING: no belief checkpoint written"