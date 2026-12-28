#!/bin/bash
# =============================================================================
# A6 -- the recurrent-specific tuning sweep. This is reviewers' objection #1:
#       "the deficit may just show that the LSTM was never tuned."
# =============================================================================
#SBATCH --job-name=A6_tune
#SBATCH --partition=gpu               # Giữ nguyên ở cụm GPU
#SBATCH --gres=gpu:1                 # Bắt buộc xin 1 GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G                     # Ram 8G để dễ tìm chỗ trống
# BỎ QUA DÒNG --time ĐỂ CHẠY KHÔNG GIỚI HẠN THỜI GIAN
#SBATCH --output=A6_tune_%j.log      # Ghi log chuẩn

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

MODE=${MODE:-screen}
SCALE=${SCALE:-24}
STEPS=${STEPS:-500000}
EPISODES=${EPISODES:-50}

# N>=16 is trained with the action mask, N=6 without it.
if [ "$SCALE" -ge 16 ]; then MASK="--mask"; else MASK=""; fi

# Each config is "label:extra-flags".
if [ "$MODE" = "screen" ]; then
    SEEDS=${SEEDS:-"0 1 2"}
    CONFIGS=${CONFIGS:-"lr1e-4:--lr 1e-4|lr2.5e-4:--lr 2.5e-4|ns512:--n-steps 512|gru:--cell gru"}
else
    SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
    case "${CONFIG:?set CONFIG=lr1e-4|lr2.5e-4|ns512|gru for confirm mode}" in
        lr1e-4)   CONFIGS="lr1e-4:--lr 1e-4" ;;
        lr2.5e-4) CONFIGS="lr2.5e-4:--lr 2.5e-4" ;;
        ns512)    CONFIGS="ns512:--n-steps 512" ;;
        gru)      CONFIGS="gru:--cell gru" ;;
        *) echo "unknown CONFIG=$CONFIG"; exit 1 ;;
    esac
fi

echo "=========================================================="
echo "A6 $MODE  N=$SCALE  seeds=[$SEEDS]  steps=$STEPS  $(date)"
echo "configs: $CONFIGS"
echo "=========================================================="

IFS='|' read -ra CFGS <<< "$CONFIGS"
for CFG in "${CFGS[@]}"
do
    LABEL="${CFG%%:*}"
    FLAGS="${CFG#*:}"
    for SEED in $SEEDS
    do
        echo "--- rppo [$LABEL] seed $SEED N=$SCALE --- $(date)"
        python run.py train --agent rppo --seed "$SEED" --hosts "$SCALE" $MASK \
            $FLAGS --timesteps "$STEPS"
        
        echo "--- evaluating rppo [$LABEL] seed $SEED ---"
        python run.py evaluate --agent rppo --seed "$SEED" --hosts "$SCALE" $MASK \
            $FLAGS --episodes "$EPISODES"
    done
done

echo "=== DONE $(date) ==="
echo "--- tagged checkpoints written ---"
ls -la models/ | grep -E "_lr|_ns|_gru" || echo "WARNING: no tagged checkpoint"