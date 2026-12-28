#!/bin/bash
#SBATCH --job-name=maskppo_n24
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=train_eval_n24_%j.log

# 1. Khóa thư mục cục bộ
export PYTHONNOUSERSITE=1

# 2. Kích hoạt môi trường
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# 3. Vòng lặp chạy từ seed 0 đến seed 9 cho cấu hình N=24 (RecurrentPPO - không mask)
for i in {0..9}
do
    echo "=========================================================="
    echo "=== START TRAINING N=24 SEED $i - $(date) ==="
    echo "=========================================================="
    
    # Train RecurrentPPO (KHÔNG dùng --mask vì LSTM không hỗ trợ action masking)
    python run.py train --agent rppo --hosts 24 --seed $i --timesteps 500000
    
    echo "=== COMPLETE SEED $i - $(date) ==="
    echo "----------------------------------------------------------"
done

echo "=========================================================="
echo "=== START EVALUATING ALL 10 SEEDS (N=24) ==="
echo "=========================================================="
# Chạy đánh giá 10 seeds và tính toán Mean / SD
python run.py evaluate --agent rppo --hosts 24 --seed 0 --num-seeds 10

echo "====== DONE N=24 EXPERIMENTS! ======"
