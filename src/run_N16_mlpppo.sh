#!/bin/bash
#SBATCH --job-name=mlppo_n16
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=train_mlppo_n16_%j.log

# 1. Khóa thư mục cục bộ
export PYTHONNOUSERSITE=1

# 2. Kích hoạt môi trường
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# 3. Vòng lặp chạy từ seed 0 đến seed 9 cho cấu hình N=16 (UNMASKED MLP-PPO)
for i in {0..9}
do
    echo "=========================================================="
    echo "=== START TRAINING MLPPPO N=16 SEED $i - $(date) ==="
    echo "=========================================================="
    
    # Train MLP-PPO với cờ --mask
    python run.py train --agent mlpppo --hosts 16 --mask --seed $i --timesteps 500000
    
    echo "=== COMPLETE SEED $i - $(date) ==="
    echo "----------------------------------------------------------"
done

echo "=========================================================="
echo "=== START EVALUATING ALL 10 SEEDS (MLPPPO N=16) ==="
echo "=========================================================="
# Chạy đánh giá 10 seeds và tính toán Mean / SD (CÓ CỜ --mask)
python run.py evaluate --agent mlpppo --hosts 16 --mask --seed 0 --num-seeds 10

echo "====== DONE MLPPPO N=16 EXPERIMENTS! ======"
