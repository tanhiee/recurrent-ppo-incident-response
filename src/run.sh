#!/bin/bash
#SBATCH --job-name=rppo_10seeds        # Tên job hiển thị trong squeue
#SBATCH --partition=normal             # Chạy trên phân vùng CPU (normal)
#SBATCH --nodes=1                      # Sử dụng 1 node máy chủ
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4              # Xin hẳn 4 core CPU chạy cho khỏe
#SBATCH --mem=16G                      # Tăng lên 16GB RAM cho thoải mái khi chạy 500k steps
#SBATCH --time=12:00:00                # Giới hạn 12 tiếng (1 seed ~ 42 phút -> 10 seed ~ 7 tiếng)
#SBATCH --output=train_10seeds_%j.log  # File lưu toàn bộ log training


export PYTHONNOUSERSITE=1

module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

for i in {0..9}
do
    echo "=========================================================="
    echo "=== START TRAINING 10 SEEDS: $(date) ==="
    echo "=========================================================="
    
    # Lệnh chạy chính xác cho từng seed
    python run.py train --agent rppo --seed $i --timesteps 500000
    
    echo "=== HOÀN THÀNH SEED $i VÀO LÚC: $(date) ==="
    echo "----------------------------------------------------------"
done

echo "====== COMPLETE ===="
