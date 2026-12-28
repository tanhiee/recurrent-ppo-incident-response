#!/bin/bash
#SBATCH --job-name=mlppo_10seeds
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=train_mlppo_10seeds_%j.log

# 1. Khóa thư mục cục bộ
export PYTHONNOUSERSITE=1

# 2. Kích hoạt môi trường
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# 4. Vòng lặp chạy từ seed 0 đến seed 9 cho mlppo
for i in {0..9}
do
    echo "=========================================================="
    echo "=== START TRAINING MLPPPO SEED  $i - $(date) ==="
    echo "=========================================================="
    
    # Thay đổi agent từ rppo sang mlppo tại đây
    python run.py train --agent mlpppo --seed $i --timesteps 500000
    
    echo "=== COMPLETE SEED  $i - $(date) ==="
    echo "----------------------------------------------------------"
done

echo "====== DONE 10 SEED MLPPPO! ======"
