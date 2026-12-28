#!/bin/bash
#SBATCH --job-name=rppo_eval
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=evaluate_results.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

# Di chuyển vào thư mục code
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Vòng lặp evaluate từng seed và ghi kết quả ra file log
for i in {0..9}
do
    echo "=========================================="
    echo "=== ĐANG EVALUATE SEED $i ==="
    
    # Chạy lệnh evaluate
    python run.py evaluate --agent rppo --model models/rppo_seed${i}.zip
    
    echo "=== ENDING SEED $i ==="
    echo "------------------------------------------"
done
