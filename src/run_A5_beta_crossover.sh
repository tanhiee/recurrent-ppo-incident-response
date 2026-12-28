#!/bin/bash
# =============================================================================
# A5 -- locate the crossover: at what investigation reliability does memory start
#       paying for itself?
#
# WHY THIS IS SIZED THE WAY IT IS. Measured from A4 (job 86054): that job ran from
# Oct 13 10:52 to Oct 14 10:53 -- 24 h wall clock -- and completed 15 train+eval
# blocks before SLURM cancelled it, i.e. ~96 min per block. Budget accordingly:
#
#     10 seeds x 3 beta x 2 agents = 60 blocks = 96 h   -> dies at about seed 2
#      7 seeds x 2 beta x 1 agent  = 14 blocks = 22 h   -> fits one 24 h job
#
# So this job drops what it does not need:
#
#   * MLP-PPO is not trained here. The crossover question is "when does the
#     recurrent policy overtake the PLAYBOOK", and MLP-PPO already wins at every
#     level measured so far. Including it would double the cost and answer nothing.
#   * The playbook is not trained here either -- it never is. Its exact curve is
#     produced locally and for free by measure_beta_sweep.py.
#   * beta = 0.5 and 0.6 bracket the predicted crossover (beta ~ 0.49 by linear
#     extrapolation from the two in-distribution points below). Two levels are
#     enough to say whether the crossing happens and roughly where.
#
#     beta       playbook      rppo      playbook's lead
#     0.0          4594.0     3189.4           +30.6%     (canonical_n6.json)
#     0.4          3335.4     3081.9            +7.6%     (beta_retrain.json, A4)
#     slope      -3146.5/β   -268.8/β   -> linear crossing at beta ~ 0.49
#
# If the crossing is confirmed, the paper's claim changes from "recurrence does not
# pay" (a negative result) to "memory begins to pay once investigation reliability
# falls below ~0.5" -- a quantitative threshold, which is a positive contribution.
#
# TO WIDEN IT LATER: resubmit with SEEDS="7 8 9" to top up, or LEVELS="0.7 0.8" to
# test whether the ordering reverses rather than merely converging. Each such job
# stays inside the same 24 h envelope.
#
# Checkpoints land as models/rppo_beta{B}_seed{i}.zip via run._run_tag(), so the
# nominal and beta=0.4 checkpoints are untouched.
# A correct run prints  [sensor] INVESTIGATE_FN_RATE = <B>  -- if that line is
# missing the run used nominal semantics and is worthless.
# =============================================================================
#SBATCH --job-name=A5_cross
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=A5_beta_%j.log

export PYTHONNOUSERSITE=1
module load python/anaconda3
source activate defenv

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

STEPS=${STEPS:-500000}
LEVELS=${LEVELS:-"0.5 0.6"}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6"}
AGENTS=${AGENTS:-"rppo"}

echo "=========================================================="
echo "A5 crossover  seeds=[$SEEDS]  levels=[$LEVELS]  agents=[$AGENTS]"
echo "steps=$STEPS  start $(date)"
echo "=========================================================="

for BETA in $LEVELS
do
    for SEED in $SEEDS
    do
        for AGENT in $AGENTS
        do
            echo "--- $AGENT (seed $SEED, beta $BETA) --- $(date)"
            python run.py train --agent "$AGENT" --seed "$SEED" \
                --beta "$BETA" --timesteps "$STEPS"
            echo "--- evaluating $AGENT (seed $SEED, beta $BETA) ---"
            python run.py evaluate --agent "$AGENT" --seed "$SEED" \
                --beta "$BETA" --episodes 50
        done
    done
    # Playbook reference at this level, for the record. Costs seconds, not minutes.
    echo "--- playbook reference (never trained), beta $BETA ---"
    python run.py evaluate --agent playbook --seed 0 --beta "$BETA" --episodes 50
done

echo "=== DONE $(date) ==="
ls -la models/ | grep "beta" || echo "WARNING: no tagged checkpoint written"

# Analyse:
#   python stats_beta.py --logs "A5_beta_*.log" --beta 0.5
# The playbook's exact curve comes from the local run instead:
#   python measure_beta_sweep.py --agents playbook --beta 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8
