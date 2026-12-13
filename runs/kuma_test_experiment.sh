#!/bin/bash
# Small end-to-end test of runs/experiment.sh from scratch: fresh data folder, d4, 20 pretraining steps, tiny RL.
# Never touches the real models in /scratch/$USER/nanochat.
#SBATCH --job-name=test_exp
#SBATCH -p l40s
#SBATCH -q academic
#SBATCH -A cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/test_exp_%j.log
cd ~/CS433-EPFL-BuildYourOwnLLM
export PYTHONUNBUFFERED=1
NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_test DEPTH=4 ITERS=20 RL_MATH=1e5 RL_CODE=1e5 OUT=submission_test \
    bash runs/experiment.sh
