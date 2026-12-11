#!/bin/bash
#SBATCH --job-name=pretrain
#SBATCH -p h100
#SBATCH -q academic
#SBATCH -A cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/pretrain_%j.log
cd ~/CS433-EPFL-BuildYourOwnLLM

export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat && \
STOP_AFTER_DATA=1 bash runs/experiment.sh && \
source .venv/bin/activate && \
python -m scripts.base_train --depth 12 --mixture "fineweb:0.2,finemath:0.45,codeparrot:0.35" \
    --num-iterations 6966 --batch-size 512 --save-every 500 --model-tag final