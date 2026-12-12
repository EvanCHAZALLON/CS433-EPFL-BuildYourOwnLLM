#!/bin/bash
# Lot C on Kuma: SFT variants C0-C3 from base:final, each evaluated (runs/weekend.sh). 1 L40S, like the pretraining.
#SBATCH --job-name=sft
#SBATCH -p l40s
#SBATCH -q academic
#SBATCH -A cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/sft_%j.log
cd ~/CS433-EPFL-BuildYourOwnLLM

export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat && \
export PYTHONUNBUFFERED=1 && \
source .venv/bin/activate && \
bash runs/weekend.sh
