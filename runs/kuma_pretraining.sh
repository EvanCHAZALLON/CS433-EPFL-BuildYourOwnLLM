#!/bin/bash
# B1 pretraining on Kuma: academic QOS = L40S partition (max 8 cores per GPU, 4 GPUs per user).
#SBATCH --job-name=pretrain
#SBATCH -p l40s
#SBATCH -q academic
#SBATCH -A cs-433
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/pretrain_%j.log
cd ~/CS433-EPFL-BuildYourOwnLLM

export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat && \
export OMP_NUM_THREADS=1 && \
STOP_AFTER_DATA=1 bash runs/experiment.sh && \
source .venv/bin/activate && \
nvidia-smi && \
torchrun --standalone --nproc_per_node=4 -m scripts.base_train -- \
    --depth 12 --mixture "fineweb:0.2,finemath:0.45,codeparrot:0.35" \
    --num-iterations 6966 --batch-size 512 --device-batch-size 16 --save-every 500 --model-tag final
