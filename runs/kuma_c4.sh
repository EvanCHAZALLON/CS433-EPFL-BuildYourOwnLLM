#!/bin/bash
# Lot C, part 2 on Kuma (1 L40S, like the pretraining):
#   1. SFT C4 = C0 + MetaMathQA + TinyGSM x5 (the two additions that helped in C1/C2), then its evaluation
#   2. Figure F7: every saved checkpoint (every 50 steps + the last) of C2 and C4, evaluated -> results/<tag>_s<step>.json
#SBATCH --job-name=c4
#SBATCH -p l40s
#SBATCH -q academic
#SBATCH -A cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=logs/c4_%j.log
set -e
cd ~/CS433-EPFL-BuildYourOwnLLM
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export PYTHONUNBUFFERED=1
source .venv/bin/activate

C4="gsm8k:4,mbpp:8,tinygsm_big:0.5,smoltalk:1,metamathqa:0.2"

# 1. C4: SFT + evaluation
python -m scripts.chat_sft --model-tag=final --output-tag=final_c4 --save-every=50 --mixture="$C4"
python -m scripts.evaluate --model sft:final_c4 --output results/final_c4.json --save-outputs results/final_c4_outputs.jsonl

# 2. F7: all checkpoints of C2 and C4
for TAG in final_c2 final_c4; do
    for f in "$NANOCHAT_BASE_DIR"/chatsft_checkpoints/$TAG/model_*.pt; do
        STEP=$((10#$(basename "$f" .pt | sed 's/model_//')))
        python -m scripts.evaluate --model "sft:$TAG:$STEP" --output "results/${TAG}_s${STEP}.json"
    done
done

python collect_results.py
