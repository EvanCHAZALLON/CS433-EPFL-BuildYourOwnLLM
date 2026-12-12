#!/bin/bash
# Lot D on Kuma: the 3 RL variants (D1, D2, D3) in ONE job, one after the other, each followed by its evaluation.
#SBATCH --job-name=lot_d
#SBATCH -p l40s
#SBATCH -q academic
#SBATCH -A cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=14:00:00
#SBATCH --output=logs/lot_d_%j.log


cd ~/CS433-EPFL-BuildYourOwnLLM
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export PYTHONUNBUFFERED=1
source .venv/bin/activate

BEST_SFT=${BEST_SFT:?missing BEST_SFT, e.g. sbatch --export=ALL,BEST_SFT=final_c2 runs/kuma_rl.sh}
STEP_ARG=""
if [ -n "$SFT_STEP" ]; then STEP_ARG="--model-step=$SFT_STEP"; fi

rl() {   # one RL variant: $1 = name of the RL model, $2 = math tokens, $3 = code tokens
    echo "=== $1 (math $2, code $3) from sft:$BEST_SFT $STEP_ARG: start $(date +%T)"
    python -m scripts.chat_rl --model-tag="$BEST_SFT" $STEP_ARG --output-tag="$1" --math-tokens="$2" --code-tokens="$3" \
    && python -m scripts.evaluate --model "rl:$1" --output "results/$1.json" --save-outputs "results/${1}_outputs.jsonl" \
    && echo "=== $1: done $(date +%T)" \
    || echo "=== $1: FAILED $(date +%T)"
}

rl final_d1 1e7 1e7     # D1: math + code (the margin planned by plan_budget)
rl final_d2 2e7 0       # D2: math only
rl final_d3 4e7 4e7     # D3: a longer RL, using the budget left by the SFT

python collect_results.py