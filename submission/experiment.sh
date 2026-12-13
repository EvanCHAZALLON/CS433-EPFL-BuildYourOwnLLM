#!/bin/bash
# Our experiment runner: rebuilds our submitted model from scratch, then packages it.
#   bash runs/experiment.sh                     # everything, 1 GPU
#   NPROC=4 bash runs/experiment.sh             # same recipe on 4 GPUs (same FLOPs)
#   STOP_AFTER_DATA=1 bash runs/experiment.sh   # only data, RL problems and tokenizer
# Small end-to-end test on a fresh data folder: runs/kuma_test_experiment.sh
set -e
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"

# --- recipe (each value chosen by our experiments) ---
DATA_CONFIG="${DATA_CONFIG:-configs/data/my_config.json}"
MIXTURE="${MIXTURE:-fineweb:0.2,finemath:0.45,codeparrot:0.35}"                    # B1, best of lots A/B
DEPTH="${DEPTH:-12}"
ITERS="${ITERS:-6966}"                                                               # plan_budget --fill
BATCH="${BATCH:-512}"
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa:0.2}"   # C2, best of lot C
SFT_STEP="${SFT_STEP:-100}"                                                          # best C2 checkpoint (figure F7)
RL_MATH="${RL_MATH:-2e7}"                                                            # D2, best of lot D: 2e7 math tokens,
RL_CODE="${RL_CODE:-0}"                                                              #   no code tokens
RL_TAG="${RL_TAG:-final_d2}"
OUT="${OUT:-submission}"

mkdir -p "$NANOCHAT_BASE_DIR"
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# 1. data + RL problems
python -m scripts.prepare_data --config "$DATA_CONFIG"
python -m scripts.prepare_data --rl
# 2. tokenizer (fixed)
python -m scripts.tok_train
if [ "$STOP_AFTER_DATA" = "1" ]; then echo "Data and tokenizer ready."; exit 0; fi

# 3. pretraining
$LAUNCH scripts.base_train $SEP --depth="$DEPTH" --mixture="$MIXTURE" \
    --num-iterations="$ITERS" --batch-size="$BATCH" --device-batch-size=16 --save-every=500 --model-tag=final

# 4. SFT (C2), checkpoints every 50 steps; we keep step $SFT_STEP
$LAUNCH scripts.chat_sft $SEP --model-tag=final --output-tag=final_c2 --mixture="$SFT_MIXTURE" --save-every=50
MODEL="sft:final_c2:$SFT_STEP"

# 5. RL from that checkpoint (skipped if both token counts are 0)
if [ "$RL_MATH" != "0" ] || [ "$RL_CODE" != "0" ]; then
    $LAUNCH scripts.chat_rl $SEP --model-tag=final_c2 --model-step="$SFT_STEP" --output-tag="$RL_TAG" \
        --math-tokens="$RL_MATH" --code-tokens="$RL_CODE"
    MODEL="rl:$RL_TAG"
fi

# 6. evaluation on the validation suite
$LAUNCH scripts.evaluate $SEP --model "$MODEL"
# 7. packaging
python -m scripts.make_submission --model "$MODEL" --runner runs/experiment.sh --out "$OUT"
