#!/bin/bash
# Our experiment runner: rebuilds the submitted model from scratch, on a GPU machine.
#   bash runs/experiment.sh                     # everything
#   STOP_AFTER_DATA=1 bash runs/experiment.sh   # only data + tokenizer (prepare the GPU machine on Friday)
set -e
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"


DATA_CONFIG="${DATA_CONFIG:-configs/data/my_config.json}"
MIXTURE="${MIXTURE:-fineweb:0.2,finemath:0.45,codeparrot:0.35}"
ITERS="${ITERS:-6966}"
BATCH="${BATCH:-512}"
DEPTH="${DEPTH:-12}"
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"
RL_MATH="${RL_MATH:-0}"
RL_CODE="${RL_CODE:-0}"

uv sync --extra gpu
source .venv/bin/activate

# 1. data, RL problems, tokenizer
python -m scripts.prepare_data --config "$DATA_CONFIG"
python -m scripts.prepare_data --rl
python -m scripts.tok_train
if [ "$STOP_AFTER_DATA" = "1" ]; then echo "Data and tokenizer ready."; exit 0; fi

# 2. pretraining
python -m scripts.base_train --depth="$DEPTH" --mixture="$MIXTURE" \
    --num-iterations="$ITERS" --batch-size="$BATCH" --save-every=500 --model-tag=final

# 3. SFT
python -m scripts.chat_sft --model-tag=final --output-tag=final --mixture="$SFT_MIXTURE"
MODEL="sft:final"

# 4. RL, only if we asked for RL tokens
if [ "$RL_MATH" != "0" ] || [ "$RL_CODE" != "0" ]; then
    python -m scripts.chat_rl --model-tag=final --output-tag=final --math-tokens="$RL_MATH" --code-tokens="$RL_CODE"
    MODEL="rl:final"
fi

# 5. evaluation + packaging
python -m scripts.evaluate --model "$MODEL" --output results/final.json
python -m scripts.make_submission --model "$MODEL" --runner runs/experiment.sh --out submission