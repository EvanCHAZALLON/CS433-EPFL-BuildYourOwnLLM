#!/bin/bash
# Local protocol (Protocole sheet): d4, context 1024, 64 sequences/step, 50M tokens = 763 steps
set -e
RUN=$1
MIX=$2
python -m scripts.base_train --depth=4 --max-seq-len=1024 --mixture="$MIX" \
    --batch-size=64 --device-batch-size=8 --num-iterations=763 \
    --eval-every=-1 --sample-every=-1 --model-tag="$RUN"
python -m scripts.eval_bpb --run "$RUN"