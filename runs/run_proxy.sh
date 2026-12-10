#!/bin/bash
# One run of the local protocol (Protocole sheet): d4, context 1024, 64 sequences/step,
# 100M tokens = 1526 steps, then eval_bpb on the 6 evaluation sets.
RUN=$1
MIX=$2
STEPS=1526
LOG=${LOG:-logs/proxy.log}
if [ -z "$MIX" ]; then echo "Usage: bash runs/run_proxy.sh <RUN> <MIXTURE>"; exit 1; fi
mkdir -p logs

echo "=== $RUN ($MIX) : Starting $(date +%T)" | tee -a "$LOG"
python -m scripts.base_train --depth=4 --max-seq-len=1024 --mixture="$MIX" \
    --batch-size=64 --device-batch-size=8 --num-iterations=$STEPS \
    --eval-every=-1 --sample-every=-1 --model-tag="$RUN" > "logs/${RUN}_train.log" 2>&1 \
&& python -m scripts.eval_bpb --run "$RUN" > "logs/${RUN}_bpb.log" 2>&1 \
&& echo "=== $RUN : Ended $(date +%T)" | tee -a "$LOG" \
|| { echo "=== $RUN : FAILED $(date +%T), see logs/${RUN}_*.log" | tee -a "$LOG"; exit 1; }
