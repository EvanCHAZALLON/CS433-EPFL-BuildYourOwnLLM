#!/bin/bash

set -e

# C0:
python -m scripts.chat_sft --model-tag=final --output-tag=final_c0 --save-every=50 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
python -m scripts.evaluate --model sft:final_c0 --output results/final_c0.json --save-outputs results/final_c0_outputs.jsonl

# C1:
python -m scripts.chat_sft --model-tag=final --output-tag=final_c1 --save-every=50 \
    --mixture="gsm8k:4,mbpp:8,tinygsm_big:0.5,smoltalk:1"
python -m scripts.evaluate --model sft:final_c1 --output results/final_c1.json --save-outputs results/final_c1_outputs.jsonl

# C2:
python -m scripts.chat_sft --model-tag=final --output-tag=final_c2 --save-every=50 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa:0.2"
python -m scripts.evaluate --model sft:final_c2 --output results/final_c2.json --save-outputs results/final_c2_outputs.jsonl

# C3:
python -m scripts.chat_sft --model-tag=final --output-tag=final_c3 --save-every=50 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder:1"
python -m scripts.evaluate --model sft:final_c3 --output results/final_c3.json --save-outputs results/final_c3_outputs.jsonl