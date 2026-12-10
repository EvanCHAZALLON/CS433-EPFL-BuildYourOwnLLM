#!/bin/bash

mkdir -p logs
STEPS=1526

run() { # Args: run_name, mixture
  echo "=== $1 ($2) : début $(date +%T)" | tee -a logs/lot_A.log
  python -m scripts.base_train --depth 4 --mixture "$2" --num-iterations $STEPS \
      --batch-size 64 --device-batch-size 8 --eval-every -1 --sample-every -1 \
      --model-tag "$1" > "logs/$1_train.log" 2>&1 \
  && python -m scripts.eval_bpb --run "$1" > "logs/$1_bpb.log" 2>&1 \
  && echo "=== $1 : fini $(date +%T)" | tee -a logs/lot_A.log \
  || echo "=== $1 : ÉCHEC $(date +%T), voir logs/$1_*.log" | tee -a logs/lot_A.log
}

run A0 "fineweb:1.0"
run A1 "fineweb:0.7,finemath:0.3"
run A2 "fineweb:0.7,codeparrot:0.3"
run A3 "fineweb:0.5,finemath:0.3,codeparrot:0.2"
run A4 "fineweb:0.3,finemath:0.4,codeparrot:0.3"