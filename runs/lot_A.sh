#!/bin/bash
# Lot A: 5 pretraining mixtures, local protocol (runs/run_proxy.sh: d4, 100M tokens = 1526 steps, then eval_bpb).
export LOG=logs/lot_A.log
bash runs/run_proxy.sh A0 "fineweb:1.0"
bash runs/run_proxy.sh A1 "fineweb:0.7,finemath:0.3"
bash runs/run_proxy.sh A2 "fineweb:0.7,codeparrot:0.3"
bash runs/run_proxy.sh A3 "fineweb:0.5,finemath:0.3,codeparrot:0.2"
bash runs/run_proxy.sh A4 "fineweb:0.3,finemath:0.4,codeparrot:0.3"