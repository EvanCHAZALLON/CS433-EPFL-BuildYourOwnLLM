#!/bin/bash
# Lot B: two probes from A4 (fineweb 30 / finemath 40 / codeparrot 30, winner of lot A), local protocol (runs/run_proxy.sh).
#   B1: less web (20/45/35): do we still gain below 30% web?
#   B2: same web, code -> math (30/50/20): does more math help gsm8k?
export LOG=logs/lot_B.log
bash runs/run_proxy.sh B1 "fineweb:0.2,finemath:0.45,codeparrot:0.35"
bash runs/run_proxy.sh B2 "fineweb:0.3,finemath:0.5,codeparrot:0.2"