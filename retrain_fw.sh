#!/bin/bash
# Retrain the fixed-wing planner with the shipped recipe over five seeds.
cd "$(dirname "$0")"
for s in 0 1 2 3 4; do
  OMP_NUM_THREADS=1 python3 -W ignore -m uavtraj.train --train data/fw_train.npz --val data/fw_val.npz \
    --hidden 64 64 --epochs 200 --lam-viol 1200 --stall-weight 4 --feas-head --exclude-stall-active \
    --seed $s --log-every 50 --history runs/fw_retrain_s${s}_history.csv --out runs/fw_retrain_s${s}.pt
done
echo DONE
