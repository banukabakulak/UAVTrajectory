#!/bin/bash
# Datasets with the seeds used in the paper (train 201+, val 301+, test 401+).
set -e
cd "$(dirname "$0")"
G="python3 -W ignore -m uavtraj.datagen build"
FWX="--p-exploit 0.2 --keep-infeasible 0.3"
# held-out test sets (margin 0)
$G --preset fixedwing --total 2000 --seed-base 401 --margin 0 $FWX --out data/fw_test.npz --jobs 1 > logs/fw_test.log 2>&1 &
$G --preset crazyflie --total 8000 --seed-base 401 --margin 0 --out data/mr_test.npz --jobs 2 > logs/mr_test.log 2>&1
wait
# validation and training sets (labels against limits shrunk by 1 %)
$G --preset fixedwing --total 2000 --seed-base 301 --margin 0.01 $FWX --out data/fw_val.npz --jobs 1 > logs/fw_val.log 2>&1 &
$G --preset crazyflie --total 8000 --seed-base 301 --margin 0.01 --out data/mr_val.npz --jobs 1 > logs/mr_val.log 2>&1
wait
$G --preset fixedwing --total 8000 --seed-base 201 --margin 0.01 $FWX --out data/fw_train.npz --jobs 2 > logs/fw_train.log 2>&1
$G --preset crazyflie --total 35000 --seed-base 201 --margin 0.01 --out data/mr_train.npz --jobs 2 > logs/mr_train.log 2>&1
echo ALLDONE > logs/data_done
