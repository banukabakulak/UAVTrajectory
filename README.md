# UAVTrajectory
Energy Efficient UAV Trajectory Generation

Code for the manuscript *From exact optimization to an FPGA: learning energy-optimal
trajectories for fixed-wing and multirotor UAVs* (submitted to the Journal of
Computational Design and Engineering).

Given the initial state (position, velocity), the target position, a time budget T and a
sheared wind field, the planner returns an energy-optimal quintic trajectory. Each platform
is treated separately:

| | Multirotor (Crazyflie 2.1) | Fixed wing (Skywalker X8) |
|---|---|---|
| Energy model | 3.3‖v_air‖² + 5.5 W | identified drag polar, load factor |
| Exact model | SOCP, global optimum (`ShearSOCP`) | SCP + elastic stall + SLSQP polish (`FixedWingSCP`) |
| Network | 10 → 128 → 128 → 12 | 11 → 64 → 64 → 13 (incl. serve/route logit) |
| Energy gap to exact (test) | +1.68 % | +3.61 % |
| FPGA (Zynq-7010, 100 MHz) | 247 µs / plan | 85.7 µs / plan |

## Layout

| Path | Content |
|---|---|
| `uavtraj/core.py` | quintic representation, energy models, normalisation, dense audit, Bernstein certificate |
| `uavtraj/solvers.py` | exact models (multirotor SOCP, fixed-wing SCP) |
| `uavtraj/datagen.py` | labelled datasets from seeds (train 201+, val 301+, test 401+) |
| `uavtraj/model.py`, `train.py` | network, fixed output layers (a(0) clip, terminal projection), hybrid loss, INT8 QAT |
| `uavtraj/evaluate.py`, `degree_study.py` | exact vs network, baselines, routing, certificate, timing, polynomial degree |
| `uavtraj/export.py` | C golden model (`traj_net.h/.c`), golden vectors, weights for the HLS flow |
| `uavtraj/figures.py`, `tables.py` | figures and results tables of the paper |
| `hls/` | Vitis HLS source of the accelerator (`traj_net_hls.cpp/.h`), C-sim testbench, batch scorer, gcc stand-in for `ap_fixed`, Vitis / Vivado scripts (synthesis, out-of-context implementation, SAIF power) |
| `export_fw/`, `export_mr/` | exported shipped networks (input to `hls/`) |
| `board/` | Zynq PS software: golden-vector check with latency, serial planning server |
| `host/` | host link (`fpga_link.py`: the board as a drop-in network), golden header generator |
| `runs/` | shipped checkpoints (`*_final.pt` INT8 QAT, `*_fp32.pt`), training histories, retrained seeds, board timings |
| `results/` | evaluation outputs used by the paper |
| `data/` | held-out test sets (training/validation sets are regenerated from seeds) |

## Quick start

```bash
pip install numpy scipy torch cvxpy clarabel matplotlib
git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types ../aptypes   # ap_fixed headers

# fixed-point accelerator, C simulation (no Vitis needed)
cd hls && make                # gcc stand-in types, reference core
./../run_all.sh               # real ap_fixed + fixed-point core, full test sets, evaluation, figures

# datasets and retraining (optional; the shipped networks are in runs/)
./scripts_build_data.sh
python -m uavtraj.train --train data/mr_train.npz --val data/mr_val.npz --hidden 128 128 \
    --epochs 600 --lam-viol 800 --out runs/mr_retrain.pt
python -m uavtraj.train --train data/fw_train.npz --val data/fw_val.npz --hidden 64 64 \
    --epochs 200 --lam-viol 1200 --stall-weight 4 --feas-head --exclude-stall-active --out runs/fw_retrain.pt
```

## FPGA flow (AMD Vitis HLS / Vivado 2024.1, xc7z010clg400-1)

```bash
python -m uavtraj.export --ckpt runs/fw_final.pt --test data/fw_test.npz --outdir export_fw
cd hls
vitis_hls -f run_hls.tcl fw cosim               # bare build: csim, csynth, cosim
vitis_hls -f run_hls.tcl fw axi export          # AXI4-Lite build, exported as IP
vivado -mode batch -source run_impl.tcl -tclargs fw    # post-route utilisation and timing
vivado -mode batch -source run_power.tcl -tclargs fw   # SAIF-annotated power
```

AXI4-Lite register map (base `0x4000_0000`): control `0x00`, `delta_hat[3]` `0x10`,
`kappa_a` `0x20`, `feas` `0x28`, `feats[N_in]` `0x40`, `c_out[12]` `0x80`; inputs Q11.20,
outputs Q7.16. `board/board_main.c` and `board/board_stream.c` use the driver generated with
the IP (`xtraj_net_hls.h`).

The terminal constraint sum_k c_k = Δ holds as an exact integer identity of the output words
for any weights (checked by the testbench on every request).
