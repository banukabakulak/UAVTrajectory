#!/bin/bash
# Export, HLS C-simulation of the synthesised configuration (real ap_fixed,
# fixed-point core), full-test-set scoring through the HLS source, evaluation,
# degree study, figures and tables.
# Needs data/*_test.npz (shipped) and, for the baseline rows, data/*_train.npz
# (./scripts_build_data.sh). AP_TYPES points at the ap_fixed headers.
set -e
cd "$(dirname "$0")"
AP=${AP_TYPES:-../aptypes/include}
for t in mr fw; do
  python3 -W ignore -m uavtraj.export --ckpt runs/${t}_final.pt --test data/${t}_test.npz --outdir export_${t}
  python3 - <<EOF
import numpy as np
d = np.load("data/${t}_test.npz", allow_pickle=True)
F, D, K = d["feats"], d["delta_hat"], d["kappa"][:, 0]
with open("export_${t}/batch_in.txt", "w") as f:
    f.write(f"{len(F)}\n")
    for i in range(len(F)):
        f.write(" ".join(f"{v:.9g}" for v in F[i]) + "\n" + " ".join(f"{v:.9g}" for v in D[i]) + f" {K[i]:.9g}\n")
EOF
  (cd hls && FLAGS="-O2 -w -std=c++14 -I. -I../export_${t} -I$AP -DUSE_AP_FIXED -DCORE_FIXED" \
     && g++ $FLAGS -o tb_x_${t} tb_traj_net_hls.cpp traj_net_hls.cpp && ./tb_x_${t} ../export_${t}/golden_io.txt \
     && g++ $FLAGS -o rb_x_${t} run_batch.cpp traj_net_hls.cpp \
     && ./rb_x_${t} ../export_${t}/batch_in.txt ../export_${t}/batch_out.txt)
  TRAIN=""; [ -f data/${t}_train.npz ] && TRAIN="--train data/${t}_train.npz"
  python3 -W ignore -m uavtraj.evaluate --tag $t --ckpt runs/${t}_final.pt --test data/${t}_test.npz \
     $TRAIN --fp32 runs/${t}_fp32.pt --hls-out export_${t}/batch_out.txt \
     --export-dir export_${t} --out results/eval_${t}_shipped.json > /dev/null
  python3 -W ignore -m uavtraj.degree_study --tag $t --test data/${t}_test.npz --n 100 --n-colloc 101 \
     --out results/degree_${t}.json > /dev/null
done
mkdir -p figures
python3 -W ignore -m uavtraj.figures --out figures
