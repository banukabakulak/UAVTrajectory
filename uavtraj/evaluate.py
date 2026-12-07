"""
uavtraj.evaluate -- score the exact model and the learned planner on a held-out set.

    python -m uavtraj.evaluate --tag fw --ckpt runs/fw_final.pt --test data/fw_test.npz \
        --train data/fw_train.npz --fp32 runs/fw_fp32.pt --hls-out export_fw/batch_out.txt \
        --out results/eval_fw.json

All energy gaps use the trajectory-dependent energy (E_ctrl): the part a planner
can change once T is fixed. "Unflyable" = max relative limit violation > 1e-3 on
a 401-point grid, the same test every label passes.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time

import numpy as np
import torch

from . import core as tc
from .datagen import make_limits
from .model import load_net, Physics
from .solvers import label_solver
from .train import load, full_C, subset


def problem(ph, lim):
    return tc.Problem(ph[0:3], ph[3:6], ph[6:9], ph[9], lim, ph[10:13], ph[13:16])


def score_hat(C, te, ph, vmh):
    """Normalised-frame scores, identical for every method."""
    kw = dict(v_hat=te["VH"], w_hat=te["WH"], s_hat=te["SH"], kap_g=te["KP"][:, 1])
    e_ref = ph.energy_hat(full_C(te["Y"], te["D"]), **kw)
    gap = (ph.energy_hat(C, **kw) - e_ref) / e_ref.clamp_min(1e-9)
    air = ph.airspeed(C, te["VH"], te["WH"], te["SH"], ph.Bp, ph.Bv, ph.tau).norm(dim=-1)
    acc = torch.einsum("tk,bak->bta", ph.Ba, C).norm(dim=-1)
    hi = (air - 1.0).amax(1)
    lo = (vmh - air).amax(1) if vmh > 0 else torch.full_like(hi, -1.0)
    vio = torch.maximum(torch.maximum(hi, lo), (acc / te["KP"][:, :1] - 1.0).amax(1))
    return dict(gap=100 * float(gap.mean()), gap_med=100 * float(gap.median()),
                p95=100 * float(gap.quantile(0.95)),
                infeas=100 * float((vio > tc.FEAS_TOL).float().mean()),
                stall=100 * float((lo > tc.FEAS_TOL).float().mean()) if vmh > 0 else None,
                term=float((C.sum(-1) - te["D"]).abs().max()))


def fit_linear(tr):
    keep = tr["FE"] > 0.5
    X = torch.cat([tr["F"][keep], torch.ones(int(keep.sum()), 1)], 1).numpy()
    W, *_ = np.linalg.lstsq(X, tr["Y"][keep].numpy(), rcond=None)
    return torch.tensor(W, dtype=torch.float32)


def knn_C(tr, te):
    keep = tr["FE"] > 0.5
    Xtr, Ytr = tr["F"][keep], tr["Y"][keep]
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp_min(1e-8)
    A, B = (Xtr - mu) / sd, (te["F"] - mu) / sd
    out = [Ytr[torch.cdist(B[i:i + 512], A).argmin(1)] for i in range(0, len(B), 512)]
    return full_C(torch.cat(out), te["D"]), len(A)


def time_c_model(export_dir, n_rep=20000):
    """Time the exported float C model (gcc -O2) per plan on this CPU."""
    src = r'''#include <stdio.h>
#include <time.h>
#include "traj_net.h"
void traj_net(const float*, const float*, float, float[3][4], float*);
int main(void){ float x[N_IN]={0}, d[3]={0.3f,0.f,0.05f}, c[3][4], fz; volatile float sink=0;
 for(int i=0;i<N_IN;i++) x[i]=IN_MU[i]+0.1f*IN_SD[i];
 struct timespec a,b; clock_gettime(CLOCK_MONOTONIC,&a);
 for(int r=0;r<%d;r++){ x[0]+=1e-7f; traj_net(x,d,2.0f,c,&fz); sink+=c[0][0]; }
 clock_gettime(CLOCK_MONOTONIC,&b);
 printf("%%.4f\n",((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/1e3/%d); return 0; }'''
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "bench.c"), "w").write(src % (n_rep, n_rep))
        exe = os.path.join(td, "bench")
        subprocess.run(["gcc", "-O2", "-I", export_dir, "-o", exe, os.path.join(td, "bench.c"),
                        os.path.join(export_dir, "traj_net.c"), "-lm"], check=True)
        ts = [float(subprocess.run([exe], capture_output=True, text=True).stdout) for _ in range(5)]
    return float(np.median(ts))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["fw", "mr"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", default=None)
    ap.add_argument("--fp32", default=None)
    ap.add_argument("--hls-out", default=None, help="batch output of tb_traj_net_hls --batch")
    ap.add_argument("--export-dir", default=None)
    ap.add_argument("--n-time", type=int, default=50)
    ap.add_argument("--fast", action="store_true", help="skip timing")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    te_all = load(a.test)
    net, ck = load_net(a.ckpt)
    lim = make_limits(te_all["preset"])
    vmh = lim.v_min / lim.v_max
    domain = bool(ck.get("exclude_stall_active", False))
    feas = te_all["FE"] > 0.5
    out_dom = feas & (te_all["SA"] > 0.5) if domain else torch.zeros_like(feas)
    res = dict(airframe=te_all["preset"], n_requests=len(feas), n_feasible=int(feas.sum()),
               n_stall_riding=int(out_dom.sum()))

    # ---------- routing head (fixed wing)
    with torch.no_grad():
        C_all = net(te_all["F"], te_all["D"], te_all["KP"][:, 0])
        serve = (net.feasibility(te_all["F"]) > 0) if net.feas_head else torch.ones(len(feas), dtype=torch.bool)
    if net.feas_head:
        y = feas & ~out_dom
        res["routing"] = dict(
            accuracy=100 * float((serve == y).float().mean()),
            precision=100 * float((serve & y).sum() / serve.sum().clamp_min(1)),
            recall=100 * float((serve & y).sum() / y.sum().clamp_min(1)),
            infeasible_routed=100 * float((~serve[~feas]).float().mean()),
            stall_riding_routed=100 * float((~serve[out_dom]).float().mean()) if out_dom.any() else None,
            in_domain_served=100 * float(serve[y].float().mean()))

    # ---------- system view: what the vehicle would fly
    Cn = C_all.double().numpy()
    VH, WH, SH = (te_all[k].double().numpy() for k in ("VH", "WH", "SH"))
    KA = te_all["KP"][:, 0].double().numpy()
    cert = np.array([tc.certify_plan(Cn[i], VH[i], WH[i], SH[i], KA[i], vmh)["ok"] for i in range(len(Cn))])
    flown = serve.numpy() & cert
    fe = feas.numpy()
    res["system"] = dict(flown_by_network_pct=100 * float(flown[fe].mean()),
                         fallback_pct=100 * float((~flown)[fe].mean()),
                         infeasible_flown=int((flown & ~fe).sum()))

    # ---------- physical energy on the network's domain
    keep = feas & ~out_dom
    te = subset(te_all, keep)
    C_nn = C_all[keep]
    C_ref = full_C(te["Y"], te["D"])
    PH = te["PH"].numpy()
    n = len(PH)
    E = np.zeros((n, 4)); bad = np.zeros(n, bool); bad_ref = np.zeros(n, bool)
    stall = np.zeros(n, bool); certd = cert[keep.numpy()]
    Rmin = np.full(n, np.inf); Rmin_ref = np.full(n, np.inf)
    for i in range(n):
        pr = problem(PH[i], lim)
        Cr, Cw = pr.denormalize(C_ref[i].double().numpy()), pr.denormalize(C_nn[i].double().numpy())
        er, en = tc.energy(pr, Cr), tc.energy(pr, Cw)
        E[i] = er["E_J"], en["E_J"], er["E_ctrl_J"], en["E_ctrl_J"]
        vn, vr = tc.violations(pr, Cw), tc.violations(pr, Cr)
        bad[i], bad_ref[i] = vn["max"] > tc.FEAS_TOL, vr["max"] > tc.FEAS_TOL
        stall[i] = vn.get("v_lo", -1) > tc.FEAS_TOL
        Rmin[i], Rmin_ref[i] = 1 / max(vn["kappa_max"], 1e-12), 1 / max(vr["kappa_max"], 1e-12)
    gap = (E[:, 3] - E[:, 2]) / E[:, 2]
    res["energy"] = dict(
        n=n, model=repr(lim.power) if lim.power else "multirotor 3.3|v_air|^2 + 5.5 W",
        ref_E_mean_J=float(E[:, 0].mean()), nn_E_mean_J=float(E[:, 1].mean()),
        ref_Ectrl_mean_J=float(E[:, 2].mean()), nn_Ectrl_mean_J=float(E[:, 3].mean()),
        constant_share_pct=100 * float(np.mean(1 - E[:, 2] / E[:, 0])),
        gap_mean=100 * float(gap.mean()), gap_median=100 * float(np.median(gap)),
        gap_p95=100 * float(np.quantile(gap, 0.95)), gap_total_mean=100 * float(np.mean((E[:, 1] - E[:, 0]) / E[:, 0])),
        nn_better_pct=100 * float((gap < 0).mean()),
        unflyable_nn=100 * float(bad.mean()), unflyable_ref=100 * float(bad_ref.mean()),
        stall_nn=100 * float(stall.mean()) if vmh > 0 else None,
        certified=100 * float(certd.mean()), false_reject=100 * float((~certd & ~bad).mean()),
        unsound_certificates=int((certd & bad).sum()),
        gap_certified=100 * float(gap[certd].mean()),
        min_turn_radius_ref_m=float(np.min(Rmin_ref)), min_turn_radius_nn_m=float(np.min(Rmin)),
        R_min_bound_m=lim.R_min)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.save(a.out.replace(".json", "_gap.npy"), gap)

    # ---------- comparison table in the normalised frame
    ph = Physics(tc.N_AUDIT, 0.0, vmh, power=lim.power, v_max=lim.v_max)
    rows = [("Exact model (reference)", C_ref)]
    rows.append(("Analytic unconstrained", te["D"][:, :, None] * torch.tensor(tc.C_UNC_DIR, dtype=torch.float32)))
    rows.append(("Min-jerk quintic", torch.tensor(np.stack(
        [tc.min_jerk_hat(d, v) for d, v in zip(te["D"].numpy(), te["VH"].numpy())]), dtype=torch.float32)))
    if a.train:
        tr = load(a.train)
        if domain:
            tr["FE"] = tr["FE"] * (1 - tr["SA"])
        W = fit_linear(tr)
        rows.append(("Best linear map", full_C(torch.cat([te["F"], torch.ones(n, 1)], 1) @ W, te["D"])))
        Ck, nk = knn_C(tr, te)
        rows.append((f"1-NN lookup ({nk} stored)", Ck))
        res["knn_table_kB"] = nk * (te["F"].shape[1] + 9) * 4 / 1024
    if a.fp32:
        n32, _ = load_net(a.fp32)
        with torch.no_grad():
            rows.append(("Network FP32", n32(te["F"], te["D"], te["KP"][:, 0])))
    rows.append(("Network INT8 (QAT)", C_nn))
    if a.hls_out and os.path.exists(a.hls_out):
        hv = np.loadtxt(a.hls_out, dtype=np.float64)
        rows.append(("Network fixed point (HLS)", torch.tensor(hv[keep.numpy(), :12].reshape(-1, 3, 4), dtype=torch.float32)))
    res["table"] = {name: score_hat(C, te, ph, vmh) for name, C in rows}

    # ---------- timing
    if a.fast:
        if os.path.exists(a.out):                 # keep a previously measured timing block
            old = json.load(open(a.out))
            if "timing" in old:
                res["timing"] = old["timing"]
        json.dump(res, open(a.out, "w"), indent=1)
        return
    solver = label_solver(lim)
    rng = np.random.default_rng(0)
    pick = rng.choice(n, min(a.n_time, n), replace=False)
    for i in pick[:3]:
        solver.solve(problem(PH[i], lim))
    tw, tcore, ns = [], [], []
    for i in pick:
        t0 = time.perf_counter()
        solver.solve(problem(PH[i], lim))
        tw.append(time.perf_counter() - t0)
        tcore.append(solver.last_core_s); ns.append(solver.last_solves)
    res["timing"] = dict(ref_wall_ms=1e3 * float(np.mean(tw)), ref_wall_p5_ms=1e3 * float(np.quantile(tw, 0.05)),
                         ref_wall_p95_ms=1e3 * float(np.quantile(tw, 0.95)),
                         ref_core_ms=1e3 * float(np.mean(tcore)), solves_per_plan=float(np.mean(ns)),
                         solver=type(solver).__name__)
    if a.export_dir:
        res["timing"]["nn_c_us"] = time_c_model(a.export_dir)
    with torch.no_grad():
        x, d, k = te["F"][:1], te["D"][:1], te["KP"][:1, 0]
        for _ in range(50):
            net(x, d, k)
        t0 = time.perf_counter()
        for _ in range(500):
            net(x, d, k)
    res["timing"]["nn_torch_batch1_us"] = 1e6 * (time.perf_counter() - t0) / 500
    t0 = time.perf_counter()
    for i in range(min(500, n)):
        tc.certify_plan(Cn[i], VH[i], WH[i], SH[i], KA[i], vmh)
    res["timing"]["cert_python_us"] = 1e6 * (time.perf_counter() - t0) / min(500, n)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
