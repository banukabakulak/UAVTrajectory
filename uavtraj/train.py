"""
uavtraj.train -- hybrid supervised / self-supervised training with QAT.

Phase 1 (first third of the epochs): supervised, energy-metric loss
        L_sup = (C - C*)^T G (C - C*) / E(C*)
Phase 2: self-supervised energy + penalty, with a supervised anchor
        L = E(C)/E(C*) - 1 + lambda(ep) * sum_i hinge^2 + beta_sup * L_sup
Fixed wing adds a serve/route head, BCE-trained on {feasible and in domain}.
INT8 activation quantisation is switched on at mid-training after calibrating
the per-layer ranges (99.9th percentile) on feasible rows.

    python -m uavtraj.train --train data/mr_train.npz --val data/mr_val.npz \
        --hidden 128 128 --epochs 600 --lam-viol 800 --out runs/mr.pt
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import core as tc
from .datagen import make_limits
from .model import TrajNet, Physics, QLinear


def load(path):
    d = np.load(path, allow_pickle=True)
    T = lambda k: torch.tensor(d[k], dtype=torch.float32)  # noqa: E731
    return dict(F=T("feats"), Y=T("free"), D=T("delta_hat"), VH=T("v_hat"),
                WH=T("w_hat"), SH=T("s_hat"), KP=T("kappa"), PH=T("phys"),
                M=T("meta"), FE=T("feasible"),
                SA=torch.tensor(d["stall_active"].astype(np.float32)),
                preset=str(d["preset"]))


def full_C(free9, d_hat):
    f = free9.view(-1, 3, 3)
    return torch.cat([(d_hat - f.sum(-1))[:, :, None], f], -1)


def subset(ds, keep):
    n = len(keep)
    return {k: (v[keep] if torch.is_tensor(v) and v.dim() >= 1 and len(v) == n else v)
            for k, v in ds.items()}


@torch.no_grad()
def metrics(C, ds, phys):
    keep = ds["FE"] > 0.5
    ds, C = subset(ds, keep), C[keep]
    C_ref = full_C(ds["Y"], ds["D"])
    kw = dict(v_hat=ds["VH"], w_hat=ds["WH"], s_hat=ds["SH"], kap_g=ds["KP"][:, 1])
    e, e_ref = phys.energy_hat(C, **kw), phys.energy_hat(C_ref, **kw)
    gap = (e - e_ref) / e_ref.clamp_min(1e-9)
    viol = phys.max_violation(C, ds["VH"], ds["KP"][:, 0], ds["WH"], ds["SH"])
    stall = 0.0
    if phys.v_min_hat > 0:
        sp = phys.airspeed(C, ds["VH"], ds["WH"], ds["SH"], phys.Bp, phys.Bv, phys.tau).norm(dim=-1)
        stall = float(((phys.v_min_hat - sp).amax(1) > tc.FEAS_TOL).float().mean())
    return dict(gap=float(gap.mean()), gap_p95=float(gap.quantile(0.95)),
                infeas=float((viol > tc.FEAS_TOL).float().mean()), stall=stall)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--w-bits", type=int, default=8)
    ap.add_argument("--a-bits", type=int, default=8)
    ap.add_argument("--lam-viol", type=float, default=500.0)
    ap.add_argument("--beta-sup", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--stall-weight", type=float, default=3.0)
    ap.add_argument("--n-colloc-pen", type=int, default=25)
    ap.add_argument("--feas-head", action="store_true")
    ap.add_argument("--lam-feas", type=float, default=0.5)
    ap.add_argument("--exclude-stall-active", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history", default=None)
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    tr, va = load(a.train), load(a.val)
    if a.exclude_stall_active:          # stall-riding optima are routed to the solver
        for ds in (tr, va):
            ds["FE"] = ds["FE"] * (1.0 - ds["SA"])
    lim = make_limits(tr["preset"])
    vmh = lim.v_min / lim.v_max
    phys = Physics(a.n_colloc_pen, a.margin, vmh, a.stall_weight, lim.power, lim.v_max)
    phys_eval = Physics(tc.N_AUDIT, 0.0, vmh, power=lim.power, v_max=lim.v_max)

    net = TrajNet(tr["F"].shape[1], tuple(a.hidden), w_bits=a.w_bits or None, a_bits=None,
                  clip_margin=a.margin, feas_head=a.feas_head)
    net.set_input_norm(tr["F"].mean(0), tr["F"].std(0))
    net.set_output_scale(full_C(tr["Y"], tr["D"]).std((0, 1)))

    dl = DataLoader(TensorDataset(tr["F"], tr["Y"], tr["D"], tr["VH"], tr["KP"], tr["WH"],
                                  tr["SH"], tr["FE"]),
                    batch_size=a.batch, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    switch = max(1, a.epochs // 3)
    qat_start = int(0.5 * a.epochs) if a.a_bits else None
    hist, fh = None, None
    if a.history:
        fh = open(a.history, "w", newline="")
    t0 = time.perf_counter()
    print(f"{tr['preset']}: n_in={tr['F'].shape[1]} params={net.n_params()} "
          f"train={len(tr['F'])} val={len(va['F'])}", flush=True)
    for ep in range(a.epochs):
        if qat_start is not None and ep == qat_start:
            m = tr["FE"] > 0.5
            n = min(4096, int(m.sum()))
            net.calibrate(tr["F"][m][:n], tr["D"][m][:n], tr["KP"][m][:n, 0])
            ql = [l for l in net.net if isinstance(l, QLinear)]
            for j, l in enumerate(ql):          # output layer kept at full precision
                l.a_bits = a.a_bits if j < len(ql) - 1 else None
        net.train()
        sup = ep < switch
        lsum, ln = 0.0, 0
        for f, y, d, vh, kp, wh, sh, fe in dl:
            keep = fe > 0.5
            if keep.sum() < 8:
                continue
            fg, y, d, vh, kp, wh, sh = (t[keep] for t in (f, y, d, vh, kp, wh, sh))
            C = net(fg, d, kp[:, 0])
            C_ref = full_C(y, d)
            kw = dict(v_hat=vh, w_hat=wh, s_hat=sh, kap_g=kp[:, 1])
            e_ref = phys.energy_hat(C_ref, **kw).detach().clamp_min(1e-9)
            l_sup = (phys.gdist(C, C_ref) / e_ref).mean()
            if sup:
                loss = l_sup
            else:
                lam = a.lam_viol * min(1.0, 0.2 + 1.6 * ep / max(1, a.epochs))
                loss = ((phys.energy_hat(C, **kw) / e_ref - 1.0).mean()
                        + lam * phys.violation(C, vh, kp[:, 0], wh, sh).mean()
                        + a.beta_sup * l_sup)
            if a.feas_head:
                loss = loss + a.lam_feas * torch.nn.functional.binary_cross_entropy_with_logits(
                    net.feasibility(f), fe)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            lsum, ln = lsum + float(loss.detach()), ln + 1
        last = ep == a.epochs - 1
        if fh or (ep + 1) % a.log_every == 0 or last:
            net.eval()
            with torch.no_grad():
                mt = metrics(net(va["F"], va["D"], va["KP"][:, 0]), va, phys_eval)
                row = dict(epoch=ep + 1, phase="sup" if sup else "self",
                           qat=int(qat_start is not None and ep >= qat_start),
                           train_loss=lsum / max(ln, 1), val_gap=100 * mt["gap"],
                           val_gap_p95=100 * mt["gap_p95"], val_infeas=100 * mt["infeas"],
                           val_stall=100 * mt["stall"])
                if a.feas_head:
                    pred = (net.feasibility(va["F"]) > 0).float()
                    row["feas_acc"] = 100 * float((pred == va["FE"]).float().mean())
            if fh:
                if hist is None:
                    hist = csv.DictWriter(fh, fieldnames=list(row))
                    hist.writeheader()
                hist.writerow(row)
                fh.flush()
            if (ep + 1) % a.log_every == 0 or last:
                print(f"  ep{ep+1:4d} [{row['phase']}] gap {row['val_gap']:+.3f}% "
                      f"p95 {row['val_gap_p95']:+.2f}% infeas {row['val_infeas']:.2f}% "
                      f"stall {row['val_stall']:.2f}%  ({time.perf_counter()-t0:.0f}s)", flush=True)
    if fh:
        fh.close()
    ql = [l for l in net.net if isinstance(l, QLinear)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(state=net.state_dict(), n_in=tr["F"].shape[1], hidden=a.hidden,
                    residual=False, clip_a0=True, clip_margin=a.margin, term_proj=True,
                    feas_head=a.feas_head, a_ranges=[float(l.a_range) for l in ql],
                    a_bits_per_layer=[(l.a_bits or 0) for l in ql], w_bits=a.w_bits,
                    a_bits=a.a_bits, preset=tr["preset"],
                    exclude_stall_active=bool(a.exclude_stall_active), seed=a.seed,
                    train_s=time.perf_counter() - t0), a.out)
    print(f"saved {a.out} ({time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()
