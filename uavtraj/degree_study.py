"""
uavtraj.degree_study -- why a quintic: solve the same instances at degree 3..7
with each airframe's exact solver and compare energy, flyability and jerk.

    python -m uavtraj.degree_study --tag mr --test data/mr_test.npz --n 100 --out results/degree_mr.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import core as tc
from .datagen import make_limits

DEGREES = (3, 4, 5, 6, 7)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-colloc", type=int, default=None)
    a = ap.parse_args(argv)
    d = np.load(a.test, allow_pickle=True)
    lim = make_limits(str(d["preset"]))
    ok = (d["feasible"] > 0.5) & ~d["stall_active"]
    idx = np.random.default_rng(1).choice(np.where(ok)[0], a.n, replace=False)
    PH = d["phys"][idx]
    E = np.full((len(DEGREES), a.n), np.nan)
    J = np.full_like(E, np.nan)
    fly = np.zeros_like(E, bool)
    ET = np.full_like(E, np.nan)
    CM = np.full_like(E, np.nan)
    consts = {}
    for di, deg in enumerate(DEGREES):
        tc.set_degree(deg)
        from .solvers import label_solver          # rebuilt at the new degree
        solver = label_solver(lim, a.n_colloc)
        consts[deg] = dict(n_free=3 * (deg - 2), cond_G=float(np.linalg.cond(tc.G_VEL)),
                           max_U=float(np.abs(tc.C_UNC_DIR).max()),
                           E_unc_excess_pct=100 * (tc.E_UNC_COEF - 1.0))
        for i, ph in enumerate(PH):
            pr = tc.Problem(ph[0:3], ph[3:6], ph[6:9], ph[9], lim, ph[10:13], ph[13:16])
            C, _ = solver.solve(pr)
            if C is None:
                continue
            en = tc.energy(pr, C)
            E[di, i], ET[di, i] = en["E_ctrl_J"], en["E_J"]
            CM[di, i] = np.abs(C / (lim.v_max * pr.T)).max()
            J[di, i] = float(sum(C[ax] @ tc.G_JERK @ C[ax] for ax in range(3)) / pr.T ** 5)
            fly[di, i] = tc.violations(pr, C)["max"] <= tc.FEAS_TOL
        print(f"degree {deg}: solved {np.isfinite(E[di]).sum()}/{a.n}, flyable "
              f"{100*fly[di].mean():.0f}%", flush=True)
    tc.set_degree(5)
    common = np.all(np.isfinite(E), 0)
    ref = E[-1, common]
    res = dict(n=a.n, n_common=int(common.sum()), degrees=list(DEGREES), consts=consts,
               excess_vs_deg7_pct=[100 * float(np.mean(E[k, common] / ref - 1)) for k in range(len(DEGREES))],
               excess_vs_deg7_p95_pct=[100 * float(np.quantile(E[k, common] / ref - 1, 0.95)) for k in range(len(DEGREES))],
               flyable_pct=[100 * float(fly[k].mean()) for k in range(len(DEGREES))],
               solved_pct=[100 * float(np.isfinite(E[k]).mean()) for k in range(len(DEGREES))],
               excess_vs_deg7_median_pct=[100 * float(np.median(E[k, common] / ref - 1)) for k in range(len(DEGREES))],
               excess_flyable_all_pct=[100 * float(np.mean(E[k, common & np.all(fly, 0)] / E[-1, common & np.all(fly, 0)] - 1)) for k in range(len(DEGREES))],
               n_flyable_all=int((common & np.all(fly, 0)).sum()),
               excess_vs_deg6_pct=[100 * float(np.mean(E[k, common] / E[-2, common] - 1)) for k in range(len(DEGREES))],
               excess_total_vs_deg7_pct=[100 * float(np.mean(ET[k, common] / ET[-1, common] - 1)) for k in range(len(DEGREES))],
               max_abs_coeff_hat=[float(np.nanmax(CM[k])) for k in range(len(DEGREES))],
               p99_abs_coeff_hat=[float(np.nanquantile(CM[k], 0.99)) for k in range(len(DEGREES))],
               jerk2_rel_to_deg5=[float(np.median(J[k, common] / J[2, common])) for k in range(len(DEGREES))])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
