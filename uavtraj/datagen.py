"""
uavtraj.datagen -- supervised data: (dimensionless features -> optimal free
coefficients), labelled by the airframe's exact solver (Algorithm 1 in the paper).

    python -m uavtraj.datagen build --preset crazyflie --total 8000 --seed-base 401 \
           --margin 0 --out data/mr_test.npz --jobs 2
    python -m uavtraj.datagen build --preset fixedwing --total 2000 --seed-base 401 \
           --margin 0 --out data/fw_test.npz --jobs 1 -- --p-exploit 0.2 --keep-infeasible 0.3

Seeds follow the paper: train 201+, validation 301+, test 401+, one seed per
5,000-instance chunk.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import core as tc
from .solvers import ShearSOCP, FixedWingSCP

PRESETS = {
    # CrazyFlie 2.1 nano-quadrotor
    "crazyflie": dict(v_max=1.0, a_max=0.5, v_min=0.0, power=None, arena=10.0,
                      z_lo=0.5, z_hi=9.5, w_frac=0.5, s_max=0.15,
                      tight_lo=0.85, tight_hi=3.5, align=(1.0, 1.0)),
    # Skywalker X8 fixed wing; 1 g stall 12.5 m/s -> v_min = 13 m/s, R_min = 42 m
    "fixedwing": dict(v_max=25.0, a_max=4.0, v_min=13.0, power="x8", arena=400.0,
                      z_lo=30.0, z_hi=150.0, w_frac=0.30, s_max=0.05,
                      tight_lo=1.02, tight_hi=1.25, align=(0.30, 1.0)),
}


def make_limits(preset, wind_features=True):
    p = PRESETS[preset]
    return tc.Limits(v_max=p["v_max"], a_max=p["a_max"], v_min=p["v_min"],
                     power=tc.X8_POWER if p["power"] == "x8" else None,
                     wind_features=wind_features)


def t_bracket(dist, lim, wind_mag=0.0):
    """Feasible-horizon window estimate. A fixed wing also has an UPPER end:
    it cannot fly slower than stall, so too long a horizon is infeasible."""
    a = max(lim.a_max, 1e-6)
    v_hi = max(lim.v_max - wind_mag, 0.35 * lim.v_max)
    t_lo = max(dist / v_hi, 2.0 * np.sqrt(dist / a), 0.5)
    if lim.v_min > 0:
        t_lo = max(dist / v_hi, 0.5)
    if lim.v_min <= 0:
        return t_lo, t_lo * 3.5
    v_lo = max(lim.v_min - wind_mag, 0.25 * lim.v_min)
    return t_lo, max(dist / v_lo, t_lo * 1.05)


def sample_wind(rng, lim, w_frac=0.5, p_calm=0.15, s_max=0.15):
    if rng.random() < p_calm:
        return np.zeros(3), np.zeros(3)
    ang = rng.uniform(0.0, 2.0 * np.pi)
    mag = lim.v_max * w_frac * rng.uniform(0.0, 1.0) ** 0.6
    wind = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0])
    sang = ang + rng.uniform(-0.61, 0.61)
    smag = s_max * rng.uniform(0.0, 1.0) ** 0.7
    return wind, np.array([smag * np.cos(sang), smag * np.sin(sang), 0.0])


def sample_exploit(rng, lim, arena, z_lo, z_hi, s_max):
    """Level flight into a strong headwind gradient: the only reason to change
    altitude is to trade height against headwind (shear exploitation)."""
    z = rng.uniform(z_lo + 0.45 * (z_hi - z_lo), z_hi)
    p0 = np.r_[rng.uniform(0, 0.25 * arena, 2), z]
    pf = np.r_[rng.uniform(0.6 * arena, arena, 1),
               p0[1] + rng.uniform(-0.15, 0.15) * arena, z]
    u = (pf - p0) / np.linalg.norm(pf - p0)
    wind = -u * lim.v_max * rng.uniform(0.25, 0.45); wind[2] = 0.0
    shear = -u * s_max * rng.uniform(0.6, 1.0); shear[2] = 0.0
    v0 = (u * rng.uniform(1.06 * lim.v_min, 0.94 * lim.v_max) + wind
          if lim.v_min > 0 else np.zeros(3))
    return p0, pf, v0, wind, shear


def sample_instance(rng, lim, arena, tight_lo, tight_hi, w_frac, s_max, z_lo, z_hi, align):
    def pt():
        q = rng.uniform(0.0, arena, 3)
        q[2] = rng.uniform(z_lo, z_hi)
        return q
    p0, pf = pt(), pt()
    d = np.linalg.norm(pf - p0)
    while d < 0.15 * arena:
        pf = pt()
        d = np.linalg.norm(pf - p0)
    u = rng.normal(size=3)
    u /= max(np.linalg.norm(u), 1e-12)
    wind, shear = sample_wind(rng, lim, w_frac, s_max=s_max)
    if lim.v_min > 0:
        al = rng.uniform(*align)
        u = al * (pf - p0) / d + (1.0 - al) * u
        u /= max(np.linalg.norm(u), 1e-12)
        v0 = u * rng.uniform(1.06 * lim.v_min, 0.94 * lim.v_max) + wind   # airspeed + wind
    else:
        v0 = u * lim.v_max * rng.uniform(0.0, 1.0) ** 0.7
    dz_span = min(abs(pf[2] - p0[2]) + 2.0, 0.5 * (z_hi - z_lo))
    w_worst = np.linalg.norm(wind) + np.linalg.norm(shear) * dz_span
    t_lo, t_hi = t_bracket(d, lim, float(w_worst))
    if lim.v_min > 0:
        t_hi = min(t_hi, t_lo * tight_hi)
        lo, hi = 1.02 * t_lo, max(1.05 * t_lo, 0.95 * t_hi)
    else:
        lo, hi = tight_lo * t_lo, tight_hi * t_lo
    T = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return p0, pf, v0, T, t_lo, wind, shear


def stall_active(C_hat, meta, lim, margin=0.0, slack=0.005):
    """Label rides the stall bound (within 0.005 v_max): outside the network's domain."""
    if lim.v_min <= 0:
        return False
    a, _ = tc._air_hat(C_hat, meta["v_hat"], meta["w_hat"], meta["s_hat"], tc.colloc(tc.N_AUDIT))
    return bool(np.linalg.norm(a, axis=1).min() < lim.v_min / lim.v_max * (1.0 + margin) + slack)


def generate(n, preset, seed, n_colloc=25, margin=0.0, p_exploit=0.0,
             keep_infeasible=0.0, kap_a_max=30.0, s_hat_max=20.0, verbose=False):
    P = PRESETS[preset]
    rng = np.random.default_rng(seed)
    lim = make_limits(preset)
    fw = lim.power is not None
    solver = FixedWingSCP(lim, max(n_colloc, 101), margin=margin) if fw \
        else ShearSOCP(lim, n_colloc, margin=margin)
    rows = {k: [] for k in ("feats", "free", "delta_hat", "v_hat", "w_hat", "s_hat",
                            "kappa", "phys", "meta", "feasible", "stall_active")}
    n_feas = n_inf = tries = n_scp_failed = n_audit = 0
    t_solve = []

    def push(feats, free, d, meta, phys, mrow, feas, sa):
        rows["feats"].append(feats); rows["free"].append(free); rows["delta_hat"].append(d)
        rows["v_hat"].append(meta["v_hat"]); rows["w_hat"].append(meta["w_hat"])
        rows["s_hat"].append(meta["s_hat"]); rows["kappa"].append([meta["kap_a"], meta["kap_g"]])
        rows["phys"].append(phys); rows["meta"].append(mrow)
        rows["feasible"].append(feas); rows["stall_active"].append(sa)

    while n_feas < n:
        tries += 1
        probe = rng.random() < keep_infeasible
        exploit = (not probe) and rng.random() < p_exploit
        if exploit:
            p0, pf, v0, wind, shear = sample_exploit(rng, lim, P["arena"], P["z_lo"], P["z_hi"], P["s_max"])
            dd = float(np.linalg.norm(pf - p0))
            t_lo, t_hi = t_bracket(dd, lim, float(np.linalg.norm(wind)))
            tref = t_lo
            T = float(t_lo * rng.uniform(1.35, min(2.4, max(1.4, t_hi / t_lo))))
        else:
            p0, pf, v0, T, tref, wind, shear = sample_instance(
                rng, lim, P["arena"], P["tight_lo"], P["tight_hi"], P["w_frac"],
                P["s_max"], P["z_lo"], P["z_hi"], P["align"])
        if probe:
            T = tref * rng.uniform(0.45, 1.02)
        prob = tc.Problem(p0, pf, v0, T, lim, wind, shear)
        C_hat, st, tested = None, None, prob
        for _ in range(1 if probe else 4):
            feats, d_hat, meta = prob.normalize()
            t0 = time.perf_counter()
            C_hat, st = solver.solve_hat(d_hat, meta["v_hat"], meta["kap_a"],
                                         meta["w_hat"], meta["s_hat"])
            t_solve.append(time.perf_counter() - t0)
            tested = prob
            if C_hat is not None:
                break
            nxt = prob.T * (1.35 if lim.v_min <= 0 else (0.9 if st == "scp_failed" else 1.12))
            prob = tc.Problem(p0, pf, v0, nxt, lim, wind, shear)
        if C_hat is None and st == "scp_failed":
            n_scp_failed += 1
            continue
        if C_hat is None:
            if keep_infeasible > 0 and n_inf < 0.9 * keep_infeasible * n:
                prob = tested
                feats, d_hat, meta = prob.normalize()
                if meta["kap_a"] <= kap_a_max and np.abs(meta["s_hat"]).max() <= s_hat_max:
                    push(feats, np.zeros(9), d_hat, meta,
                         np.concatenate([p0, pf, v0, [prob.T], wind, shear]),
                         [prob.T, tref, prob.T / tref, float(np.linalg.norm(pf - p0)), np.nan],
                         0.0, False)
                    n_inf += 1
            continue
        C_world = prob.denormalize(C_hat)
        viol = tc.violations(prob, C_world, tc.N_AUDIT)
        if viol["max"] > tc.FEAS_TOL:
            n_audit += 1
            continue
        if meta["kap_a"] > kap_a_max or np.abs(meta["s_hat"]).max() > s_hat_max:
            continue
        push(feats, C_hat[:, 1:].ravel(), d_hat, meta,
             np.concatenate([p0, pf, v0, [prob.T], wind, shear]),
             [prob.T, tref, prob.T / tref, float(np.linalg.norm(pf - p0)), viol["max"]],
             1.0, stall_active(C_hat, meta, lim, margin))
        n_feas += 1
        if verbose and n_feas % 500 == 0:
            print(f"   seed {seed}: {n_feas}/{n}", flush=True)
    out = {k: np.array(v, bool if k == "stall_active" else np.float64) for k, v in rows.items()}
    out.update(preset=preset, n_colloc=n_colloc, margin=margin, n_tries=tries,
               n_scp_failed=n_scp_failed, n_audit_rejected=n_audit,
               t_solve_mean=float(np.mean(t_solve)), t_solve_sum=float(np.sum(t_solve)),
               n_solves=len(t_solve))
    return out


ARRAY_KEYS = ("feats", "free", "delta_hat", "v_hat", "w_hat", "s_hat", "kappa",
              "phys", "meta", "feasible", "stall_active")


def merge(parts):
    out = {k: np.concatenate([p[k] for p in parts]) for k in ARRAY_KEYS}
    out["preset"] = parts[0]["preset"]
    for k in ("n_tries", "n_scp_failed", "n_audit_rejected", "n_solves", "t_solve_sum"):
        out[k] = float(np.sum([p[k] for p in parts]))
    out["t_solve_mean"] = out["t_solve_sum"] / max(out["n_solves"], 1)
    return out


def _job(args):
    return generate(*args[:3], margin=args[3], p_exploit=args[4],
                    keep_infeasible=args[5], verbose=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--preset", required=True, choices=list(PRESETS))
    b.add_argument("--total", type=int, required=True)
    b.add_argument("--chunk", type=int, default=5000)
    b.add_argument("--seed-base", type=int, required=True)
    b.add_argument("--margin", type=float, default=0.0)
    b.add_argument("--p-exploit", type=float, default=0.0)
    b.add_argument("--keep-infeasible", type=float, default=0.0)
    b.add_argument("--jobs", type=int, default=1)
    b.add_argument("--split", type=int, default=1,
                   help="further split each seed chunk across sub-seeds (seed*100+j)")
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    jobs, left, i = [], a.total, 0
    while left > 0:
        n = min(a.chunk, left)
        if a.split > 1:
            for j in range(a.split):
                nj = n // a.split + (1 if j < n % a.split else 0)
                jobs.append((nj, a.preset, (a.seed_base + i) * 100 + j, a.margin,
                             a.p_exploit, a.keep_infeasible))
        else:
            jobs.append((n, a.preset, a.seed_base + i, a.margin, a.p_exploit, a.keep_infeasible))
        left -= n
        i += 1
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        parts = list(ex.map(_job, jobs))
    d = merge(parts)
    d["wall_s"] = time.perf_counter() - t0
    np.savez_compressed(a.out, **d)
    nf = int(d["feasible"].sum())
    print(f"saved {a.out}: {len(d['feats'])} rows ({nf} feasible), tries {int(d['n_tries'])}, "
          f"mean solve {1e3*d['t_solve_mean']:.1f} ms, wall {d['wall_s']:.0f} s")


if __name__ == "__main__":
    main()
