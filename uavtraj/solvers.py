"""
uavtraj.solvers -- the exact (reference) trajectory optimisers.

Multirotor  ShearSOCP     convex: quadratic energy, airspeed ball (SOC) and
                          acceleration ball (SOC) at N collocation nodes. Solved
                          to global optimality by CLARABEL (interior point).
Fixed wing  FixedWingSCP  non-convex: drag-polar energy and the stall bound
                          |v_air| >= v_min. Sequential convex programming with
                          an elastic, linearised stall constraint, then an SLSQP
                          polish on the true cost. Returns a local optimum.
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp

from . import core as tc

OK = ("optimal", "optimal_inaccurate")


def _solve(pr):
    try:
        pr.solve(solver=cp.CLARABEL)
    except Exception:
        try:
            pr.solve(solver=cp.SCS)
        except Exception:
            return "error"
    return pr.status


# ======================================================================
# Multirotor: exact SOCP (affine wind field with vertical shear)
# ======================================================================
class ShearSOCP:
    r"""min  int_0^1 |v_air(tau)|^2 dtau                       (energy, exact by GL quadrature)
        s.t. sum_k c_{d,k} = Delta_d                           (terminal position, d = x,y,z)
             |v_air(tau_i)| <= 1 - margin,  i = 1..N           (max airspeed, SOC)
             |a(tau_i)|     <= (1 - margin) kappa_a            (max acceleration, SOC)
             u_i . v_air(tau_i) >= v_min_hat                   (only for SCP use)
    in normalised variables; 3 x NC decision variables."""

    def __init__(self, lim, n_colloc=25, margin=0.0):
        self.lim, self.margin = lim, float(margin)
        self.tau = tc.colloc(n_colloc)
        self.Bp, self.Bv, self.Ba, _ = tc.basis(self.tau)
        self.Bpq, self.Bvq, _, _ = tc.basis(tc.GL_TAU)
        self.tauq, self.sqw = tc.GL_TAU, np.sqrt(tc.GL_W)
        self.nc = tc.NC
        self.last_core_s, self.last_solves = 0.0, 0

    def _air(self, C, Bp, Bv, tau, v, w, s):
        V = v[None, :] + Bv @ C.T
        dz = v[2] * tau + Bp @ C[2]
        return V - (w[None, :] + cp.reshape(dz, (len(tau), 1), order="C") @ np.asarray(s)[None, :])

    def _build(self, d, v, kap_a, w, s, feas_only, vmin, air_ref):
        m = 1.0 - self.margin
        C = cp.Variable((3, self.nc))
        air_c = self._air(C, self.Bp, self.Bv, self.tau, v, w, s)
        air_q = self._air(C, self.Bpq, self.Bvq, self.tauq, v, w, s)
        cons = [C @ np.ones(self.nc) == d,
                cp.norm(air_c, axis=1) <= m,
                cp.norm(self.Ba @ C.T, axis=1) <= m * kap_a]
        if vmin > 0 and air_ref is not None:
            U = air_ref / np.maximum(np.linalg.norm(air_ref, axis=1, keepdims=True), 1e-9)
            cons.append(cp.sum(cp.multiply(U, air_c), axis=1) >= vmin * (1.0 + self.margin))
        obj = cp.Minimize(0.0 if feas_only else
                          cp.sum_squares(cp.multiply(self.sqw[:, None], air_q)))
        return C, cp.Problem(obj, cons)

    def solve_hat(self, d_hat, v_hat, kap_a, w_hat, s_hat, feas_only=False,
                  vmin_hat=0.0, scp_iters=6, tol=1e-4, **_):
        air_ref, C_prev, st = None, None, "not_solved"
        self.last_core_s, self.last_solves = 0.0, 0
        for _ in range(max(1, scp_iters if vmin_hat > 0 else 1)):
            C, pr = self._build(d_hat, v_hat, kap_a, w_hat, s_hat, feas_only,
                                vmin_hat, air_ref)
            st = _solve(pr)
            try:
                self.last_core_s += float(pr.solver_stats.solve_time)
                self.last_solves += 1
            except (AttributeError, TypeError):
                pass
            if st not in OK or C.value is None:
                return None, st
            Cv = np.array(C.value)
            V = v_hat[None] + self.Bv @ Cv.T
            dz = v_hat[2] * self.tau + self.Bp @ Cv[2]
            air_ref = V - (w_hat[None] + np.outer(dz, s_hat))
            if C_prev is not None and np.abs(Cv - C_prev).max() < tol:
                C_prev = Cv
                break
            C_prev = Cv
        return (None if feas_only else C_prev), st

    def solve(self, prob):
        _, d, m = prob.normalize()
        C, st = self.solve_hat(d, m["v_hat"], m["kap_a"], m["w_hat"], m["s_hat"],
                               vmin_hat=prob.lim.v_min / prob.lim.v_max)
        return (None, st) if C is None else (prob.denormalize(C), st)

    def feasible(self, prob):
        _, d, m = prob.normalize()
        _, st = self.solve_hat(d, m["v_hat"], m["kap_a"], m["w_hat"], m["s_hat"],
                               feas_only=True, vmin_hat=prob.lim.v_min / prob.lim.v_max)
        return st in OK


# ======================================================================
# Fixed wing: drag-polar energy, stall bound by SCP, NLP polish
# ======================================================================
class FixedWingSCP:
    r"""Normalised cost  J(c) = int_0^1 [ |a|^3 + beta n |a| + gamma n^2/|a| ] dtau,
    a = v_air/v_max, n = load factor. At iterate k, with u_i (airspeed direction)
    and n_i (load factor) frozen at iterate k-1:
        |a|^3            convex, exact
        beta n |a|       -> beta n_i (u_i . a)                 (beta < 0 for the X8)
        gamma n^2/|a|    -> gamma |P_i (A + kap_g e_z)|^2 / (kap_g^2 u_i . a)
        |a| >= v_min     -> u_i . a_i >= v_min - sigma_i,  sigma >= 0, penalised l1
    Each step is an SOCP (DPP: compiled once per solver object). Iterate from the
    quadratic-cost optimum until the true cost changes by < tol with zero slack,
    then polish with SLSQP on the true cost under the same nodal constraints."""

    def __init__(self, lim, n_colloc=101, margin=0.0, n_quad=24, polish=True):
        if lim.power is None:
            raise ValueError("FixedWingSCP needs lim.power")
        self.lim, self.margin, self.polish = lim, float(margin), bool(polish)
        self.beta, self.gamma = lim.power.beta(lim.v_max), lim.power.gamma(lim.v_max)
        self.tau = tc.colloc(n_colloc)
        gx, gw = np.polynomial.legendre.leggauss(n_quad)
        self.tq, self.wq = 0.5 * (gx + 1.0), 0.5 * gw
        self.Bp, self.Bv, self.Ba, _ = tc.basis(self.tau)
        self.Bpq, self.Bvq, self.Baq, _ = tc.basis(self.tq)
        nc, nq = len(self.tau), len(self.tq)
        C = cp.Variable((3, tc.NC))
        Xc, Xq, Yq = cp.Variable((nc, 3)), cp.Variable((nq, 3)), cp.Variable((nq, 3))
        P = dict(d=cp.Parameter(3), v=cp.Parameter(3), w=cp.Parameter(3),
                 s=cp.Parameter(3), sv=cp.Parameter(3),
                 kap_a=cp.Parameter(nonneg=True), kap_g=cp.Parameter(nonneg=True),
                 vmin=cp.Parameter(nonneg=True), Uc=cp.Parameter((nc, 3)),
                 Bn=cp.Parameter((nq, 3)), Uq=cp.Parameter((nq, 3)),
                 Q=[cp.Parameter((3, 3)) for _ in range(nq)])
        self.C, self.P = C, P

        def air(Bp_, Bv_, t_):
            cols = []
            for ax in range(3):
                col = P["v"][ax] + Bv_ @ C[ax] - P["w"][ax]
                if ax < 2:
                    col = col - (P["sv"][ax] * t_ + P["s"][ax] * (Bp_ @ C[2]))
                cols.append(col)
            return cp.vstack(cols).T

        m = 1.0 - self.margin
        ez = np.zeros((nq, 3)); ez[:, 2] = 1.0
        self.sig = sig = cp.Variable(nc, nonneg=True)
        cons = [C @ np.ones(tc.NC) == P["d"], Xc == air(self.Bp, self.Bv, self.tau),
                Xq == air(self.Bpq, self.Bvq, self.tq),
                Yq == (self.Baq @ C.T) + P["kap_g"] * ez,
                cp.norm(Xc, axis=1) <= m,
                cp.norm(self.Ba @ C.T, axis=1) <= m * P["kap_a"],
                cp.sum(cp.multiply(P["Uc"], Xc), axis=1) >= P["vmin"] - sig]
        cube = cp.sum(cp.multiply(self.wq, cp.power(cp.norm(Xq, axis=1), 3)))
        lin = cp.sum(cp.multiply(P["Bn"], Xq))
        Zq, rq = cp.Variable((nq, 3)), cp.Variable(nq)
        cons_fw = cons + [rq == cp.sum(cp.multiply(P["Uq"], Xq), axis=1)]
        cons_fw += [Zq[i] == P["Q"][i] @ Yq[i] for i in range(nq)]
        ind = sum(cp.quad_over_lin(Zq[i], rq[i]) for i in range(nq))
        self.pen = cp.Parameter(nonneg=True, value=1e3)
        self.prob = cp.Problem(cp.Minimize(cube + lin + ind + self.pen * cp.sum(sig)), cons_fw)
        self.prob0 = cp.Problem(cp.Minimize(
            cp.sum(cp.multiply(self.wq, cp.sum(cp.square(Xq), axis=1))) + self.pen * cp.sum(sig)), cons)
        self.last_core_s = self.last_solves = self.last_iters = 0
        self.last_polish_gain = 0.0

    def _air_num(self, Cv, Bp_, Bv_, t_, v, w, s):
        V = v[None] + Bv_ @ Cv.T
        dz = v[2] * t_ + Bp_ @ Cv[2]
        return V - (w[None] + np.outer(dz, s))

    def true_cost(self, Cv, v, w, s, kap_g):
        a = self._air_num(Cv, self.Bpq, self.Bvq, self.tq, v, w, s)
        sp = np.linalg.norm(a, axis=1)
        u = a / np.maximum(sp[:, None], 1e-9)
        f = self.Baq @ Cv.T + np.array([0.0, 0.0, kap_g])
        n = np.linalg.norm(f - np.sum(f * u, 1, keepdims=True) * u, axis=1) / kap_g
        return float(np.sum(self.wq * (sp ** 3 + self.beta * n * sp
                                       + self.gamma * n * n / np.maximum(sp, 1e-6))))

    def _run(self, pr):
        st = _solve(pr)
        try:
            self.last_core_s += float(pr.solver_stats.solve_time)
            self.last_solves += 1
        except (AttributeError, TypeError):
            pass
        return st

    def solve_hat(self, d_hat, v_hat, kap_a, w_hat, s_hat, kap_g=None,
                  vmin_hat=None, scp_iters=12, tol=1e-6, **_):
        """Returns (C_hat, status). 'relax_infeasible': infeasible even without
        the stall bound (certified). 'scp_failed': no stall-free point found
        (not a proof of infeasibility)."""
        P, lim = self.P, self.lim
        kap_g = kap_a * tc.G_ACC / lim.a_max if kap_g is None else kap_g
        vmin_hat = lim.v_min / lim.v_max if vmin_hat is None else vmin_hat
        v, w, s = (np.asarray(x, float) for x in (v_hat, w_hat, s_hat))
        s = s.copy(); s[2] = 0.0
        P["d"].value = np.asarray(d_hat, float)
        P["v"].value, P["w"].value, P["s"].value, P["sv"].value = v, w, s, s * v[2]
        P["kap_a"].value, P["kap_g"].value = float(max(kap_a, 1e-9)), float(max(kap_g, 1e-9))
        self.last_core_s, self.last_solves, self.last_iters = 0.0, 0, 0
        P["vmin"].value = 0.0
        P["Uc"].value = np.zeros((len(self.tau), 3))
        st = self._run(self.prob0)
        if st not in OK or self.C.value is None:
            return None, "relax_infeasible"
        Cv, J_prev = np.array(self.C.value), np.inf
        P["vmin"].value = float(vmin_hat * (1.0 + self.margin))
        slack = np.inf
        for k in range(scp_iters):
            ac = self._air_num(Cv, self.Bp, self.Bv, self.tau, v, w, s)
            aq = self._air_num(Cv, self.Bpq, self.Bvq, self.tq, v, w, s)
            uc = ac / np.maximum(np.linalg.norm(ac, axis=1, keepdims=True), 1e-9)
            spq = np.linalg.norm(aq, axis=1)
            uq = aq / np.maximum(spq[:, None], 1e-9)
            f = self.Baq @ Cv.T + np.array([0.0, 0.0, kap_g])
            nq = np.linalg.norm(f - np.sum(f * uq, 1, keepdims=True) * uq, axis=1) / kap_g
            P["Uc"].value, P["Uq"].value = uc, uq
            P["Bn"].value = (self.wq * self.beta * nq)[:, None] * uq
            for i, q in enumerate(P["Q"]):
                q.value = np.sqrt(self.wq[i] * self.gamma) / kap_g * (np.eye(3) - np.outer(uq[i], uq[i]))
            st = self._run(self.prob)
            self.last_iters = k + 1
            if st not in OK or self.C.value is None:
                return None, "scp_failed"
            Cv = np.array(self.C.value)
            slack = float(np.max(self.sig.value))
            J = self.true_cost(Cv, v, w, s, kap_g)
            if slack <= 1e-7 and abs(J_prev - J) <= tol * max(abs(J), 1e-9):
                break
            J_prev = J if slack <= 1e-7 else np.inf
        if slack > 1e-7:
            return None, "scp_failed"
        if self.polish:
            Cv = self._polish(Cv, np.asarray(d_hat, float), v, w, s, float(kap_a),
                              float(kap_g), float(vmin_hat))
        return Cv, st

    def _polish(self, Cv, d_hat, v, w, s, kap_a, kap_g, vmin_hat):
        from scipy.optimize import minimize
        m, vlo = 1.0 - self.margin, vmin_hat * (1.0 + self.margin)

        def full(x):
            f = x.reshape(3, -1)
            return np.concatenate([(d_hat - f.sum(-1))[:, None], f], -1)

        def g(x):
            Cx = full(x)
            sp = np.linalg.norm(self._air_num(Cx, self.Bp, self.Bv, self.tau, v, w, s), axis=1)
            return np.concatenate([m - sp, sp - vlo,
                                   m * kap_a - np.linalg.norm(self.Ba @ Cx.T, axis=1)])
        J0 = self.true_cost(Cv, v, w, s, kap_g)
        try:
            r = minimize(lambda x: self.true_cost(full(x), v, w, s, kap_g),
                         Cv[:, 1:].ravel(), method="SLSQP",
                         constraints=[dict(type="ineq", fun=g)],
                         options=dict(maxiter=200, ftol=1e-13))
        except Exception:
            return Cv
        if r.fun < J0 and g(r.x).min() >= -1e-9:
            self.last_polish_gain = (J0 - r.fun) / J0
            return full(r.x)
        self.last_polish_gain = 0.0
        return Cv

    def solve(self, prob):
        _, d, m = prob.normalize()
        C, st = self.solve_hat(d, m["v_hat"], m["kap_a"], m["w_hat"], m["s_hat"], m["kap_g"])
        return (None, st) if C is None else (prob.denormalize(C), st)

    def feasible(self, prob):
        return self.solve(prob)[0] is not None


def label_solver(lim, n_colloc=None, margin=0.0):
    """The reference solver of an airframe."""
    if lim.power is not None:
        return FixedWingSCP(lim, n_colloc or 101, margin=margin)
    return ShearSOCP(lim, n_colloc or 25, margin=margin)


def min_time_shear(solver, p0, pf, v0, lim, wind, shear, t_lo=0.2, t_hi=200.0,
                   tol=1e-2, iters=30):
    """Smallest horizon admitting a feasible quintic (bisection on feasibility)."""
    mk = lambda T: tc.Problem(p0, pf, v0, T, lim, wind, shear)  # noqa: E731
    if not solver.feasible(mk(t_hi)):
        for Tt in np.geomspace(max(t_lo, 1e-2), t_hi, 40):
            if solver.feasible(mk(Tt)):
                t_hi = Tt
                break
        else:
            return None
    lo, hi = t_lo, t_hi
    if solver.feasible(mk(lo)):
        return lo
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if solver.feasible(mk(mid)) else (mid, hi)
        if hi - lo < tol:
            break
    return hi
