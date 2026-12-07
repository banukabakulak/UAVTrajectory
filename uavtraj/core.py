"""
uavtraj.core -- trajectory representation, energy models and feasibility tests.

Per axis, with normalised time tau = t/T in [0, 1],

    p(tau) = p0 + v0 T tau + sum_{k=2}^{5} c_k tau^k                [m]
    v(tau) = v0 + (1/T)   sum_k k c_k tau^{k-1}                      [m/s]
    a(tau) =      (1/T^2) sum_k k(k-1) c_k tau^{k-2}                 [m/s^2]

c_0 = p0 and c_1 = v0 T are fixed by the initial state, so only
(c_2, ..., c_5) are decision variables. The terminal condition p(1) = p_f is
the single linear equation  sum_{k=2}^{5} c_k = Delta = p_f - p0 - v0 T.

Energy models
    multirotor  P = K_W2 |v_air|^2 + K_W0            (CrazyFlie 2.1)
    fixed wing  P = (A V^3 + B n V + C n^2 / V)/eta + P_av   (Skywalker X8 drag
                polar; V airspeed, n load factor)

Everything is non-dimensionalised by the length scale L = v_max T, so a
coefficient c_hat = c / L, a velocity v_hat = v / v_max and an acceleration
budget kappa_a = a_max T / v_max.
"""
from __future__ import annotations

from math import comb

import numpy as np

# ---------------------------------------------------------------- constants
POWERS = np.array([2, 3, 4, 5])          # free monomial powers (quintic)
NC = len(POWERS)
DEGREE = 5
G_ACC = 9.81

KW2, KW0 = 3.3, 5.5                      # CrazyFlie 2.1 power model [W/(m/s)^2], [W]
V_NOM, CAP_MAH = 3.7, 250.0
_WS_TO_MAH = 1.0 / 3.6

FEAS_TOL = 1e-3                          # max relative violation counted as flyable
N_AUDIT = 401                            # dense audit grid on [0, 1]

_gx, _gw = np.polynomial.legendre.leggauss(8)      # exact for |v_air|^2 (deg <= 10)
GL_TAU, GL_W = 0.5 * (_gx + 1.0), 0.5 * _gw
_gq, _gqw = np.polynomial.legendre.leggauss(24)    # fixed-wing drag-polar integrand
GQ_TAU, GQ_W = 0.5 * (_gq + 1.0), 0.5 * _gqw


class FixedWingPower:
    """Electrical power of a small fixed-wing from an identified drag polar.

        C_D = C_D0 + k1 C_L + k2 C_L^2,   L = n W,   C_L = 2 L / (rho S V^2)
        P_aero(V, n) = A V^3 + B n V + C n^2 / V
        A = rho S C_D0 / 2,  B = k1 W,  C = 2 k2 W^2 / (rho S)
        P_elec = P_aero / eta + P_av

    Defaults: Skywalker X8 (Low-Hansen et al., CEAS Aeronaut. J., 2025).
    eta and P_av are stated assumptions; neither changes which trajectory is
    optimal for a fixed horizon.
    """

    def __init__(self, m=3.364, S=0.75, CD0=0.058, k1=-0.034, k2=0.225,
                 rho=1.225, eta=0.5, P_av=8.0, name="Skywalker X8"):
        self.m, self.S, self.CD0, self.k1, self.k2 = m, S, CD0, k1, k2
        self.rho, self.eta, self.P_av, self.name = rho, eta, P_av, name
        W = m * G_ACC
        self.A = 0.5 * rho * S * CD0
        self.B = k1 * W
        self.C = 2.0 * k2 * W * W / (rho * S)

    def beta(self, v_max):            # dimensionless groups of the normalised cost
        return self.B / (self.A * v_max ** 2)

    def gamma(self, v_max):
        return self.C / (self.A * v_max ** 4)

    def aero_W(self, V, n):
        V = np.maximum(np.asarray(V, float), 1e-6)
        return self.A * V ** 3 + self.B * n * V + self.C * n * n / V

    def elec_W(self, V, n):
        return self.aero_W(V, n) / self.eta + self.P_av

    def best_range_speed(self):
        return float((self.C / self.A) ** 0.25)

    def __repr__(self):
        return (f"FixedWingPower({self.name}: m={self.m} kg, S={self.S} m^2, "
                f"C_D={self.CD0}{self.k1:+}C_L{self.k2:+}C_L^2, eta={self.eta}, "
                f"P_av={self.P_av} W)")


X8_POWER = FixedWingPower()


def load_factor(air, acc):
    """|component of (a + g e_z) normal to the airspeed| / g, row-wise."""
    air, acc = np.atleast_2d(air), np.atleast_2d(acc)
    u = air / np.maximum(np.linalg.norm(air, axis=1, keepdims=True), 1e-9)
    f = acc + np.array([0.0, 0.0, G_ACC])
    f_perp = f - np.sum(f * u, axis=1, keepdims=True) * u
    return np.linalg.norm(f_perp, axis=1) / G_ACC


def power_W(lim, air, acc):
    air = np.atleast_2d(air)
    sp = np.linalg.norm(air, axis=1)
    if lim.power is None:
        return KW2 * sp ** 2 + KW0
    return lim.power.elec_W(sp, load_factor(air, acc))


# ---------------------------------------------------------------- bases
def _gram(kind):
    K = POWERS
    M = np.zeros((len(K), len(K)))
    for i, j in enumerate(K):
        for m, k in enumerate(K):
            if kind == "vel":
                M[i, m] = j * k / (j + k - 1)
            elif kind == "acc":
                M[i, m] = j * (j - 1) * k * (k - 1) / (j + k - 3)
            else:
                num = j * (j - 1) * (j - 2) * k * (k - 1) * (k - 2)
                M[i, m] = 0.0 if num == 0 else num / (j + k - 5)
    return M


def bernstein_matrix(n):
    """Monomial -> Bernstein coefficients on [0,1]: M[i,k] = C(i,k)/C(n,k)."""
    M = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        for k in range(i + 1):
            M[i, k] = comb(i, k) / comb(n, k)
    return M


def _rebuild():
    global G_VEL, G_ACCM, G_JERK, C_UNC_DIR, E_UNC_COEF, BZ5, BZ3, L_CHOL
    G_VEL, G_ACCM, G_JERK = _gram("vel"), _gram("acc"), _gram("jerk")
    w = np.linalg.solve(G_VEL, np.ones(NC))
    C_UNC_DIR = w / w.sum()               # quintic: (25/4, -175/12, 175/12, -21/4)
    E_UNC_COEF = float(C_UNC_DIR @ G_VEL @ C_UNC_DIR)
    BZ5 = bernstein_matrix(DEGREE)
    BZ3 = bernstein_matrix(max(1, DEGREE - 2))
    L_CHOL = np.linalg.cholesky(G_VEL)


_rebuild()


def set_degree(d):
    """Re-parameterise the module for a polynomial of degree d >= 3.
    Call before building any solver or network (used by the degree study)."""
    global POWERS, NC, DEGREE
    d = int(d)
    if d < 3:
        raise ValueError("degree must be >= 3")
    POWERS, NC, DEGREE = np.arange(2, d + 1), d - 1, d
    _rebuild()
    return DEGREE


def basis(tau):
    """(Bp, Bv, Ba, Bj), each (Nt, NC): position, velocity, acceleration, jerk."""
    tau = np.atleast_1d(np.asarray(tau, float))
    Bp = np.stack([tau ** k for k in POWERS], 1)
    Bv = np.stack([k * tau ** (k - 1) for k in POWERS], 1)
    Ba = np.stack([k * (k - 1) * tau ** (k - 2) for k in POWERS], 1)
    Bj = np.stack([np.zeros_like(tau) if k == 2 else
                   k * (k - 1) * (k - 2) * tau ** (k - 3) for k in POWERS], 1)
    return Bp, Bv, Ba, Bj


def colloc(n):
    return np.linspace(0.0, 1.0, n)


def air_monomial(v_hat, w_hat, s_hat, C):
    """Monomial coefficients (3, 6) of the normalised airspeed (quintic only)."""
    A = np.zeros((3, 6))
    for ax in range(3):
        A[ax, 0] = v_hat[ax] - w_hat[ax]
        for k in (2, 3, 4, 5):
            A[ax, k - 1] += k * C[ax, k - 2]
    A[0, 1] -= s_hat[0] * v_hat[2]
    A[1, 1] -= s_hat[1] * v_hat[2]
    for k in (2, 3, 4, 5):
        A[0, k] -= s_hat[0] * C[2, k - 2]
        A[1, k] -= s_hat[1] * C[2, k - 2]
    return A


def acc_monomial(C):
    return np.stack([[2 * C[ax, 0], 6 * C[ax, 1], 12 * C[ax, 2], 20 * C[ax, 3]]
                     for ax in range(3)])


def close_coeffs(free, delta):
    """(..., 3) free (c3, c4, c5) + Delta -> (..., 4) with sum == Delta exactly."""
    free, delta = np.asarray(free), np.asarray(delta)
    return np.concatenate([(delta - free.sum(-1))[..., None], free], -1)


# ---------------------------------------------------------------- problem
class Limits:
    """Airframe limits. v_min = 0 for a multirotor, the stall speed otherwise."""

    def __init__(self, v_max=1.0, a_max=1.0, v_min=0.0, power=None,
                 wind_features=True, shear_features=True, mode="box",
                 theta_max_deg=30.0, thrust_to_weight=2.0, t_min_g=0.2):
        self.v_max, self.a_max, self.v_min = float(v_max), float(a_max), float(v_min)
        self.power = power
        self.wind_features, self.shear_features = bool(wind_features), bool(shear_features)
        self.mode = mode
        self.theta_max = np.deg2rad(theta_max_deg)
        self.ttw, self.t_min_g = float(thrust_to_weight), float(t_min_g)

    @property
    def R_min(self):
        """kappa <= a_max / v_min^2  =>  R_min = v_min^2 / a_max (air-relative)."""
        return float("inf") if self.v_min <= 0 else self.v_min ** 2 / self.a_max

    def __repr__(self):
        return f"Limits(v=[{self.v_min},{self.v_max}] m/s, a_max={self.a_max})"


class Problem:
    """One planning request in physical units. Wind w(p) = wind + shear (z - z0)."""

    __slots__ = ("p0", "pf", "v0", "T", "lim", "wind", "shear")

    def __init__(self, p0, pf, v0, T, lim, wind=None, shear=None):
        self.p0, self.pf, self.v0 = (np.asarray(x, float) for x in (p0, pf, v0))
        self.T, self.lim = float(T), lim
        self.wind = np.zeros(3) if wind is None else np.asarray(wind, float)
        self.shear = np.zeros(3) if shear is None else np.asarray(shear, float)

    @property
    def delta_world(self):
        return self.pf - self.p0 - self.v0 * self.T

    def R(self):
        """World -> reduced frame: yaw rotation that zeroes Delta_y."""
        d = self.delta_world
        phi = float(np.arctan2(d[1], d[0]))
        c, s = np.cos(-phi), np.sin(-phi)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def normalize(self):
        """(features, delta_hat, meta), all dimensionless."""
        R, L = self.R(), self.lim.v_max * self.T
        d_hat = (R @ self.delta_world) / L
        v_hat = (R @ self.v0) / self.lim.v_max
        kap_a = self.lim.a_max * self.T / self.lim.v_max
        kap_g = G_ACC * self.T / self.lim.v_max
        w_hat = (R @ self.wind) / self.lim.v_max
        s_hat = (R @ self.shear) * self.T
        f = [d_hat[0], d_hat[2], v_hat[0], v_hat[1], v_hat[2]]
        if self.lim.v_min > 0:
            f.append(self.lim.v_min / self.lim.v_max)
        if self.lim.wind_features:
            f += [w_hat[0], w_hat[1]]
            if self.lim.shear_features:
                f += [s_hat[0], s_hat[1]]
        f.append(kap_a)
        meta = dict(R=R, L=L, v_hat=v_hat, w_hat=w_hat, s_hat=s_hat,
                    kap_a=kap_a, kap_g=kap_g)
        return np.array(f, float), d_hat, meta

    def denormalize(self, C_hat):
        return self.R().T @ (C_hat * self.lim.v_max * self.T)


# ---------------------------------------------------------------- evaluation
def sample_traj(prob, C, n=201):
    tau = colloc(n)
    Bp, Bv, Ba, Bj = basis(tau)
    T = prob.T
    p = prob.p0[None] + np.outer(tau * T, prob.v0) + Bp @ C.T
    v = prob.v0[None] + (Bv @ C.T) / T
    return dict(t=tau * T, tau=tau, p=p, v=v, a=(Ba @ C.T) / T ** 2,
                j=(Bj @ C.T) / T ** 3)


def wind_at(prob, p):
    p = np.atleast_2d(p)
    return prob.wind[None] + prob.shear[None] * (p[:, 2:3] - prob.p0[2])


def airspeed_profile(prob, C, tau):
    tau = np.atleast_1d(tau)
    Bp, Bv, _, _ = basis(tau)
    p = prob.p0[None] + np.outer(tau * prob.T, prob.v0) + Bp @ C.T
    v = prob.v0[None] + (Bv @ C.T) / prob.T
    return v - wind_at(prob, p)


def integral_v2(prob, C):
    """int_0^T |v|^2 dt in closed form: T v0^2 + 2 v0 Delta + c^T G c / T."""
    T, v0, d = prob.T, prob.v0, prob.delta_world
    return float(sum(T * v0[a] ** 2 + 2 * v0[a] * d[a] + C[a] @ G_VEL @ C[a] / T
                     for a in range(3)))


def integral_air2(prob, C):
    if not np.any(prob.shear):
        w = prob.wind
        return float(integral_v2(prob, C) - 2.0 * w @ (prob.pf - prob.p0)
                     + prob.T * (w @ w))
    air = airspeed_profile(prob, C, GL_TAU)
    return float(prob.T * np.sum(GL_W * np.sum(air ** 2, 1)))


def energy(prob, C):
    """Energy in J. E_ctrl_J is the trajectory-dependent part (what a planner
    can change once T is fixed); every energy gap in the paper uses it."""
    pw = prob.lim.power
    if pw is not None:
        air = airspeed_profile(prob, C, GQ_TAU)
        _, _, Ba, _ = basis(GQ_TAU)
        acc = (Ba @ C.T) / prob.T ** 2
        sp = np.linalg.norm(air, axis=1)
        ctrl = prob.T * float(np.sum(GQ_W * pw.aero_W(sp, load_factor(air, acc)))) / pw.eta
        tot = ctrl + pw.P_av * prob.T
    else:
        ctrl = KW2 * integral_air2(prob, C)
        tot = ctrl + KW0 * prob.T
    return dict(E_J=tot, E_ctrl_J=ctrl, E_mAh=tot * _WS_TO_MAH / V_NOM)


def _air_hat(C, v_hat, w_hat, s_hat, tau):
    Bp, Bv, Ba, _ = basis(tau)
    V = v_hat[None] + Bv @ C.T
    dz = v_hat[2] * tau + Bp @ C[2]
    return V - (w_hat[None] + np.outer(dz, s_hat)), Ba @ C.T


def energy_hat_raw(C, v_hat, w_hat, s_hat, kap_g, lim):
    """Dimensionless trajectory-dependent energy (proportional to E_ctrl_J)."""
    if lim.power is None:
        air, _ = _air_hat(C, v_hat, w_hat, s_hat, GL_TAU)
        return float(np.sum(GL_W * np.sum(air ** 2, 1)))
    air, A = _air_hat(C, v_hat, w_hat, s_hat, GQ_TAU)
    sp = np.linalg.norm(air, axis=1)
    u = air / np.maximum(sp[:, None], 1e-9)
    f = A + np.array([0.0, 0.0, kap_g])
    n = np.linalg.norm(f - np.sum(f * u, 1, keepdims=True) * u, axis=1) / kap_g
    be, ga = lim.power.beta(lim.v_max), lim.power.gamma(lim.v_max)
    return float(np.sum(GQ_W * (sp ** 3 + be * n * sp + ga * n * n / np.maximum(sp, 1e-6))))


def violations(prob, C, n=N_AUDIT):
    """Max relative violation of every limit on a dense grid (<= 0: feasible)."""
    tr, lim = sample_traj(prob, C, n), prob.lim
    sp = np.linalg.norm(tr["v"] - wind_at(prob, tr["p"]), axis=1)
    out = {"v": float(np.max(sp / lim.v_max - 1.0))}
    if lim.v_min > 0:
        out["v_lo"] = float(np.max(lim.v_min - sp) / lim.v_max)
    out["a"] = float(np.max(np.linalg.norm(tr["a"], axis=1) / lim.a_max - 1.0))
    cr = np.cross(tr["v"], tr["a"])
    gs = np.maximum(np.linalg.norm(tr["v"], axis=1), 1e-9)
    out["kappa_max"] = float((np.linalg.norm(cr, axis=1) / gs ** 3).max())
    out["terminal"] = float(np.linalg.norm(tr["p"][-1] - prob.pf))
    out["max"] = max(v for k, v in out.items() if k not in ("terminal", "kappa_max"))
    return out


# ---------------------------------------------------------------- baselines
def unconstrained_hat(d_hat):
    """argmin c^T G c s.t. 1^T c = Delta  ->  Delta * G^{-1}1 / (1^T G^{-1} 1)."""
    return d_hat[:, None] * C_UNC_DIR[None, :]


_MJ_A = np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]])


def min_jerk_hat(d_hat, v_hat):
    """Classical rest-to-rest min-jerk quintic: a(0)=0, v(T)=0, a(T)=0."""
    C = np.zeros((3, 4))
    for ax in range(3):
        C[ax, 1:] = np.linalg.solve(_MJ_A, [d_hat[ax], -v_hat[ax], 0.0])
        C[ax, 0] = d_hat[ax] - C[ax, 1:].sum()
    return C


# ---------------------------------------------------------------- certificate
CERT_SPLITS = 8


def _sub_bernstein(deg, splits):
    Bz, h = bernstein_matrix(deg), 1.0 / splits
    out = np.zeros((splits, deg + 1, deg + 1))
    for j in range(splits):
        t0 = j * h
        R = np.zeros((deg + 1, deg + 1))
        for k in range(deg + 1):
            for i in range(k + 1):
                R[i, k] = comb(k, i) * t0 ** (k - i) * h ** i
        out[j] = Bz @ R
    return out


_CERT_MQ = _sub_bernstein(10, CERT_SPLITS)     # |airspeed|^2, degree 10
_CERT_MA = _sub_bernstein(6, CERT_SPLITS)      # |acceleration|^2, degree 6


def certify_plan(C_hat, v_hat, w_hat, s_hat, kap_a, vmin_hat=0.0, tol=FEAS_TOL):
    """Prove a reduced-frame plan inside every limit for ALL tau in [0, 1]
    (Bernstein enclosure on 8 sub-intervals), or reject it. Sufficient, not
    necessary: a flyable plan may be rejected, an unflyable one never passes."""
    A = air_monomial(np.asarray(v_hat, float), np.asarray(w_hat, float),
                     np.asarray(s_hat, float), np.asarray(C_hat, float))
    q = sum(np.convolve(A[a], A[a]) for a in range(3))
    G = acc_monomial(np.asarray(C_hat, float))
    r = sum(np.convolve(G[a], G[a]) for a in range(3))
    bq, br = _CERT_MQ @ q, _CERT_MA @ r
    speed = bool(bq.max() <= (1.0 + tol) ** 2)
    stall = True if vmin_hat <= 0 else bool(bq.min() >= max(vmin_hat - tol, 0.0) ** 2)
    acc = bool(br.max() <= (kap_a * (1.0 + tol)) ** 2)
    return dict(ok=speed and stall and acc, speed=speed, stall=stall, acc=acc)
