"""
uavtraj.model -- the learned planner and a differentiable copy of the physics.

TrajNet: features -> MLP (ReLU, two hidden layers) -> 12 raw outputs
    -> per-coefficient output scaling
    -> radial clip of c_2  (||c_2|| <= kappa_a/2 (1-margin)  <=>  |a(0)| <= a_max)
    -> terminal projection (sum_k c_k = Delta), G-orthogonal on (c3, c4, c5)
The last two layers are fixed, parameter-free and hold for ANY weights.
An optional 13th output is a feasibility/serve logit (fixed wing).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import core as tc


def _proj_dirs():
    u_full = tc.C_UNC_DIR
    gb = np.linalg.solve(tc.G_VEL[1:, 1:], np.ones(tc.NC - 1))
    return (torch.tensor(u_full, dtype=torch.float32),
            torch.tensor(gb / gb.sum(), dtype=torch.float32))


U_FULL, U_TAIL = _proj_dirs()      # quintic: U_TAIL = argmin d^T G_tail d s.t. 1^T d = 1


class FakeQuant(torch.autograd.Function):
    """Symmetric uniform quantiser with a straight-through gradient."""

    @staticmethod
    def forward(ctx, x, bits, scale):
        if not bits:
            return x
        qmax = 2 ** (bits - 1) - 1
        return torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale

    @staticmethod
    def backward(ctx, g):
        return g, None, None


def fq(x, bits, scale):
    return FakeQuant.apply(x, bits, scale)


class QLinear(nn.Linear):
    """Linear layer with per-tensor INT-w weights and INT-a activations (QAT)."""

    def __init__(self, i, o, w_bits=None, a_bits=None, a_range=8.0):
        super().__init__(i, o)
        self.w_bits, self.a_bits = w_bits, a_bits
        self.register_buffer("a_range", torch.tensor(float(a_range)))
        self.calibrating = False

    def forward(self, x):
        w = self.weight
        if self.w_bits:
            s = w.abs().max().detach().clamp_min(1e-8) / (2 ** (self.w_bits - 1) - 1)
            w = fq(w, self.w_bits, s)
        y = nn.functional.linear(x, w, self.bias)
        if self.calibrating:
            with torch.no_grad():
                self.a_range.fill_(float(torch.quantile(y.abs().flatten().float(), 0.999).clamp_min(1e-3)))
        elif self.a_bits:
            y = fq(y, self.a_bits, self.a_range / (2 ** (self.a_bits - 1) - 1))
        return y

    def effective_weight(self):
        w = self.weight.detach()
        if self.w_bits:
            qm = 2 ** (self.w_bits - 1) - 1
            sc = (w.abs().max() / qm).clamp_min(1e-8)
            w = torch.clamp(torch.round(w / sc), -qm - 1, qm) * sc
        return w


class TrajNet(nn.Module):
    def __init__(self, n_in, hidden=(64, 64), w_bits=None, a_bits=None,
                 clip_a0=True, clip_margin=0.0, feas_head=False, term_proj=True):
        super().__init__()
        self.clip_a0, self.clip_margin = clip_a0, float(clip_margin)
        self.feas_head, self.term_proj = bool(feas_head), bool(term_proj)
        dims, layers = [n_in] + list(hidden), []
        for i in range(len(dims) - 1):
            layers += [QLinear(dims[i], dims[i + 1], w_bits, a_bits), nn.ReLU()]
        layers += [QLinear(dims[-1], 12 + int(feas_head), w_bits, a_bits)]
        self.net = nn.Sequential(*layers)
        self.register_buffer("in_mu", torch.zeros(n_in))
        self.register_buffer("in_sd", torch.ones(n_in))
        self.register_buffer("out_sd", torch.full((4,), 3.0))

    def set_input_norm(self, mu, sd):
        self.in_mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
        self.in_sd.copy_(torch.as_tensor(sd, dtype=torch.float32).clamp_min(1e-6))

    def set_output_scale(self, sd4):
        self.out_sd.copy_(torch.as_tensor(sd4, dtype=torch.float32).clamp_min(1e-3))

    def feasibility(self, feats):
        return self.net((feats - self.in_mu) / self.in_sd)[:, 12]

    def forward(self, feats, delta_hat, kap_a):
        raw = self.net((feats - self.in_mu) / self.in_sd)
        C = raw[:, :12].view(-1, 3, 4) * self.out_sd[None, None, :]
        if self.clip_a0:
            c2 = C[:, :, 0]
            r = c2.norm(dim=1, keepdim=True).clamp_min(1e-9)
            c2 = c2 * torch.clamp((kap_a[:, None] / 2.0) * (1.0 - self.clip_margin) / r, max=1.0)
            tail = C[:, :, 1:]
            if self.term_proj:
                resid = delta_hat - c2 - tail.sum(-1)
                tail = tail + resid[:, :, None] * U_TAIL[None, None, :]
            return torch.cat([c2[:, :, None], tail], -1)
        if not self.term_proj:
            return C
        return C + (delta_hat - C.sum(-1))[:, :, None] * U_FULL[None, None, :]

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def calibrate(self, feats, delta_hat, kap_a):
        ql = [l for l in self.net if isinstance(l, QLinear)]
        for l in ql:
            l.calibrating = True
        self(feats, delta_hat, kap_a)
        for l in ql:
            l.calibrating = False
        return [float(l.a_range) for l in ql]


class Physics(nn.Module):
    """Normalised energy and squared-hinge constraint penalties (torch)."""

    def __init__(self, n_colloc=25, margin=0.0, v_min_hat=0.0, stall_weight=3.0,
                 power=None, v_max=1.0):
        super().__init__()
        self.power, self.margin = power, float(margin)
        self.v_min_hat, self.stall_weight = float(v_min_hat), float(stall_weight)
        if power is not None:
            self.beta, self.gamma = float(power.beta(v_max)), float(power.gamma(v_max))
        f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        tau = tc.colloc(n_colloc)
        Bp, Bv, Ba, _ = tc.basis(tau)
        Bpq, Bvq, _, _ = tc.basis(tc.GL_TAU)
        Bp24, Bv24, Ba24, _ = tc.basis(tc.GQ_TAU)
        for k, v in dict(tau=tau, Bp=Bp, Bv=Bv, Ba=Ba, tauq=tc.GL_TAU, Bpq=Bpq, Bvq=Bvq,
                         GLW=tc.GL_W, tau24=tc.GQ_TAU, Bp24=Bp24, Bv24=Bv24, Ba24=Ba24,
                         GQW=tc.GQ_W, G=tc.G_VEL).items():
            self.register_buffer(k, f(v))

    def airspeed(self, C, v_hat, w_hat, s_hat, Bp, Bv, tau):
        V = v_hat[:, None, :] + torch.einsum("tk,bak->bta", Bv, C)
        dz = v_hat[:, 2:3] * tau[None] + torch.einsum("tk,bk->bt", Bp, C[:, 2])
        W = w_hat[:, None, :] + (0 if s_hat is None else dz[:, :, None] * s_hat[:, None, :])
        return V - W

    def energy_hat(self, C, v_hat, w_hat, s_hat, kap_g):
        if self.power is not None:
            air = self.airspeed(C, v_hat, w_hat, s_hat, self.Bp24, self.Bv24, self.tau24)
            sp = air.norm(dim=-1).clamp_min(1e-4)
            u = air / sp[..., None]
            A = torch.einsum("tk,bak->bta", self.Ba24, C)
            f = A.clone()
            f[..., 2] = f[..., 2] + kap_g[:, None]
            n = (f - (f * u).sum(-1, keepdim=True) * u).norm(dim=-1) / kap_g[:, None]
            p = sp ** 3 + self.beta * n * sp + self.gamma * n * n / sp
            return torch.einsum("t,bt->b", self.GQW, p)
        air = self.airspeed(C, v_hat, w_hat, s_hat, self.Bpq, self.Bvq, self.tauq)
        return torch.einsum("t,bta->b", self.GLW, air ** 2)

    def gdist(self, C, C_ref):
        """Energy-metric distance (C - C*)^T G (C - C*): the supervised loss."""
        E = C - C_ref
        return torch.einsum("bak,kl,bal->b", E, self.G, E)

    def violation(self, C, v_hat, kap_a, w_hat, s_hat):
        m = 1.0 - self.margin
        sp = self.airspeed(C, v_hat, w_hat, s_hat, self.Bp, self.Bv, self.tau).norm(dim=-1)
        pen = torch.relu(sp - m) ** 2
        if self.v_min_hat > 0:
            pen = pen + self.stall_weight * torch.relu(self.v_min_hat * (1 + self.margin) - sp) ** 2
        am = torch.einsum("tk,bak->bta", self.Ba, C).norm(dim=-1)
        pen = pen + torch.relu(am - m * kap_a[:, None]) ** 2 / kap_a[:, None] ** 2
        return pen.sum(1)

    def max_violation(self, C, v_hat, kap_a, w_hat, s_hat):
        sp = self.airspeed(C, v_hat, w_hat, s_hat, self.Bp, self.Bv, self.tau).norm(dim=-1)
        m = (sp - 1.0).amax(1)
        if self.v_min_hat > 0:
            m = torch.maximum(m, (self.v_min_hat - sp).amax(1))
        am = torch.einsum("tk,bak->bta", self.Ba, C).norm(dim=-1)
        return torch.maximum(m, (am / kap_a[:, None] - 1.0).amax(1))


def load_net(path):
    ck = torch.load(path, weights_only=False)
    net = TrajNet(ck["n_in"], tuple(ck["hidden"]), w_bits=ck.get("w_bits") or None,
                  a_bits=ck.get("a_bits") or None, clip_a0=ck.get("clip_a0", True),
                  clip_margin=ck.get("clip_margin", 0.0), feas_head=ck.get("feas_head", False),
                  term_proj=ck.get("term_proj", True))
    missing, unexpected = net.load_state_dict(ck["state"], strict=False)
    if [k for k in missing if not k.endswith("a_range")] or unexpected:
        raise RuntimeError(f"checkpoint mismatch {missing} {unexpected}")
    net.eval()
    ql = [l for l in net.net if isinstance(l, QLinear)]
    for l, b in zip(ql, ck.get("a_bits_per_layer") or []):
        l.a_bits = b or None
    for l, r in zip(ql, ck.get("a_ranges") or []):
        l.a_range.fill_(float(r))
    return net, ck
