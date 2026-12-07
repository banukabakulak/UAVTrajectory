"""
fpga_link.py -- use the planner running on the FPGA as if it were the network.

FpgaNet(port)(feats, d_hat, kappa_a) -> (1, 3, 4) coefficients, same signature as
uavtraj.model.TrajNet, so closed-loop / GUI code is unchanged between the PyTorch
model and the board (board/board_stream.c on the Zynq PS).

    python fpga_link.py --port /dev/ttyUSB1          # smoke test
    python fpga_link.py --selftest                   # grid conversion, no board
"""
import argparse
import time

import numpy as np

FEAT_FRAC, FEAT_BITS = 20, 32     # ap_fixed<32,12>
OUT_FRAC = 16                     # ap_fixed<24,8>


def to_fixed(x, frac=FEAT_FRAC, bits=FEAT_BITS, name="value"):
    """float -> raw two's-complement, round half away from zero; range-checked."""
    s = float(x) * (1 << frac)
    r = int(s + 0.5) if s >= 0 else -int(-s + 0.5)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if not lo <= r <= hi:
        raise ValueError(f"{name}={x!r} does not fit Q{bits - frac - 1}.{frac}")
    return r


def from_out(raw):
    return raw / float(1 << OUT_FRAC)


class FpgaNet:
    def __init__(self, port, baud=115200, timeout=5.0):
        import serial
        self.ser = serial.Serial(port, baud, timeout=timeout)
        time.sleep(0.3)
        self.ser.reset_input_buffer()
        self.ser.write(b"?\n")
        for _ in range(40):
            ln = self._line()
            if ln.startswith("READY"):
                f = ln.split()
                self.n_in, self.n_out, self.feas_head = int(f[1]), int(f[2]), bool(int(f[3]))
                self.ticks_per_s = int(f[4])
                break
        else:
            raise RuntimeError("board did not answer READY (is board_stream.c running?)")
        self.ticks, self.last_feas_logit = [], None

    def _line(self):
        raw = self.ser.readline()
        if not raw:
            raise RuntimeError("no answer from the board")
        return raw.decode("ascii", "replace").strip()

    def __call__(self, feats, d_hat, kap_a):
        import torch
        f = np.asarray(getattr(feats, "numpy", lambda: feats)(), float).reshape(-1)
        d = np.asarray(getattr(d_hat, "numpy", lambda: d_hat)(), float).reshape(-1)
        k = float(np.asarray(getattr(kap_a, "numpy", lambda: kap_a)()).reshape(-1)[0])
        if f.size != self.n_in:
            raise ValueError(f"board expects {self.n_in} features, got {f.size}")
        ints = [to_fixed(v) for v in f] + [to_fixed(v) for v in d] + [to_fixed(k)]
        self.ser.write(("P " + " ".join(map(str, ints)) + "\n").encode())
        while True:
            ln = self._line()
            if ln.startswith("C "):
                break
            if ln.startswith("E "):
                raise RuntimeError(ln)
        p = ln.split()
        self.ticks.append(int(p[2]))
        self.last_feas_logit = from_out(int(p[3])) if self.feas_head else None
        C = np.array([from_out(int(x)) for x in p[4:16]], np.float32)
        return torch.from_numpy(C.reshape(1, 3, 4))

    def latency_us(self):
        t = np.array(self.ticks, float) / self.ticks_per_s * 1e6
        return dict(min=t.min(), mean=t.mean(), max=t.max(), n=len(t))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        for v in np.random.default_rng(0).uniform(-100, 100, 1000):
            assert abs(to_fixed(v) / (1 << FEAT_FRAC) - v) <= 0.5 / (1 << FEAT_FRAC) + 1e-12
        print("selftest OK")
    else:
        net = FpgaNet(a.port)
        print(net(np.zeros(net.n_in), np.array([0.3, 0.0, 0.05]), 2.0).numpy())
        print(net.latency_us())
