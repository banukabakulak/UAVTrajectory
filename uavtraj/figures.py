"""
uavtraj.figures -- every data figure of the paper (PDF, vector).

    python -m uavtraj.figures --out ../paper/figures
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import core as tc  # noqa: E402
from .datagen import make_limits  # noqa: E402
from .model import load_net  # noqa: E402
from .train import load, full_C  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
INK, INK2 = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9,
                     "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.dpi": 300,
                     "legend.frameon": False})
NAME = {"fw": "Fixed wing (Skywalker X8)", "mr": "Multirotor (Crazyflie 2.1)"}


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("  wrote", name)


# ---------------------------------------------------------------- trajectories
def fig_trajectories(out, R):
    fig = plt.figure(figsize=(7.1, 5.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], wspace=0.55, hspace=0.5)
    for row, tag in enumerate(("mr", "fw")):
        te = load(f"{R}/data/{tag}_test.npz")
        net, ck = load_net(f"{R}/runs/{tag}_final.pt")
        lim = make_limits(te["preset"])
        keep = (te["FE"] > 0.5) & (te["SA"] < 0.5)
        idx = torch.where(keep)[0].numpy()
        gap = np.load(f"{R}/results/eval_{tag}_shipped_gap.npy")
        # representative: a request whose energy gap is the median and whose
        # optimum uses the limits (headwind or turn)
        order = np.argsort(np.abs(gap - np.median(gap)))
        pick = None
        for j in order[:400]:
            i = idx[j]
            ph = te["PH"][i].numpy()
            if np.linalg.norm(ph[10:12]) > 0.25 * lim.v_max and te["M"][i, 3] > 0.45 * (400 if tag == "fw" else 10):
                pick = (i, j)
                break
        i, j = pick
        ph = te["PH"][i].numpy()
        pr = tc.Problem(ph[0:3], ph[3:6], ph[6:9], ph[9], lim, ph[10:13], ph[13:16])
        with torch.no_grad():
            Cn = net(te["F"][i:i + 1], te["D"][i:i + 1], te["KP"][i:i + 1, 0])[0].double().numpy()
        Cr = full_C(te["Y"][i:i + 1], te["D"][i:i + 1])[0].double().numpy()
        trr, trn = tc.sample_traj(pr, pr.denormalize(Cr), 301), tc.sample_traj(pr, pr.denormalize(Cn), 301)
        ax = fig.add_subplot(gs[row, 0], projection="3d")
        ax.plot(*trr["p"].T, color=BLUE, lw=1.8, label="exact model")
        ax.plot(*trn["p"].T, color=ORANGE, lw=1.3, ls="--", label="network")
        ax.scatter(*pr.p0, color=INK, s=10)
        ax.scatter(*pr.pf, color=INK, marker="x", s=18)
        ax.quiver(*pr.p0, *(pr.v0 / np.linalg.norm(pr.v0) * 0.12 * np.ptp(trr["p"][:, 0])), color=INK2, lw=0.8)
        ax.set_xlabel("x (m)", labelpad=-6); ax.set_ylabel("y (m)", labelpad=-6); ax.set_zlabel("z (m)", labelpad=-7)
        ax.tick_params(labelsize=6)
        ax.set_box_aspect(None, zoom=0.85)
        ax.tick_params(pad=-2)
        ax.set_title(NAME[tag], loc="left", fontsize=8.5)
        if row == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.0))
        a1 = fig.add_subplot(gs[row, 1])
        for tr, C, col, ls in ((trr, Cr, BLUE, "-"), (trn, Cn, ORANGE, "--")):
            sp = np.linalg.norm(tr["v"] - tc.wind_at(pr, tr["p"]), axis=1)
            a1.plot(tr["t"], sp, color=col, ls=ls)
        a1.axhline(lim.v_max, color=INK2, lw=0.8, ls=":")
        a1.text(pr.T, lim.v_max, r" $v_{\max}$", va="center", fontsize=7, color=INK2)
        if lim.v_min > 0:
            a1.axhline(lim.v_min, color=INK2, lw=0.8, ls=":")
            a1.text(pr.T, lim.v_min, r" $v_{\min}$", va="center", fontsize=7, color=INK2)
        a1.set_xlabel("t (s)"); a1.set_ylabel("airspeed (m/s)")
        a1.set_ylim(0, lim.v_max * 1.12)
        a2 = fig.add_subplot(gs[row, 2])
        for tr, col, ls in ((trr, BLUE, "-"), (trn, ORANGE, "--")):
            a2.plot(tr["t"], np.linalg.norm(tr["a"], axis=1), color=col, ls=ls)
        a2.axhline(lim.a_max, color=INK2, lw=0.8, ls=":")
        a2.text(pr.T, lim.a_max, r" $a_{\max}$", va="center", fontsize=7, color=INK2)
        a2.set_xlabel("t (s)"); a2.set_ylabel(r"$\|\ddot{p}\|$ (m/s$^2$)")
        a2.set_ylim(0, lim.a_max * 1.15)
        e = gap[j] * 100
        a1.set_title(f"T = {pr.T:.1f} s, |w| = {np.linalg.norm(pr.wind):.1f} m/s, gap {e:+.1f}%", loc="left", fontsize=7.5, color=INK2)
    _save(fig, out, "fig_trajectories.pdf")


# ---------------------------------------------------------------- energy gap distribution
def fig_gap(out, R):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.4))
    for ax, tag in zip(axs, ("mr", "fw")):
        g = 100 * np.load(f"{R}/results/eval_{tag}_shipped_gap.npy")
        bins = np.linspace(min(-1, g.min()), np.quantile(g, 0.995), 60)
        ax.hist(g, bins=bins, color=BLUE, edgecolor="white", linewidth=0.3)
        for (q, lab), yf in zip(((np.median(g), "median"), (np.quantile(g, 0.95), "p95")), (0.93, 0.75)):
            ax.axvline(q, color=INK, lw=0.8, ls="--")
            ax.text(q, ax.get_ylim()[1] * yf, f" {lab} {q:+.1f}%", fontsize=7, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.set_xlabel("energy gap to exact model (%)")
        ax.set_ylabel("instances")
        ax.set_title(f"{NAME[tag]}, n = {len(g):,}", loc="left")
    fig.tight_layout()
    _save(fig, out, "fig_gap_hist.pdf")


# ---------------------------------------------------------------- learning curves
def fig_learning(out, R):
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 3.8), sharex="col")
    for c, tag in enumerate(("mr", "fw")):
        rows = list(csv.DictReader(open(f"{R}/runs/{tag}_final_history.csv")))
        ep = np.array([int(r["epoch"]) for r in rows])
        f = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])  # noqa: E731
        sw = ep[[r["phase"] == "self" for r in rows]].min()
        qs = ep[[r["qat"] == "1" for r in rows]].min()
        a = axs[0, c]
        a.plot(ep, f("val_gap"), color=BLUE, label="mean")
        a.plot(ep, f("val_gap_p95"), color=ORANGE, label="95th percentile")
        a.set_yscale("log"); a.set_ylabel("val. energy gap (%)")
        a.set_title(NAME[tag], loc="left")
        a.legend(loc="upper right")
        b = axs[1, c]
        b.plot(ep, f("val_infeas"), color=BLUE, label="unflyable")
        if tag == "fw":
            b.plot(ep, f("val_stall"), color=AQUA, label="stall")
        b.set_yscale("log"); b.set_ylabel("val. rate (%)"); b.set_xlabel("epoch")
        b.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 0.93))
        from matplotlib.ticker import LogLocator, NullFormatter
        for x in (a, b):
            x.yaxis.set_minor_formatter(NullFormatter())
        for x in (a, b):
            for v, lab in ((sw, "self-sup."), (qs, "INT8 QAT")):
                x.axvline(v, color=INK2, lw=0.7, ls=":")
                if x is b:
                    x.text(v, x.get_ylim()[1], " " + lab, fontsize=6.5, color=INK2, va="top", ha="left")
    fig.tight_layout()
    _save(fig, out, "fig_learning.pdf")


# ---------------------------------------------------------------- degree study
def fig_degree(out, R):
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.35))
    D = {t: json.load(open(f"{R}/results/degree_{t}.json")) for t in ("mr", "fw")}
    deg = np.array(D["mr"]["degrees"])
    for t, col, mk in (("mr", BLUE, "o"), ("fw", ORANGE, "s")):
        lab = NAME[t].split(" (")[0]
        axs[0].plot(deg[:-1], D[t]["excess_total_vs_deg7_pct"][:-1], color=col, marker=mk, ms=4, label=lab)
        axs[1].plot(deg, D[t]["jerk2_rel_to_deg5"], color=col, marker=mk, ms=4, label=lab)
        axs[2].plot(deg, D[t]["max_abs_coeff_hat"], color=col, marker=mk, ms=4, label=lab)
    axs[0].axhline(0.5, color=INK, lw=0.8, ls="--")
    axs[0].text(5.6, 0.55, "0.5% budget", fontsize=6.5)
    axs[0].set_ylabel("total energy above degree 7 (%)"); axs[0].set_yscale("log")
    axs[1].set_ylabel(r"$\int\|\dddot p\|^2dt$ relative to quintic"); axs[1].set_yscale("log")
    axs[2].axhline(128, color=INK, lw=0.8, ls="--")
    axs[2].text(3, 140, r"output word $\pm 128$", fontsize=6.5)
    axs[2].set_yscale("log"); axs[2].set_ylabel(r"largest $|\hat c_k|$ of exact labels")
    axs[2].set_ylim(1, 400)
    for x in axs:
        x.set_xlabel("polynomial degree"); x.set_xticks(deg)
        x.axvline(5, color=INK2, lw=0.6, ls=":")
    axs[1].legend(loc="upper left")
    fig.tight_layout()
    _save(fig, out, "fig_degree.pdf")


# ---------------------------------------------------------------- width study
def fig_widths(out, R):
    W = json.load(open(f"{R}/results/widths.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.3))
    for ax, key, lab in ((axs[0], "gap", "mean energy gap (%)"), (axs[1], "infeas", "unflyable plans (%)")):
        x = np.arange(3)
        for k, (t, col) in enumerate((("mr", BLUE), ("fw", ORANGE))):
            v = W[{"mr": "multirotor", "fw": "fixedwing"}[t]]
            ys = [v[w][key] for w in ("32x32", "64x64", "128x128")]
            ax.bar(x + (k - 0.5) * 0.36, ys, 0.34, color=col, label=NAME[t].split(" (")[0])
            for xi, y in zip(x + (k - 0.5) * 0.36, ys):
                ax.text(xi, y, f"{y:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x, ["32×32", "64×64", "128×128"]); ax.set_ylabel(lab); ax.set_xlabel("hidden layers")
        ax.grid(axis="x", visible=False)
    axs[0].legend(loc="upper right")
    fig.tight_layout()
    _save(fig, out, "fig_widths.pdf")


# ---------------------------------------------------------------- planning time
def fig_timing(out, R):
    rows = []
    for t in ("mr", "fw"):
        e = json.load(open(f"{R}/results/eval_{t}_shipped.json"))["timing"]
        b = json.load(open(f"{R}/runs/board_numbers.json"))[t]
        rows.append((t, e["ref_wall_ms"] * 1e3, e["ref_core_ms"] * 1e3, e["nn_c_us"], b["fabric_us"]))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    labs = ["exact solver\n(wall, CPU)", "exact solver\n(solver core)", "network\n(C, CPU)", "network\n(FPGA, 100 MHz)"]
    x = np.arange(4)
    for k, (t, *v) in enumerate(rows):
        col = BLUE if t == "mr" else ORANGE
        ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=NAME[t].split(" (")[0])
        for xi, y in zip(x + (k - 0.5) * 0.38, v):
            ax.text(xi, y * 1.15, f"{y:,.0f}" if y >= 10 else f"{y:.1f}", ha="center", fontsize=6)
    ax.set_yscale("log"); ax.set_ylabel(r"time per plan ($\mu$s)")
    ax.set_xticks(x, labs, fontsize=6.5); ax.grid(axis="x", visible=False)
    ax.set_ylim(1, 3e6)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.15))
    _save(fig, out, "fig_timing.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    figs = dict(trajectories=fig_trajectories, gap=fig_gap, learning=fig_learning,
                degree=fig_degree, widths=fig_widths, timing=fig_timing)
    for k, f in figs.items():
        if a.only and k not in a.only:
            continue
        try:
            f(a.out, a.root)
        except Exception as e:  # keep going; report
            print(f"  {k} skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
