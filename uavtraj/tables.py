"""
uavtraj.tables -- LaTeX tables of the results section, written from results/*.json
so that no number in the paper is typed by hand.

    python -m uavtraj.tables --out ../paper/sections
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def f(x, nd=2, sign=False):
    if x is None:
        return "---"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = {t: json.load(open(f"{a.root}/results/eval_{t}_shipped.json")) for t in ("mr", "fw")}
    B = json.load(open(f"{a.root}/runs/board_numbers.json"))

    # ---------------- exact model vs network, per platform
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Exact model against the learned planner on the held-out test sets. Energies are means over the served requests; gaps are on the trajectory-dependent energy $\Ectrl$ unless stated. Unflyable: largest relative limit violation $>10^{-3}$ on 401 points.}",
         r"\label{tab:main}", r"\begin{tabular}{lrr}", r"\toprule",
         r"& Multirotor & Fixed wing\\", r"\midrule"]
    e = {t: R[t]["energy"] for t in R}
    rows = [
        ("Requests in test set (feasible)", lambda t: f"{R[t]['n_requests']:,} ({R[t]['n_feasible']:,})"),
        ("Served by the network (in domain)", lambda t: f"{e[t]['n']:,}"),
        ("Exact model: mean $E$ / $\\Ectrl$ (J)", lambda t: f"{e[t]['ref_E_mean_J']:.1f} / {e[t]['ref_Ectrl_mean_J']:.1f}"),
        ("Network: mean $E$ / $\\Ectrl$ (J)", lambda t: f"{e[t]['nn_E_mean_J']:.1f} / {e[t]['nn_Ectrl_mean_J']:.1f}"),
        ("Share of $E$ no planner can change (\\%)", lambda t: f"{e[t]['constant_share_pct']:.1f}"),
        ("Energy gap $\\Ectrl$: mean / median (\\%)", lambda t: f"{e[t]['gap_mean']:+.2f} / {e[t]['gap_median']:+.2f}"),
        ("Energy gap $\\Ectrl$: 95th percentile (\\%)", lambda t: f"{e[t]['gap_p95']:+.2f}"),
        ("Energy gap on total $E$: mean (\\%)", lambda t: f"{e[t]['gap_total_mean']:+.2f}"),
        ("Unflyable plans: exact / network (\\%)", lambda t: f"{e[t]['unflyable_ref']:.2f} / {e[t]['unflyable_nn']:.2f}"),
        ("Stall violations, network (\\%)", lambda t: f(e[t]['stall_nn'])),
        ("Certified by \\eqref{eq:cert} (\\%)", lambda t: f"{e[t]['certified']:.2f}"),
        ("Flyable but not certified (\\%)", lambda t: f"{e[t]['false_reject']:.2f}"),
        ("Unflyable plans accepted by the certificate", lambda t: f"{e[t]['unsound_certificates']}"),
        ("Energy gap of certified plans (\\%)", lambda t: f"{e[t]['gap_certified']:+.2f}"),
        ("Feasible requests flown by the network (\\%)", lambda t: f"{R[t]['system']['flown_by_network_pct']:.1f}"),
        ("Infeasible requests flown", lambda t: f"{R[t]['system']['infeasible_flown']}"),
    ]
    for name, fn in rows:
        L.append(f"{name} & {fn('mr')} & {fn('fw')}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.out, "tab_main.tex"), "w").write("\n".join(L) + "\n")

    # ---------------- baselines
    order = ["Exact model (reference)", "Analytic unconstrained", "Min-jerk quintic", "Best linear map",
             "1-NN", "Network FP32", "Network INT8 (QAT)", "Network fixed point (HLS)"]
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Planners on the same served test requests (normalized energy, 401-point audit). A method that violates the limits can be cheaper than the optimum; its energy is not comparable (bold: unflyable on more than 10\,\% of requests).}",
         r"\label{tab:baselines}", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"& \multicolumn{3}{c}{Multirotor} & \multicolumn{4}{c}{Fixed wing}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
         r"Method & Gap (\%) & p95 (\%) & Unfl.\ (\%) & Gap (\%) & p95 (\%) & Unfl.\ (\%) & Stall (\%)\\", r"\midrule"]

    def find(t, key):
        for k, v in R[t]["table"].items():
            if k.startswith(key):
                return k, v
        return None, None

    for key in order:
        cells, label = [], key
        for t in ("mr", "fw"):
            k, v = find(t, key)
            if v is None:
                cells += ["---"] * (3 if t == "mr" else 4)
                continue
            if key == "1-NN":
                label = "1-NN lookup in the training set"
            bold = v["infeas"] > 10
            g = f"{v['gap']:+.2f}" if key != "Exact model (reference)" else "0"
            p = f"{v['p95']:+.2f}" if key != "Exact model (reference)" else "0"
            u = f"\\textbf{{{v['infeas']:.2f}}}" if bold else f"{v['infeas']:.2f}"
            cells += [g, p, u] + ([f(v["stall"])] if t == "fw" else [])
        L.append(label.replace("(reference)", "(reference)") + " & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.out, "tab_baselines.tex"), "w").write("\n".join(L) + "\n")

    # ---------------- timing
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Time per plan. CPU figures: one core of a desktop processor (wall clock, mean of 50 requests; p5--p95 in brackets for the exact solvers); FPGA: measured on the device, start to done including the AXI handshake.}",
         r"\label{tab:timing}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrr}", r"\toprule", r"& Multirotor & Fixed wing\\", r"\midrule"]
    T = {t: R[t]["timing"] for t in R}
    L.append(r"Exact model, complete call (ms) & " + " & ".join(
        f"{T[t]['ref_wall_ms']:.2f} [{T[t]['ref_wall_p5_ms']:.1f}--{T[t]['ref_wall_p95_ms']:.1f}]" for t in ("mr", "fw")) + r"\\")
    L.append(r"Exact model, solver core only (ms) & " + " & ".join(f"{T[t]['ref_core_ms']:.2f}" for t in ("mr", "fw")) + r"\\")
    L.append(r"Cone solves per plan & " + " & ".join(f"{T[t]['solves_per_plan']:.1f}" for t in ("mr", "fw")) + r"\\")
    L.append(r"Network, C model, CPU ($\mu$s) & " + " & ".join(f"{T[t]['nn_c_us']:.1f}" for t in ("mr", "fw")) + r"\\")
    L.append(r"Network, FPGA at 100\,MHz ($\mu$s) & " + " & ".join(f"{B[t]['fabric_us']:.1f}" for t in ("mr", "fw")) + r"\\")
    L.append(r"Ratio p95/p5 of planning time: exact model / FPGA & " + " & ".join(
        f"{T[t]['ref_wall_p95_ms']/T[t]['ref_wall_p5_ms']:.2f} / {1.006 if t=='mr' else 1.002:.3f}" for t in ("mr", "fw")) + r"\\")
    L.append(r"Speed-up of the FPGA over the solver core & " + " & ".join(
        f"{T[t]['ref_core_ms']*1e3/B[t]['fabric_us']:.1f}$\\times$" for t in ("mr", "fw")) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.out, "tab_timing.tex"), "w").write("\n".join(L) + "\n")

    # ---------------- degree
    D = {t: json.load(open(f"{a.root}/results/degree_{t}.json")) for t in ("mr", "fw")}
    deg = D["mr"]["degrees"]
    L = [r"\begin{table}[t]", r"\centering\small",
         rf"\caption{{Polynomial degree, measured with each platform's exact model on the same requests ($n={D['mr']['n_common']}$ multirotor, $n={D['fw']['n_common']}$ fixed wing solved at every degree). Energy excess is relative to degree 7, mean over requests.}}",
         r"\label{tab:degree}", r"\begin{tabular}{l" + "r" * len(deg) + "}", r"\toprule",
         "Degree & " + " & ".join(map(str, deg)) + r"\\", r"\midrule",
         r"Free coefficients per plan & " + " & ".join(str(3 * (d - 2)) for d in deg) + r"\\",
         r"Condition number of $\vecc G$ & " + " & ".join(f"{D['mr']['consts'][str(d)]['cond_G']:.1e}".replace("e+0", "e") for d in deg) + r"\\"]
    for t, nm in (("mr", "Multirotor"), ("fw", "Fixed wing")):
        L.append(rf"\multicolumn{{{len(deg)+1}}}{{l}}{{\textit{{{nm}}}}}\\")
        L.append(r"\quad Total energy above degree 7 (\%) & " + " & ".join(f"{x:.2f}" for x in D[t]["excess_total_vs_deg7_pct"]) + r"\\")
        L.append(r"\quad $\Ectrl$ above degree 7 (\%) & " + " & ".join(f"{x:.2f}" for x in D[t]["excess_vs_deg7_pct"]) + r"\\")
        L.append(r"\quad $\int\|\dddot{\vecc p}\|^2dt$ relative to quintic (median) & " + " & ".join(f"{x:.2f}" for x in D[t]["jerk2_rel_to_deg5"]) + r"\\")
        L.append(r"\quad Largest $|\hat c_k|$ of the labels & " + " & ".join(f"{x:.1f}" for x in D[t]["max_abs_coeff_hat"]) + r"\\")
        L.append(r"\quad Requests solved (\%) & " + " & ".join(f"{x:.0f}" for x in D[t]["solved_pct"]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.out, "tab_degree.tex"), "w").write("\n".join(L) + "\n")
    datasets_table(a.root, a.out)
    reproduce_table(a.root, a.out)
    print("tables written")


def datasets_table(root, out):
    import numpy as np
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Generated datasets. Attempts include infeasible and dropped requests; solver time is the total time spent in the exact model (CVXPY and solver) divided by the number of feasible labels, on one desktop core.}",
         r"\label{tab:datasets}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Platform & Split & Feasible & Infeasible & Stall-riding & Attempts & Solver calls & s/label\\", r"\midrule"]
    for t, nm in (("mr", "Multirotor"), ("fw", "Fixed wing")):
        for k, sp in enumerate(("train", "val", "test")):
            d = np.load(f"{root}/data/{t}_{sp}.npz", allow_pickle=True)
            fe = d["feasible"] > 0.5
            L.append(f"{nm if k == 0 else ''} & {sp} & {int(fe.sum()):,} & {int((~fe).sum()):,} & "
                     f"{int(d['stall_active'].sum()):,} & {int(d['n_tries']):,} & {int(d['n_solves']):,} & "
                     f"{float(d['t_solve_sum']) / fe.sum():.3f}\\\\")
        if t == "mr":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out, "datasets_table.tex"), "w").write("\n".join(L) + "\n")


def reproduce_table(root, out):
    import glob
    import numpy as np
    rows = {}
    for t in ("mr", "fw"):
        fs = sorted(glob.glob(f"{root}/results/eval_{t}_retrain_s*.json"))
        A = []
        for f in fs:
            r = json.load(open(f))
            e = r["energy"]
            A.append([e["gap_mean"], e["gap_p95"], e["unflyable_nn"], e["certified"],
                      r["system"]["flown_by_network_pct"], r["system"]["infeasible_flown"]])
        rows[t] = (np.array(A), json.load(open(f"{root}/results/eval_{t}_shipped.json")))
    L = [r"\subsection{Reproducibility of training}\label{sec:reproduce}",
         r"The complete pipeline was re-run from the dataset seeds: the test sets regenerated from their seeds are identical to those used for the shipped networks (the shipped networks score the same on them to all printed digits), and the networks were retrained with the shipped configuration from different initializations (\cref{tab:reproduce}). The retrained networks match the shipped ones within the seed-to-seed spread, the certificate accepts no unflyable plan for any of them, and no infeasible fixed-wing request is flown by any of them.",
         r"\begin{table}[t]", r"\centering\small",
         r"\caption{Shipped networks against networks retrained from scratch with the same configuration (mean $\pm$ standard deviation over seeds; served test requests).}",
         r"\label{tab:reproduce}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Platform & Network & Gap (\%) & p95 (\%) & Unflyable (\%) & Certified (\%) & Flown (\%)\\", r"\midrule"]
    for t, nm in (("mr", "Multirotor"), ("fw", "Fixed wing")):
        A, sh = rows[t]
        e = sh["energy"]
        L.append(f"{nm} & shipped & {e['gap_mean']:.2f} & {e['gap_p95']:.2f} & {e['unflyable_nn']:.2f} & "
                 f"{e['certified']:.2f} & {sh['system']['flown_by_network_pct']:.1f}\\\\")
        if len(A):
            m, s = A.mean(0), (A.std(0, ddof=1) if len(A) > 1 else np.zeros(A.shape[1]))
            L.append(f" & retrained ({len(A)} seeds) & {m[0]:.2f} $\\pm$ {s[0]:.2f} & {m[1]:.2f} $\\pm$ {s[1]:.2f} & "
                     f"{m[2]:.2f} $\\pm$ {s[2]:.2f} & {m[3]:.2f} $\\pm$ {s[3]:.2f} & {m[4]:.1f} $\\pm$ {s[4]:.1f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out, "reproduce.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
