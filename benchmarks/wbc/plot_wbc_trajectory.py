"""Contact forces and joint torques along time from ``wbc_trajectory.py``.

Four panels over the same time axis, with the inferred contact mode as background colour:
(a) vertical contact force of each foot and their sum, in body weights;
(b) horizontal (shear) contact force of each foot, in body weights;
(c) knee torques and (d) ankle-pitch torques of both legs, in N m, with the actuator limit as a dotted line.
In a gait the vertical force should be zero in flight, one foot at a time in single support, and the sum should
exceed the body weight in running (the body is accelerated upwards at push-off).

    python benchmarks/wbc/plot_wbc_trajectory.py benchmarks/wbc/results/trajectory_sprint1_subject2.npz
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from plot_style import DOUBLE_COL, apply_style, save

MODE_COLORS = ["#56B4E9", "#E69F00", "#CC79A7", "#009E73"]       # left, right, flight, double support
G = 9.81


def runs(x):
    edges = np.flatnonzero(np.diff(x)) + 1
    starts = np.concatenate([[0], edges]); stops = np.concatenate([edges, [len(x)]])
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compact", action="store_true", help="single-column figure (3.5 in) of three panels for the paper")
    ap.add_argument("--window", nargs=2, type=float, default=None, metavar=("T0", "T1"), help="time range to show (s in the clip)")
    args = ap.parse_args()
    apply_style()
    d = np.load(args.npz)
    keep = np.ones(len(d["time"]), bool) if args.window is None else (d["time"] >= args.window[0]) & (d["time"] <= args.window[1])
    t, mode = d["time"][keep], d["mode"][keep]
    W = float(d["mass"]) * G
    names = list(d["joint_names"])
    F = d["force_world"][keep]                              # (T, 2, 3)
    tau, lim = d["tau"][keep], d["effort_limit"]
    sides = ("left", "right"); colors = ("#0072B2", "#D55E00")
    panels = ["force", "knee", "ankle"] if args.compact else ["force", "shear", "knee", "ankle"]
    figsize = (3.5, 3.05) if args.compact else (DOUBLE_COL, 5.6)
    fig, ax = plt.subplots(len(panels), 1, figsize=figsize, sharex=True, gridspec_kw=dict(hspace=0.14 if args.compact else 0.12))
    ax = np.atleast_1d(ax)
    labels_y = {"force": "Vertical force\n[body weights]", "shear": "Horizontal force\n[body weights]", "knee": "Knee torque\n[N m]", "ankle": "Ankle torque\n[N m]"}
    for a_, kind in zip(ax, panels):
        if kind == "force":
            for k in range(2):
                a_.plot(t, F[:, k, 2] / W, color=colors[k], label=f"{sides[k]} foot")
            a_.plot(t, F[:, :, 2].sum(1) / W, color="k", lw=1.0, label="sum")
            a_.axhline(1.0, color="0.4", lw=0.7, ls=":")
            a_.text(t[-1], 1.03, "body weight", fontsize=6.5, color="0.35", va="bottom", ha="right")
        elif kind == "shear":
            for k in range(2):
                a_.plot(t, np.linalg.norm(F[:, k, :2], axis=1) / W, color=colors[k])
        else:
            joint = "knee" if kind == "knee" else "ankle_pitch"
            for k in range(2):
                j = names.index(f"{sides[k]}_{joint}_joint")
                a_.plot(t, tau[:, j], color=colors[k])
            a_.axhline(lim[j], color="0.4", lw=0.7, ls=":"); a_.axhline(-lim[j], color="0.4", lw=0.7, ls=":")
        a_.set_ylabel(labels_y[kind])
    ax[-1].set_xlabel("Time in the clip [s]")
    for a_ in ax:
        for s_, e_ in runs(mode):
            a_.axvspan(t[s_] - 0.5 / 30, t[min(e_, len(t) - 1)] - 0.5 / 30 if e_ < len(t) else t[-1] + 0.5 / 30, color=MODE_COLORS[mode[s_]], alpha=0.16, lw=0, zorder=0)
        a_.set_xlim(t[0], t[-1])
    handles, labels = ax[0].get_legend_handles_labels()
    handles += [Patch(color=MODE_COLORS[i], alpha=0.35, label=n.replace("_", " ")) for i, n in enumerate(d["mode_names"])]
    if args.compact:
        fig.subplots_adjust(top=0.86, bottom=0.11, left=0.2, right=0.98)
        fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0), frameon=False, fontsize=6.5, handlelength=1.3, columnspacing=0.9, labelspacing=0.3)
    else:
        fig.legend(handles=handles, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.955), frameon=False, fontsize=7.5, handlelength=1.4, columnspacing=1.0)
        fig.suptitle(f"{d['clip']}: contact forces and joint torques of the whole-body-control QP solutions", y=1.0, fontsize=9)
    out = args.out or os.path.join(HERE, "results", "figures", "wbc_forces_torques.pdf")
    for f in save(fig, out):
        print("wrote", f)


if __name__ == "__main__":
    main()
