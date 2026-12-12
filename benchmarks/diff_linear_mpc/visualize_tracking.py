"""Closed-loop tracking of the initial and the learned MPC weights on the held-out set, from the files ``evaluate.py`` writes.

    python visualize_tracking.py --run outputs/development_cupiqp

Writes ``tracking_initial_vs_learned.pdf`` into the run directory: top-down and 3D paths of one held-out member (the one with the median initial position error), the position, roll/pitch
and thrust time series of that member against the reference, and the position error over time of all held-out members (median and 5-95% band).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CI, CL = "tab:orange", "tab:blue"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--member", type=int, default=None, help="held-out member to show (default: median initial error)")
    a = ap.parse_args()
    d = np.load(os.path.join(a.run, "eval_heldout.npz"))
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    dt = cfg["timing"]["dt_sim"] * cfg["timing"]["substeps"]
    X = {k: d[f"{k}_x"] for k in ("initial", "trained")}
    R = {k: d[f"{k}_ref"] for k in ("initial", "trained")}
    U = {k: d[f"{k}_u"] for k in ("initial", "trained")}
    err = {k: np.linalg.norm(X[k][:, :, :3] - R[k][:, :, :3], axis=2) for k in X}              # (T+1, B)
    rms = np.sqrt((err["initial"][1:] ** 2).mean(0))
    m = a.member if a.member is not None else int(np.argsort(rms)[len(rms) // 2])
    T = X["initial"].shape[0]
    t = dt * np.arange(T)
    ref = R["trained"][:, m]
    fig = plt.figure(figsize=(17, 9), layout="constrained")
    gs = fig.add_gridspec(3, 4, width_ratios=[1.1, 1.1, 1, 1])
    ax = fig.add_subplot(gs[0:2, 0]); ax.plot(ref[:, 0], ref[:, 1], "k--", lw=1, label="reference")
    for k, c in (("initial", CI), ("trained", CL)):
        ax.plot(X[k][:, m, 0], X[k][:, m, 1], color=c, lw=1.2, label=f"{k} weights")
    ax.plot(X["initial"][0, m, 0], X["initial"][0, m, 1], "ko", ms=4); ax.set(xlabel="x [m]", ylabel="y [m]", title="top-down path (dot = start)", aspect="equal"); ax.legend(fontsize=8)
    a3 = fig.add_subplot(gs[0:2, 1], projection="3d"); a3.plot(ref[:, 0], ref[:, 1], ref[:, 2], "k--", lw=1)
    for k, c in (("initial", CI), ("trained", CL)):
        a3.plot(X[k][:, m, 0], X[k][:, m, 1], X[k][:, m, 2], color=c, lw=1.2)
    a3.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", zlim=(0.8, 1.2), title="3D path"); a3.set_box_aspect((2, 1, 0.8)); a3.legend(["reference", "initial", "trained"], fontsize=7)
    for j, (name, idx) in enumerate((("x [m]", 0), ("y [m]", 1), ("z [m]", 2))):
        a_ = fig.add_subplot(gs[j, 2]); a_.plot(t, ref[:, idx], "k--", lw=1)
        for k, c in (("initial", CI), ("trained", CL)):
            a_.plot(t, X[k][:, m, idx], color=c, lw=1.1)
        a_.set_ylabel(name); a_.grid(alpha=.3)
        if j == 2:
            a_.set_xlabel("time [s]")
    a_ = fig.add_subplot(gs[0, 3]); a_.plot(t, np.degrees(ref[:, 6]), "k--", lw=1)
    for k, c in (("initial", CI), ("trained", CL)):
        a_.plot(t, np.degrees(X[k][:, m, 6]), color=c, lw=1.1)
    a_.set_ylabel("roll [deg]"); a_.grid(alpha=.3)
    a_ = fig.add_subplot(gs[1, 3]); a_.plot(t, np.degrees(ref[:, 7]), "k--", lw=1)
    for k, c in (("initial", CI), ("trained", CL)):
        a_.plot(t, np.degrees(X[k][:, m, 7]), color=c, lw=1.1)
    a_.set_ylabel("pitch [deg]"); a_.grid(alpha=.3)
    a_ = fig.add_subplot(gs[2, 3])
    for k, c in (("initial", CI), ("trained", CL)):
        a_.plot(t[1:], U[k][:, m].mean(1), color=c, lw=1.1)
    a_.set(ylabel="mean normalized thrust u", xlabel="time [s]"); a_.grid(alpha=.3)
    a_ = fig.add_subplot(gs[2, 0:2])
    for k, c in (("initial", CI), ("trained", CL)):
        lo, med, hi = np.quantile(err[k], [0.05, 0.5, 0.95], axis=1)
        a_.fill_between(t, 1e3 * lo, 1e3 * hi, color=c, alpha=.2); a_.plot(t, 1e3 * med, color=c, label=f"{k}: median {1e3 * np.sqrt((err[k][1:] ** 2).mean()):.1f} mm RMS over {err[k].shape[1]} members")
    a_.set(xlabel="time [s]", ylabel="position error [mm] (median, 5-95%)"); a_.grid(alpha=.3); a_.legend(fontsize=8)
    fig.suptitle(f"Closed-loop tracking on the held-out set: initial vs learned weights (shown member {m})")
    fig.savefig(os.path.join(a.run, "tracking_initial_vs_learned.pdf"))
    print("wrote", os.path.join(a.run, "tracking_initial_vs_learned.pdf"))


if __name__ == "__main__":
    main()
