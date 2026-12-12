"""The learning figure of the paper in one row of three panels (``learning_combined.pdf``, two columns wide), for one configuration:

    python plot_paper_learning_combined.py --config development_b256 --out outputs/paper_tables_b256

(c) loss versus wall-clock training time with the end of every run marked and labelled (the solver legend is shared with (b)), (a) top-down paths of one held-out
closed-loop rollout with the initial and with the learned MPC weights (the member with the median initial error, run of ``outputs/<config>_cupiqp``), (b) training loss versus Adam step (all solvers coincide).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from plot_style import DOUBLE_COL, SOLVER_STYLE, apply_style, panel_label, save  # noqa: E402
from plot_paper_learning import CURVE, NAMES, SOLVERS, STYLE_KEY  # noqa: E402


def small_caps(name):
    """``cuPIQP-dense`` -> ``\\textsc{cuPIQP}-dense``: solver names are set in small capitals in the paper (needs LaTeX text, see ``main``)."""
    head, sep, tail = name.partition("-")
    return "\\textsc{" + head + "}" + sep + tail


def loss_panels(ax0, ax1, config):
    logs = {s: json.load(open(f"outputs/{config}_{s}/log.json")) for s in SOLVERS}
    final = {s: logs[s]["iterations"][-1]["loss"] for s in SOLVERS}
    med = float(np.median(list(final.values())))
    odd = [s for s in SOLVERS if abs(final[s] - med) > 0.1 * med]               # solvers whose training did not follow the others (e.g. a solver that never converges)
    t_max = max(logs[s]["iterations"][-1]["train_seconds"] for s in SOLVERS if s not in odd)
    x_hi = 1.06 * t_max                                                       # the axis follows the solvers that train; a slower odd one runs off the right edge and is labelled there
    for s in SOLVERS:
        st = SOLVER_STYLE[STYLE_KEY[s]]
        its = logs[s]["iterations"]
        loss = np.array([i["loss"] for i in its])
        t = np.array([i["train_seconds"] for i in its])
        ax0.plot(np.arange(1, len(its) + 1), loss, color=st["color"], **CURVE[s])
        ax1.plot(t, loss, color=st["color"], label=small_caps(NAMES[s]), **CURVE[s])
        if t[-1] > x_hi:
            k = int(np.searchsorted(t, x_hi))
            ax1.annotate(f"{t[-1]:.0f} s $\\rightarrow$", (x_hi, loss[k]), xytext=(-2, -9), textcoords="offset points", ha="right", va="top", fontsize=7, color="0.35")
            continue
        ax1.plot(t[-1], loss[-1], marker=st["marker"], markersize=st["ms"] + 1.6, color=st["color"], markeredgecolor="white", markeredgewidth=0.6, zorder=6, linestyle="none")
        dx, dy, ha = {"cupiqp-multistage": (3, -7, "right"), "moreau": (0, -7, "right")}.get(s, (0, -7, "center"))
        ax1.annotate(f"{t[-1]:.0f} s", (t[-1], loss[-1]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="top", fontsize=7, color=st["color"] if s != "qpax" else "0.35")
    ax0.set(xlabel="Adam step", xlim=(0, 61))
    ax1.set(xlabel="Training wall-clock time [s]", xlim=(0, x_hi))
    ax0.xaxis.set_major_locator(MultipleLocator(20))
    ax1.xaxis.set_major_locator(MultipleLocator(50 if t_max < 300 else 200))
    for a in (ax0, ax1):
        a.set_ylim(0.0040, 0.0215)
        a.yaxis.set_major_locator(MultipleLocator(0.005))
        a.yaxis.set_minor_locator(MultipleLocator(0.001))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    note = "all solvers coincide" if not odd else "all but " + ", ".join(small_caps(NAMES[s]) for s in odd) + " coincide"
    ax0.text(0.97, 0.78 if odd else 0.93, note, transform=ax0.transAxes, ha="right", va="top", fontsize=7, color="0.25")
    return ax1.get_legend_handles_labels()


def topdown_panels(ax_c, ax_d, run):
    """(c) initial and (d) learned weights, each against the reference, for the held-out member with the median initial error."""
    d = np.load(os.path.join(run, "eval_heldout.npz"))
    err0 = np.linalg.norm(d["initial_x"][:, :, :3] - d["initial_ref"][:, :, :3], axis=2)
    m = int(np.argsort(np.sqrt((err0[1:] ** 2).mean(0)))[err0.shape[1] // 2])
    ref = d["trained_ref"][:, m]
    lap = len(ref) // 3 + 1          # one lap of the periodic reference: with all three laps the offset dashes fill each other's gaps
    handles = []
    for ax, k, c, lab in ((ax_c, "initial", "tab:orange", "initial"), (ax_d, "trained", "tab:blue", "learned")):
        x = d[f"{k}_x"][:, m]
        handles.append(ax.plot(x[:, 0], x[:, 1], color=c, lw=1.0, alpha=0.95, label=lab, zorder=2, solid_capstyle="round")[0])
        r = ax.plot(ref[:lap, 0], ref[:lap, 1], color="k", ls=(0, (3.5, 2.5)), lw=0.8, label="reference", zorder=3)[0]
        ax.plot(x[0, 0], x[0, 1], "ko", ms=2.2, zorder=4)
        ax.set(aspect="equal", xlim=(-1.12, 1.12), ylim=(-0.62, 0.62), ylabel="y [m]")
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_c.tick_params(labelbottom=False)
    ax_d.set(xlabel="x [m]")
    return [r] + handles, ["reference"] + [h.get_label() for h in handles]


def main(config, out):
    os.environ["PLOT_USETEX"] = "1"                        # small-capital solver names in the legend; Times text as in the paper
    apply_style()
    plt.rcParams["text.latex.preamble"] = r"\usepackage{mathptmx}"
    fig = plt.figure(figsize=(DOUBLE_COL, 2.3))
    # columns: (a) the two path panels, (b) loss vs step, (c) loss vs wall-clock time (the solver legend is shared by (b) and (c))
    outer = fig.add_gridspec(1, 2, width_ratios=(0.58, 2.1), wspace=0.14, top=0.9, bottom=0.175, left=0.055, right=0.995)
    gs_b = outer[0].subgridspec(2, 1, hspace=0.2)        # (a): the two path panels
    gs_bc = outer[1].subgridspec(1, 2, wspace=0.06)      # (b), (c): share the loss axis, hence close together
    ax_step, ax_wall = fig.add_subplot(gs_bc[0]), fig.add_subplot(gs_bc[1])
    ax_init, ax_learn = fig.add_subplot(gs_b[0]), fig.add_subplot(gs_b[1])
    h_loss, l_loss = loss_panels(ax_step, ax_wall, config)
    ax_step.set_ylabel("Training loss")                    # (b) and (c) share the loss axis: labels on the left one only
    ax_wall.tick_params(labelleft=False)
    h_path, l_path = topdown_panels(ax_init, ax_learn, f"outputs/{config}_cupiqp")
    # panel labels centred below the x-axis labels, in figure coordinates so that all sit on one line
    for a, lab in zip((ax_learn, ax_step, ax_wall), ("(a)", "(b)", "(c)")):
        pa = a.get_position()
        fig.text((pa.x0 + pa.x1) / 2, 0.012, "\\textbf{" + lab + "}", ha="center", va="bottom", fontsize=8.5)
    for a in (ax_step, ax_wall, ax_init, ax_learn):  # compact: axis labels close to the tick numbers, tick numbers close to the axes
        a.xaxis.labelpad, a.yaxis.labelpad = 1.5, 1.0
        a.tick_params(pad=1.5)
    p_path, p_wall, p_step = ax_init.get_position(), ax_wall.get_position(), ax_step.get_position()
    y = p_step.y1 + 0.015
    fig.legend(h_path, l_path, loc="lower center", bbox_to_anchor=((p_path.x0 + p_path.x1) / 2, y), ncol=3, fontsize=6.3, frameon=False, columnspacing=0.6, handlelength=1.2, handletextpad=0.35)
    fig.legend(h_loss, l_loss, loc="lower center", bbox_to_anchor=((p_step.x0 + p_wall.x1) / 2, y), ncol=5, fontsize=6.5, frameon=False, columnspacing=2.6, handlelength=1.9, handletextpad=0.5)
    save(fig, os.path.join(out, "learning_combined.pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="development_b256")
    ap.add_argument("--out", default="outputs/paper_tables_b256")
    a = ap.parse_args()
    main(a.config, a.out)
    print("wrote", os.path.join(a.out, "learning_combined.pdf"))
