"""Publication figures of the batch-size scaling of the IK benchmark.

Reads the JSON files written by ``run_ik_benchmark.py --json`` (several files are
merged) and draws, with the shared style of ``plot_style.py``:

* ``ik_scaling_<robot>.pdf``  one single-column figure per robot: the total time of
  one batched solve against the batch size, both axes logarithmic, one line per
  solver;
* ``ik_scaling_time.pdf``     all robots in one row, 7.16 in wide so that it spans both columns of
  an IEEE template, ordered by dimension, with larger fonts;
* ``ik_scaling_time_and_iterations.pdf`` (with ``--iterations``) the row above with, below it, the
  iterations of every solver (see below), a separate figure to use instead of the row;
* ``ik_scaling_humanoids.pdf`` the two humanoids (G1, Talos), time in the top row and,
  below it, the speed-up of the best cuPIQP backend over every baseline, i.e.
  ``t_baseline / min(t_dense, t_sparse)``: above 1 cuPIQP is faster.

Iterations (``run_ik_iterations.py``): at the largest batch size, one column per solver (the two cuPIQP backends
take identical iterations): a bubble is an iteration count and its area the share of the problems that needed it, a black bar
is the median. The distribution does not change with the batch size, only the slowest problem of the batch grows by one or two.

Each line is the median over the timed solves; the shaded band is their 25th to 75th
percentile. A point where the solver did not report every problem of the batch as
solved is drawn as an open marker. Figures are written as vector PDF (TrueType fonts
embedded).

    python benchmarks/ik/plot_ik_scaling.py benchmarks/ik/results/ik_paper.json \\
        --iterations benchmarks/ik/results/ik_iterations_paper.json
"""
import argparse
import json
import os
import sys

import matplotlib
import matplotlib.transforms
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root
from plot_style import (CUPIQP, DOUBLE_COL, SINGLE_COL, SOLVER_ORDER, SOLVER_STYLE, apply_style,
                        format_batch_axis, format_time_axis, panel_label, save, solver_label)

TITLES = {"g1_wbc": "G1 WBC", "g1_hands": "G1+hands IK", "franka_droid": "Franka IK", "aloha_tape": "ALOHA IK", "franka": "Franka IK", "g1_gmr": "G1 (GMR)", "talos_gmr": "Talos (GMR)", "kinova_gen2": "Kinova Gen2", "dual_arms": "Dual arms", "sigmaban": "Sigmaban", "g1": "G1 IK", "talos": "Talos IK"}
GRID_ROBOTS = ["franka_droid", "aloha_tape", "g1", "g1_hands", "g1_wbc"]      # in order of dimension
HUMANOIDS = ["g1", "talos"]
MAX_ITER = 100                 # iteration limit of every solver in the benchmark; a count at this value is a failed solve
FORMATS = ("pdf",)


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += json.load(f)
    return rows


def solvers_of(rows, robot):
    present = {r["solver"] for r in rows if r["robot"] == robot}
    return [s for s in SOLVER_ORDER if s in present]


def series(rows, robot, solver):
    return sorted((r for r in rows if r["robot"] == robot and r["solver"] == solver), key=lambda r: r["B"])


def robot_title(rows, robot):
    n = next(r["n"] for r in rows if r["robot"] == robot)
    return f"{TITLES.get(robot, robot)} ($n={n}$)"


def draw_times(ax, rows, robot, solvers):
    """Time against batch size: median line, interquartile band, open markers for incomplete batches."""
    for s in solvers:
        rs = series(rows, robot, s)
        st = SOLVER_STYLE[s]
        B = [r["B"] for r in rs]
        t = [r["total_ms"] for r in rs]
        ax.fill_between(B, [r["p25_ms"] for r in rs], [r["p75_ms"] for r in rs], color=st["color"], alpha=0.25, linewidth=0)
        ax.plot(B, t, color=st["color"], marker=st["marker"], markersize=st["ms"], zorder=3 + SOLVER_ORDER.index(s) * 0.1)
        bad = [(r["B"], r["total_ms"]) for r in rs if r["solved"] != r["B"]]
        if bad:
            ax.plot(*zip(*bad), linestyle="none", marker=st["marker"], markersize=st["ms"] + 1.2,
                    markerfacecolor="white", markeredgecolor=st["color"], markeredgewidth=0.9, zorder=5)
    sizes = sorted({r["B"] for r in rows if r["robot"] == robot})
    format_batch_axis(ax, sizes)
    format_time_axis(ax)
    return sizes


def draw_speedups(ax, rows, robot, solvers):
    """t_baseline / t_best_cuPIQP for every non-cuPIQP solver."""
    sizes = sorted({r["B"] for r in rows if r["robot"] == robot})
    best = {B: min(r["total_ms"] for s in CUPIQP for r in series(rows, robot, s) if r["B"] == B) for B in sizes}
    values = []
    for s in solvers:
        if s in CUPIQP:
            continue
        st = SOLVER_STYLE[s]
        rs = series(rows, robot, s)
        ratio = [r["total_ms"] / best[r["B"]] for r in rs]
        values += ratio
        ax.plot([r["B"] for r in rs], ratio, color=st["color"], marker=st["marker"], markersize=st["ms"], zorder=3)
    ax.axhline(1.0, color="0.15", linewidth=0.8, linestyle=(0, (4, 2)), zorder=2)
    lo, hi = min(values + [1.0]), max(values + [1.0])
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.5, hi * 1.5)
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo / 1.5 <= t <= hi * 1.5]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.fill_between([min(sizes) / 1.18, max(sizes) * 1.18], 1.0, hi * 1.5, color="#0072B2", alpha=0.045, linewidth=0, zorder=0)
    format_batch_axis(ax, sizes)
    kw = dict(xycoords=("axes fraction", "data"), textcoords="offset points", fontsize=6.5, color="0.35", style="italic")
    ax.annotate("cuPIQP faster", xy=(0.985, 1.0), xytext=(0, 2.5), ha="right", va="bottom", **kw)
    ax.annotate("baseline faster", xy=(0.985, 1.0), xytext=(0, -2.5), ha="right", va="top", **kw)


def legend_handles(rows, robots, solvers):
    info = {}
    for r in rows:
        if r["robot"] in robots:
            info.setdefault(r["solver"], r.get("info", ""))
    handles = [Line2D([], [], color=SOLVER_STYLE[s]["color"], marker=SOLVER_STYLE[s]["marker"],
                      markersize=SOLVER_STYLE[s]["ms"], label=solver_label(s, info.get(s, ""))) for s in solvers]
    return handles


def fig_single(rows, robot, out):
    solvers = solvers_of(rows, robot)
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 2.55))
    draw_times(ax, rows, robot, solvers)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Time of one batched solve [ms]")
    ax.set_title(robot_title(rows, robot))
    ax.legend(handles=legend_handles(rows, [robot], solvers), loc="lower right", handlelength=1.6, labelspacing=0.3)
    return save(fig, out, formats=FORMATS)


def scientific_time_axis(ax):
    """Log y axis with major ticks and grid lines at 1, 2, 5 of every decade, but labels only at the decades, in plain
    milliseconds (0.1, 1, 10, ...); 3..9 are unlabelled minor ticks. (Labelling 1, 2 and 5 crowded the axis of the row figures.)"""
    def label(v, _):
        if v <= 0:
            return ""
        e = np.log10(v)
        return f"{v:g}" if abs(e - round(e)) < 1e-6 else ""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=30))
    ax.yaxis.set_major_formatter(FuncFormatter(label))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=30))
    ax.yaxis.set_minor_formatter(NullFormatter())


def label_every_batch_size(ax, sizes, angle=45):
    """Label every batch size on the x axis, tilted so that the labels do not touch."""
    format_batch_axis(ax, sizes, label_every=1)
    ax.tick_params(axis="x", pad=1.5)
    for lab in ax.get_xticklabels():
        lab.set_rotation(angle)
        lab.set_ha("right")
        lab.set_rotation_mode("anchor")


def fig_row(rows, robots, out):
    """All robots in one row, spanning the two columns of an IEEE template (7.16 in)."""
    solvers = [s for s in SOLVER_ORDER if any(r["solver"] == s and r["robot"] in robots for r in rows)]
    font = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
            "legend.fontsize": 9}
    with plt.rc_context(font):
        fig, axes = plt.subplots(1, len(robots), figsize=(DOUBLE_COL, 2.15), squeeze=False)
        for k, (ax, robot) in enumerate(zip(axes[0], robots)):
            sizes = draw_times(ax, rows, robot, [s for s in solvers if series(rows, robot, s)])
            label_every_batch_size(ax, sizes)
            scientific_time_axis(ax)
            n = next(r["n"] for r in rows if r["robot"] == robot)
            ax.set_title(f"{TITLES.get(robot, robot)}\n$n={n}$", pad=3, linespacing=1.15)
            if k == 0:
                ax.set_ylabel("Time of one batched solve [ms]")
        fig.supxlabel("Batch size", fontsize=9, y=0.02)
        fig.subplots_adjust(wspace=0.36, top=0.74, bottom=0.2, left=0.07, right=0.995)
        fig.legend(handles=legend_handles(rows, robots, solvers), loc="upper center", ncol=len(solvers),
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.8)
        return save(fig, out, formats=FORMATS)


SHORT = {"cupiqp-dense": "cuPIQP", "cupiqp-sparse": "cuPIQP", "moreau": "Moreau", "qpax": "QPAX", "piqp-omp-sparse": "PIQP"}


def draw_iteration_distribution(ax, it_rows, robot, solvers):
    """Iterations of every problem at the largest batch size, one column per solver.

    A bubble is an iteration count and its area the share of the problems that needed it; a black bar is the median. The columns
    are not labelled: the solvers are identified by colour and marker, as in the legend of the figure. The batch size (the largest one) is not on the figure; state it in the caption. The y axis starts just below
    the smallest count. If a solver has a problem far above all others (one at the iteration limit), the axis is broken with a
    zigzag: the counts in between are not shown, and a short upper part holds only that maximum.
    """
    B = max(r["B"] for r in it_rows if r["robot"] == robot)
    data = {}
    for sv in solvers:
        r = next((r for r in it_rows if r["robot"] == robot and r["solver"] == sv and r["B"] == B), None)
        if r is not None and r["iters"] is not None:
            data[sv] = np.asarray(r["iters"])
    allmax = [v.max() for v in data.values()]
    cap = 3.0 * float(np.median(allmax))
    normal_top = max(m for m in allmax if m <= cap)
    lowest = min(float(v.min()) for v in data.values())
    lo = max(0.0, np.floor(lowest) - 1.0)
    hi = normal_top * 1.08 + 0.8                                     # top of the lower part
    outliers = sorted({int(v) for a_ in data.values() for v in a_ if v > hi})     # everything above is hidden by the break
    span = hi - lo
    gap = 0.22 * span if outliers else 0.0                           # height of the break
    y_out = hi + gap + 0.14 * span                                   # where the maximum is drawn
    top = (y_out + 0.14 * span) if outliers else hi
    for k, sv in enumerate(data):
        st = SOLVER_STYLE[sv]
        vals, counts = np.unique(data[sv], return_counts=True)
        share = counts / counts.sum()
        for v_, c_ in zip(vals, share):
            if v_ <= hi:
                ax.scatter([k], [v_], marker=st["marker"], s=3 + 110 * c_, color=st["color"], edgecolors="white", linewidths=0.4, zorder=3, clip_on=False)
            else:
                ax.scatter([k], [y_out], marker=st["marker"], s=14, color=st["color"], edgecolors="white", linewidths=0.4, zorder=3, clip_on=False)
        med = float(np.median(data[sv]))
        ax.plot([k - 0.4, k + 0.4], [med, med], color="k", linewidth=1.1, zorder=4, solid_capstyle="butt")
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(data) - 0.4)
    ax.set_ylim(lo, top)
    ticks = [t for t in MaxNLocator(integer=True, nbins=3).tick_values(lo, hi) if lo <= t <= hi]
    labels = [f"{int(t)}" for t in ticks]
    if outliers:
        ticks, labels = ticks + [y_out], labels + [str(outliers[-1])]
        bg = matplotlib.rcParams["axes.facecolor"]
        ax.axhspan(hi, hi + gap, facecolor=bg, edgecolor="none", zorder=2.5, clip_on=False)               # hide grid and spines in the break
        blend = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
        for x0 in (0.0, 1.0):                                                                              # zigzag on both spines
            ys = np.linspace(hi, hi + gap, 9)
            xs = x0 + np.array([0, 1, -1, 1, -1, 1, -1, 1, 0]) * 0.035
            ax.plot(xs, ys, transform=blend, color="k", linewidth=0.7, clip_on=False, zorder=5)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    if outliers and outliers[-1] >= MAX_ITER:                         # the maximum is the iteration limit: mark it in red
        ax.axhline(y_out, color="tab:red", linewidth=0.7, linestyle=(0, (3, 2)), zorder=2.6)
        ax.get_yticklabels()[-1].set_color("tab:red")
    ax.grid(axis="x", visible=False)


def fig_row_iterations(rows, it_rows, robots, out):
    """The time row of ``fig_row`` with, below it and much shorter, the iteration distribution of every solver (7.16 in wide)."""
    solvers = [s for s in SOLVER_ORDER if any(r["solver"] == s and r["robot"] in robots for r in rows)]
    font = {"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
            "legend.fontsize": 8.5}
    with plt.rc_context(font):
        fig, axes = plt.subplots(2, len(robots), figsize=(DOUBLE_COL, 2.95), squeeze=False, gridspec_kw=dict(height_ratios=[2.5, 1.2]))
        for k, robot in enumerate(robots):
            top, bot = axes[0, k], axes[1, k]
            sizes = draw_times(top, rows, robot, [s for s in solvers if series(rows, robot, s)])
            format_batch_axis(top, sizes, label_every=2)        # tick at every batch size, label at every other one, horizontal
            top.tick_params(axis="x", pad=1.5)
            scientific_time_axis(top)
            top.set_xlabel("Batch size", labelpad=0)
            n = next(r["n"] for r in rows if r["robot"] == robot)
            top.set_title(f"{TITLES.get(robot, robot)}, $n={n}$", pad=3)
            draw_iteration_distribution(bot, it_rows, robot, [s for s in solvers if any(r["solver"] == s and r["robot"] == robot for r in it_rows)])
            if k == 0:
                top.set_ylabel("Solve time [ms]")
                bot.set_ylabel("Distribution of\niterations", labelpad=2, linespacing=1.0)
        fig.subplots_adjust(wspace=0.46, hspace=0.45, top=0.88, bottom=0.03, left=0.07, right=0.995)
        handles = [h for h in legend_handles(rows, robots, solvers)]
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.01),
                   handlelength=1.5, columnspacing=1.2, fontsize=8)
        return save(fig, out, formats=FORMATS)


def fig_iterations(it_rows, robots, out):
    """Only the iteration distributions (one panel per problem set) at the largest batch size of ``it_rows``, 7.16 in wide."""
    solvers = [s for s in SOLVER_ORDER if any(r["solver"] == s for r in it_rows)]
    font = {"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 8}
    with plt.rc_context(font):
        fig, axes = plt.subplots(1, len(robots), figsize=(DOUBLE_COL, 1.75), squeeze=False)
        for k, robot in enumerate(robots):
            ax = axes[0, k]
            draw_iteration_distribution(ax, it_rows, robot, [s for s in solvers if any(r["solver"] == s and r["robot"] == robot for r in it_rows)])
            n = next(r["n"] for r in it_rows if r["robot"] == robot)
            ax.set_title(f"{TITLES.get(robot, robot)}, $n={n}$", pad=3)
            if k == 0:
                ax.set_ylabel("Distribution of\niterations", labelpad=2, linespacing=1.0)
        fig.subplots_adjust(wspace=0.34, top=0.80, bottom=0.04, left=0.07, right=0.995)
        handles = [Line2D([], [], color=SOLVER_STYLE[s]["color"], marker=SOLVER_STYLE[s]["marker"], markersize=SOLVER_STYLE[s]["ms"],
                          label=SOLVER_STYLE[s]["label"]) for s in solvers]
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.03), handlelength=1.5, columnspacing=1.2, fontsize=8)
        return save(fig, out, formats=FORMATS)


def fig_humanoids(rows, robots, out):
    solvers = [s for s in SOLVER_ORDER if any(r["solver"] == s and r["robot"] in robots for r in rows)]
    fig, axes = plt.subplots(2, len(robots), figsize=(DOUBLE_COL, 4.55), squeeze=False)
    for j, robot in enumerate(robots):
        top, bot = axes[0, j], axes[1, j]
        draw_times(top, rows, robot, solvers)
        top.set_title(robot_title(rows, robot), pad=3)
        panel_label(top, f"({'ab'[j]})", loc=(-0.02, 1.07))
        draw_speedups(bot, rows, robot, solvers)
        panel_label(bot, f"({'cd'[j]})", loc=(-0.02, 1.0))
        bot.set_xlabel("Batch size")
        if j == 0:
            top.set_ylabel("Time of one batched solve [ms]")
            bot.set_ylabel("cuPIQP speed-up\nover the baseline")
    fig.subplots_adjust(wspace=0.24, hspace=0.34, top=0.9)
    fig.legend(handles=legend_handles(rows, robots, solvers), loc="upper center", ncol=len(solvers),
               bbox_to_anchor=(0.5, 1.02), handlelength=1.6)
    return save(fig, out, formats=FORMATS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("json_paths", nargs="*", help="result JSON files of run_ik_benchmark.py (merged)")
    ap.add_argument("--iterations", nargs="+", default=None,
                    help="result JSON file(s) of run_ik_iterations.py: also draw the time + iterations figure")
    ap.add_argument("--out-dir", default=None, help="default: <first json dir>/figures")
    ap.add_argument("--formats", nargs="+", default=["pdf"], help="output formats (default: pdf only)")
    ap.add_argument("--rename", nargs="*", default=[], metavar="OLD=NEW",
                    help="rename robots in every loaded file, e.g. g1=g1_gmr to tell two data sets with the same robot apart")
    ap.add_argument("--robots", nargs="+", default=None,
                    help="draw only the row figures (time, and time + iterations) of these robots, in this order")
    ap.add_argument("--stem", default="ik_scaling", help="file name stem of the row figures (with --robots)")
    ap.add_argument("--iterations-only", default=None, metavar="OUT.pdf",
                    help="draw only the iteration distributions of the --iterations files (for --robots, default: all) to this file")
    args = ap.parse_args()
    apply_style()
    global FORMATS
    FORMATS = tuple(args.formats)
    rename = dict(item.split("=", 1) for item in args.rename)

    def load(paths):
        rows = load_rows(paths)
        for r in rows:
            r["robot"] = rename.get(r["robot"], r["robot"])
        return rows

    if args.iterations_only:
        it_rows = load(args.iterations)
        robots = args.robots or [r for r in GRID_ROBOTS if any(x["robot"] == r for x in it_rows)]
        for f in fig_iterations(it_rows, robots, args.iterations_only):
            print(f"wrote {f}")
        return
    rows = load(args.json_paths)
    it_rows = load(args.iterations) if args.iterations else None
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.json_paths[0])), "figures")
    robots = list(dict.fromkeys(r["robot"] for r in rows))
    written = []
    if args.robots:
        written += fig_row(rows, args.robots, os.path.join(out_dir, f"{args.stem}_time.pdf"))
        if it_rows:
            written += fig_row_iterations(rows, it_rows, args.robots, os.path.join(out_dir, f"{args.stem}_time_and_iterations.pdf"))
        for f in written:
            print(f"wrote {f}")
        return
    for robot in robots:
        written += fig_single(rows, robot, os.path.join(out_dir, f"ik_scaling_{robot}.pdf"))
    row = [r for r in GRID_ROBOTS if r in robots]
    if len(row) >= 2:
        written += fig_row(rows, row, os.path.join(out_dir, "ik_scaling_time.pdf"))
    if it_rows and len(row) >= 2:
        written += fig_row_iterations(rows, it_rows, row, os.path.join(out_dir, "ik_scaling_time_and_iterations.pdf"))
    hum = [r for r in HUMANOIDS if r in robots]
    if len(hum) == 2:
        written += fig_humanoids(rows, hum, os.path.join(out_dir, "ik_scaling_humanoids.pdf"))
    for f in written:
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
