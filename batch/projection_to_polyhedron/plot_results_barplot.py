"""
Plot the JSON output of ``benchmark_projection.py``.

Reads a JSON file written by the benchmark and emits two PDFs alongside it:

    <json_stem>_solve_time.pdf    grouped bars: solve time + IPM iter count
    <json_stem>_throughput.pdf    log-log throughput vs batch size

Usage:
    python plot_results.py results/benchmark_projection.json
    python plot_results.py results/cfg01_n5_l25_B16-2048.json --no-show
"""
import argparse
import json
from pathlib import Path

import numpy as np


# Canonical solver order for left-to-right bar arrangement. Kept in sync
# with SOLVER_NAMES in benchmark_projection.py -- duplicated here so this
# plotter doesn't pull in torch/jax/cupy through the solver wrappers.
SOLVER_NAMES = [
    "cupiqp-dense",
    "cupiqp-sparse",
    "qpax",
    "moreau-torch",
    # "qpth",  # retained in style tables for historical results
    "piqp-sparse",
    "piqp-dense",
]

# _PLOT_COLORS = {
#     "cupiqp-dense":      "#1f77b4",
#     "cupiqp-sparse":     "#d62728",
#     "cupiqp-multistage": "#9467bd",   # not used in this benchmark
#     "qpax":              "#ff7f0e",
#     "qpth":              "#2ca02c",
#     "moreau-torch":      "#9467bd",
#     "moreau-jax":        "#8c564b",
# }

_PLOT_COLORS = {
    "cupiqp-dense":      "#1f77b4",
    "cupiqp-sparse":     "#d62728",
    "cupiqp-multistage": "#9467bd",   # not used in this benchmark
    "qpax":              "chocolate",
    "qpth":              "olive",
    "moreau-torch":      "steelblue",
    "moreau-jax":        "dimgray",
    # Block-diagonal mega-QP baselines (match the single-scale plot palette).
    "cuclarabel":        "#ff7f0e",   # orange
    "qoco-gpu":          "#bcbd22",   # olive
    # PIQP shares cuPIQP's dense=blue / sparse=red convention, but lighter
    # shades so it stays visually distinct from the cuPIQP bars.
    "piqp-sparse":       "#fb6a4a",   # lighter red (cf. cuPIQP-sparse #d62728)
    "piqp-dense":        "#56b4e9",   # lighter blue (cf. cuPIQP-dense #1f77b4)
}

# Single transparency knob for all bars (regular and hatched "unknown" bars).
# Slightly transparent reads less harsh than fully opaque solid blocks.
_ALPHA = 0.8
_PLOT_MARKERS = {
    "cupiqp-dense":  "o",
    "cupiqp-sparse": "P",
    "qpax":          "s",
    "qpth":          "^",
    "moreau-torch":  "D",
    "moreau-jax":    "*",
    "cuclarabel":    "v",
    "qoco-gpu":      "<",
    "piqp-sparse":   "X",
    "piqp-dense":    "x",
}


def plot_results(results, batch_sizes, params, out_dir: Path, prefix: str,
                 show: bool = True):
    """Render two figures next to ``out_dir``.

    1. ``{prefix}_solve_time.pdf`` -- grouped bar chart of solve time plus a
       second subplot with IPM iteration counts (broken y-axis when an
       outlier solver triples the normal range).
    2. ``{prefix}_throughput.pdf`` -- log-log throughput vs batch size.
    """
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    # Backward-compat: older JSON results may have:
    #   * the obsolete key "n_facets" (renamed to "n_inequalities" mid-development)
    #   * no ill-cond fields at all
    n_ineq = params.get("n_inequalities", params.get("n_facets"))
    kappa = float(params.get("condition_number", 1.0))
    F = float(params.get("redundancy_frac", 0.0))
    extra = ""
    if kappa != 1.0:
        extra += rf", $\kappa\!=\!{kappa:g}$"
    if F > 0.0:
        extra += rf", $F\!=\!{F:g}$"
    title = (
        rf"Per-batch Polytope Projection: $n\!=\!{params['n']}$, "
        rf"$\ell\!=\!{n_ineq}$ inequalities, "
        rf"$\epsilon\!=\!10^{{{int(np.log10(params['tol']))}}}$"
        + extra
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Figure 1: stacked solve-time + iter-count grouped bar charts ----
    # Solvers ordered by SOLVER_NAMES (so bar order is stable regardless of
    # JSON insertion order from --load), then any extras in ``results`` that
    # SOLVER_NAMES doesn't mention (e.g. an opt-in --solvers entry).
    # Solvers that produced no usable data anywhere are dropped.
    _ordered_keys = list(SOLVER_NAMES) + [k for k in results if k not in SOLVER_NAMES]
    active_solvers = [
        name for name in _ordered_keys
        if name in results
        and not np.all(np.isnan(np.array(results[name]["solve_median"])))
    ]
    n_solvers = max(len(active_solvers), 1)
    n_groups = len(batch_sizes)
    bar_width = 0.8 / n_solvers              # leave 0.2 inter-group gap
    group_centers = np.arange(n_groups, dtype=np.float64)

    # Decide whether the iter subplot needs a broken y-axis. Triggered when
    # at least one bar would exceed a "normal IPM" range (~30 iters): putting
    # a 200-iter outlier on the same axis as 9-12 iter bars makes the small
    # bars unreadable. The break shows two stacked y-ranges separated by a
    # tiny gap with diagonal markers.
    NORMAL_ITER_CAP = 20                       # top of the lower range
    BREAK_THRESHOLD = 30                       # only break if any bar > this
    all_iters = []
    for name in active_solvers:
        v = np.array(results[name].get("n_iter_max", []), dtype=np.float64)
        v = v[v >= 0]
        if v.size:
            all_iters.append(v)
    iter_max = float(np.concatenate(all_iters).max()) if all_iters else 0.0
    iter_break = iter_max > BREAK_THRESHOLD

    # Compute the visible top of the iter visualization up-front so the
    # "unknown iter" bars (drawn for solvers whose n_iter_max is always -1,
    # e.g. qpth) can reach exactly to the very top of the iter region.
    if iter_break:
        hi_top = 50.0 * (int(iter_max // 50) + 1)             # next multiple of 50
        outliers = np.concatenate(all_iters)
        outliers = outliers[outliers > NORMAL_ITER_CAP]
        outlier_min = float(outliers.min())
        outlier_max = float(outliers.max())
        pad = max(50.0, 0.5 * (outlier_max - outlier_min))
        hi_bottom = 50.0 * np.floor((outlier_min - pad) / 50.0)
        if hi_bottom <= NORMAL_ITER_CAP:
            hi_bottom = NORMAL_ITER_CAP + 20.0
        unknown_top = hi_top                                  # full vertical reach
    else:
        hi_top = hi_bottom = None
        unknown_top = float(NORMAL_ITER_CAP)                  # full reach in the single subplot

    # Width scales with the number of batch-size groups so bar groups stay
    # legible; capped to keep the figure printable. The +2.2 trailing budget
    # is for the legend, which now lives outside the chart on the right.
    fig_w = max(6.0, min(12.0, 1.2 * n_groups + 2.0)) + 2.2

    # When the broken iter axis is active we add a third row in the
    # gridspec; the two iter sub-rows together still take roughly the same
    # vertical real estate as the previous single-row iter subplot.
    if iter_break:
        height_ratios = [1.4, 0.40, 0.60]
    else:
        height_ratios = [1.4, 1.0]
    fig_h = 6.5 + (0.4 if iter_break else 0.0)

    fig1 = plt.figure(figsize=(fig_w, fig_h))
    # Outer gridspec: row 0 is the solve-time subplot, row 1 is a sub-grid
    # holding the (optionally broken) iter subplot. Generous outer hspace
    # between the two big rows so the iter-count title doesn't crowd the
    # solve-time x-axis when it's hidden.
    if iter_break:
        outer = fig1.add_gridspec(
            2, 1, height_ratios=[height_ratios[0], height_ratios[1] + height_ratios[2]],
            hspace=0.30,
        )
        ax_time = fig1.add_subplot(outer[0])
        # Inner sub-grid for the broken iter axes. ``hspace`` controls the
        # visible gap at the y-axis break -- big enough that the lower-axis
        # top-tick label and the upper-axis bottom-tick label aren't crowded.
        inner = outer[1].subgridspec(
            2, 1,
            height_ratios=[height_ratios[1], height_ratios[2]],
            hspace=0.20,
        )
        ax_iter_hi = fig1.add_subplot(inner[0], sharex=ax_time)
        ax_iter_lo = fig1.add_subplot(inner[1], sharex=ax_iter_hi)
        iter_axes = (ax_iter_hi, ax_iter_lo)
        ax_iter_xlabel = ax_iter_lo
    else:
        outer = fig1.add_gridspec(
            2, 1, height_ratios=height_ratios, hspace=0.30,
        )
        ax_time = fig1.add_subplot(outer[0])
        ax_iter_lo = fig1.add_subplot(outer[1], sharex=ax_time)
        iter_axes = (ax_iter_lo,)
        ax_iter_xlabel = ax_iter_lo
    # Show batch-size x-tick labels on the solve-time subplot too (in
    # addition to the bottom iter axis), so each subplot is self-contained.
    ax_time.set_xticks(group_centers)
    ax_time.set_xticklabels([str(B) for B in batch_sizes])
    ax_time.tick_params(labelbottom=True)
    fig1.suptitle(title, fontsize=13)

    # Shared bar styling: soft white separators between bars in a group +
    # slight transparency. Reads less harsh than the previous solid-black-edge
    # bars and stays readable when overlapping the gridlines.
    _bar_kw = dict(edgecolor="white", linewidth=0.6, alpha=_ALPHA)
    _err_kw = dict(capsize=2, lw=0.8, ecolor="#444444")

    # ---- top subplot: solve time -------------------------------------
    for i, name in enumerate(active_solvers):
        median = np.array(results[name]["solve_median"], dtype=np.float64)
        stderr = np.array(results[name]["solve_stderr"], dtype=np.float64)
        offset = (i - (n_solvers - 1) / 2.0) * bar_width
        positions = group_centers + offset
        # NaN bars are simply omitted by matplotlib; force any negative
        # stderr (shouldn't happen, but guard) to zero so it doesn't extend
        # a downward error bar past zero on the log scale.
        ax_time.bar(
            positions, median, bar_width,
            yerr=np.where(np.isfinite(stderr), np.abs(stderr), 0.0),
            color=_PLOT_COLORS.get(name, "k"),
            label=name,
            error_kw=_err_kw,
            **_bar_kw,
        )
    ax_time.set_ylabel(r"Solve time (ms)")
    ax_time.set_title(r"Solve Time")
    ax_time.set_yscale("log")
    # Legend lives outside the chart, anchored to the upper-left of the
    # right margin. Single column, frameless = clean look.
    ax_time.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=10,
    )
    ax_time.grid(True, axis="y", which="major", alpha=0.5)
    ax_time.grid(True, axis="y", which="minor", alpha=0.2)
    ax_time.set_axisbelow(True)

    # ---- iter subplot(s): max iteration count -----------------------
    # Solvers that don't expose per-problem iter info (e.g. qpth) report
    # n_iter_max == -1 across all batch sizes; we keep their slot in each
    # group (so the other bars don't reflow) but draw nothing. We draw the
    # same bars on every iter axis -- ylim clipping does the visual work.
    for i, name in enumerate(active_solvers):
        iters = np.array(
            results[name].get("n_iter_max", [-1] * n_groups),
            dtype=np.float64,
        )
        # Replace -1 ("no info") with NaN so matplotlib silently skips that
        # individual bar within the series.
        iters_plot = np.where(iters >= 0, iters, np.nan)
        if np.all(np.isnan(iters_plot)):
            continue                          # solver never exposes iter info
        offset = (i - (n_solvers - 1) / 2.0) * bar_width
        positions = group_centers + offset
        for ax in iter_axes:
            ax.bar(
                positions, iters_plot, bar_width,
                color=_PLOT_COLORS.get(name, "k"),
                label=name,
                **_bar_kw,
            )

    # ---- "unknown iter" bars: solvers whose n_iter_max is always -1 ----
    # (e.g. qpth: its API doesn't expose per-problem iter count.) Drawn as a
    # normal solid bar reaching the top of the iter visualization, with
    # diagonal hatching as the only visual marker that the value is unknown
    # rather than actually that high. No legend label -- the solver already
    # appears in the solve-time legend.
    for i, name in enumerate(active_solvers):
        iters = np.array(
            results[name].get("n_iter_max", [-1] * n_groups),
            dtype=np.float64,
        )
        if not (iters < 0).all():
            continue                          # only fully-unknown solvers
        offset = (i - (n_solvers - 1) / 2.0) * bar_width
        positions = group_centers + offset
        heights = np.full(n_groups, unknown_top, dtype=np.float64)
        for ax in iter_axes:
            ax.bar(
                positions, heights, bar_width,
                color=_PLOT_COLORS.get(name, "k"),
                hatch="///",
                **_bar_kw,
            )

    # Bottom subplot owns the x ticks/label.
    ax_iter_xlabel.set_xticks(group_centers)
    ax_iter_xlabel.set_xticklabels([str(B) for B in batch_sizes])
    ax_iter_xlabel.set_xlabel(r"Batch size $B$")

    # Set y-limits + grid + title.
    ax_iter_lo.set_ylim(0, NORMAL_ITER_CAP)
    ax_iter_lo.set_ylabel(r"Max iterations")
    ax_iter_lo.grid(True, axis="y", which="major", alpha=0.5)
    ax_iter_lo.set_axisbelow(True)

    if iter_break:
        # ``hi_top`` and ``hi_bottom`` were computed up-front so the
        # "unknown iter" bars could use them; here we just apply them.
        ax_iter_hi.set_ylim(hi_bottom, hi_top)
        ax_iter_hi.set_title(r"IPM Iteration Count")
        ax_iter_hi.grid(True, axis="y", which="major", alpha=0.5)
        ax_iter_hi.set_axisbelow(True)
        # Hide the seam between the two iter axes (no x ticks/labels in
        # between, and break-marker diagonals at the join).
        ax_iter_hi.spines["bottom"].set_visible(False)
        ax_iter_lo.spines["top"].set_visible(False)
        ax_iter_hi.tick_params(labelbottom=False, bottom=False)
        # Diagonal break markers only on the left edge (the right edge has
        # no spine after we hid top/right, so right-edge markers floated in
        # space). 0.012 = ~1.2% of axis size.
        d = 0.012
        kwargs = dict(transform=ax_iter_hi.transAxes, color="#444",
                      lw=1.0, clip_on=False)
        ax_iter_hi.plot((-d, +d), (-d, +d), **kwargs)
        kwargs.update(transform=ax_iter_lo.transAxes)
        ax_iter_lo.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    else:
        ax_iter_lo.set_title(r"IPM Iteration Count")

    # Drop the boxy top + right spines for a cleaner look. The seam between
    # ax_iter_hi.bottom and ax_iter_lo.top has already been hidden above; here
    # we additionally hide ax_iter_hi.top (the line that was visible across
    # the very top of the iter region) and ax_iter_lo.top in the non-broken
    # case.
    for _ax in (ax_time, *iter_axes):
        _ax.spines["right"].set_visible(False)
        _ax.spines["top"].set_visible(False)
    if not iter_break:
        ax_iter_lo.spines["top"].set_visible(False)

    # Right margin in [0, ~0.83] leaves room for the outside legend; top
    # margin 0.97 keeps the suptitle from clipping.
    plt.tight_layout(rect=[0, 0, 0.83, 0.97])
    out_pdf_t = out_dir / f"{prefix}_solve_time.pdf"
    fig1.savefig(out_pdf_t, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_t}")

    # ---- Figure 2: throughput line plot (unchanged style) -------------
    fig2, ax2 = plt.subplots(figsize=(6.0, 4.0))
    fig2.suptitle(title, fontsize=13)

    B = np.array(batch_sizes)
    for name in results:
        tp = np.array(results[name]["throughput"])
        tp_se = np.array(results[name]["throughput_stderr"])
        if np.all(np.isnan(tp)):
            continue
        ax2.errorbar(
            B, tp, yerr=tp_se,
            color=_PLOT_COLORS.get(name, "k"),
            marker=_PLOT_MARKERS.get(name, "o"),
            linewidth=1.5, markersize=5, capsize=2, label=name,
        )
    ax2.set_xlabel(r"Batch size $B$")
    ax2.set_ylabel(r"Throughput (projections/s)")
    ax2.set_title(r"Solve Throughput")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.legend(framealpha=0.9)
    ax2.grid(True, which="major", alpha=0.5)
    ax2.grid(True, which="minor", alpha=0.2)

    plt.tight_layout()
    out_pdf_tp = out_dir / f"{prefix}_throughput.pdf"
    fig2.savefig(out_pdf_tp, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_tp}")

    if show:
        plt.show()


def load_json(path: Path):
    payload = json.loads(path.read_text())
    return payload["results"], payload["batch_sizes"], payload["params"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_path", type=Path,
                   help="Path to a JSON file written by benchmark_projection.py.")
    p.add_argument("--no-show", action="store_true",
                   help="Skip plt.show() (useful for headless / scripted runs).")
    args = p.parse_args()

    results, batch_sizes, params = load_json(args.json_path)
    plot_results(
        results, batch_sizes, params,
        out_dir=args.json_path.parent,
        prefix=args.json_path.stem,
        show=not args.no_show,
    )
