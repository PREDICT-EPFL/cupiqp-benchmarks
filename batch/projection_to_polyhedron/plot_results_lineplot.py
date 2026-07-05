"""
Plot the JSON output of ``benchmark_projection.py``.

Reads a JSON file written by the benchmark and emits four PDFs alongside it:

    <json_stem>_solve_time_lineplot.pdf      solve time vs batch size
    <json_stem>_max_iter.pdf                 IPM iteration count vs batch size
    <json_stem>_throughput.pdf               log-log throughput vs batch size
    <json_stem>_solve_time_throughput.pdf    solve time + throughput, shared legend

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
# Left-to-right / legend order: the batched GPU solvers first
# (cupiqp-dense, cupiqp-sparse, qpax), then the CPU baselines
# (piqp-dense, piqp-sparse), and finally the block-diagonal "stacked" mega-QP
# solvers (cupiqp-sparse-stacked, cuclarabel, qoco-gpu).
SOLVER_NAMES = [
    "cupiqp-dense",
    "cupiqp-sparse",
    "qpax",
    "moreau-torch",
    # "qpth",  # retained in style tables for historical results
    "piqp-dense",
    "piqp-sparse",
    "cupiqp-sparse-stacked",
    "cuclarabel",
    "qoco-gpu",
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
    "cupiqp-dense":          "#1f77b4",
    "cupiqp-sparse":         "#d62728",
    "cupiqp-sparse-stacked": "#2ca02c",
    "cupiqp-multistage":     "#9467bd",   # not used in this benchmark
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
_ALPHA = 1.0
_PLOT_MARKERS = {
    "cupiqp-dense":          "o",
    "cupiqp-sparse":         "P",
    "cupiqp-sparse-stacked": "p",
    "qpax":          "s",
    "qpth":          "^",
    "moreau-torch":  "D",
    "moreau-jax":    "*",
    "cuclarabel":    "v",
    "qoco-gpu":      "<",
    "piqp-sparse":   "X",
    "piqp-dense":    "x",
}

# Solver categories -> line style. The native batched GPU solvers, the CPU
# baselines, and the block-diagonal "stacked" mega-QP solvers each get a
# distinct line style so the three groups read at a glance; individual solvers
# within a group stay distinguishable by their per-solver marker and color.
_CPU_SOLVERS = {"piqp-dense", "piqp-sparse"}
_STACKED_SOLVERS = {"cupiqp-sparse-stacked", "cuclarabel", "qoco-gpu"}

# Line style + marker per category: native batched (solid, circle), CPU
# (dashed, square), stacked mega-QP (dash-dot, triangle). Every solver in a
# group shares its group's line style and marker; individual solvers within a
# group stay distinguishable by color.
_LINESTYLES = {
    "native": "-",
    "cpu": "-.",
    "stacked": "--",
}
_MARKERS = {
    "native": "^",
    "cpu": "d",
    "stacked": "X",
}


def _category_for(name: str) -> str:
    if name in _CPU_SOLVERS:
        return "cpu"
    if name in _STACKED_SOLVERS:
        return "stacked"
    return "native"


def _linestyle_for(name: str) -> str:
    """Line style for a solver's series, chosen by its category."""
    return _LINESTYLES[_category_for(name)]


def _marker_for(name: str) -> str:
    """Marker for a solver's series, chosen by its category."""
    return _MARKERS[_category_for(name)]


# Legend text: internal solver key -> reader-facing label.
_DISPLAY_LABELS = {
    "cupiqp-sparse-stacked": "cupiqp-sparse (stacked)",
    "cuclarabel": "cuclarabel (stacked)",
    "qoco-gpu": "qoco-gpu (stacked)",
}


def _label_for(name: str) -> str:
    return _DISPLAY_LABELS.get(name, name)


def plot_results(results, batch_sizes, params, out_dir: Path, prefix: str,
                 show: bool = True):
    """Render four figures next to ``out_dir``.

    1. ``{prefix}_solve_time_lineplot.pdf`` -- solve time vs batch size.
    2. ``{prefix}_max_iter.pdf`` -- IPM iteration count vs batch size.
    3. ``{prefix}_throughput.pdf`` -- log-log throughput vs batch size.
    4. ``{prefix}_solve_time_throughput.pdf`` -- solve time (left) and
       throughput (right) side by side, sharing one legend.

    Each solver is drawn as a marker+line series. The line style and marker
    encode the solver category (native batched GPU, CPU, or stacked mega-QP) so
    the three groups read at a glance, while the per-solver color keeps
    individual solvers distinguishable.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 16,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "legend.fontsize": 14,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    })

    out_dir.mkdir(parents=True, exist_ok=True)

    # Solvers ordered by SOLVER_NAMES (so legend order is stable regardless of
    # JSON insertion order from --load), then any extras in ``results`` that
    # SOLVER_NAMES doesn't mention (e.g. an opt-in --solvers entry).
    # Solvers that produced no usable data anywhere are dropped.
    _ordered_keys = list(SOLVER_NAMES) + [k for k in results if k not in SOLVER_NAMES]
    active_solvers = [
        name for name in _ordered_keys
        if name in results
        and not np.all(np.isnan(np.array(results[name]["solve_median"])))
    ]
    n_groups = len(batch_sizes)

    # Assign colors straight from matplotlib's default cycle, in plot order,
    # over only the solvers actually plotted -- a solver that is not plotted
    # consumes no color slot. Matches plot_results.py so the two share a
    # color profile.
    _default_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    _color_map = {
        name: _default_cycle[i % len(_default_cycle)]
        for i, name in enumerate(active_solvers)
    }

    def _apply_batch_xaxis(ax):
        # Log x-axis with one major tick per benchmarked batch size and no
        # minor-tick clutter, so the categorical batch sizes read cleanly.
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(list(batch_sizes)))
        ax.xaxis.set_major_formatter(FixedFormatter([str(B) for B in batch_sizes]))
        ax.xaxis.set_minor_locator(NullLocator())

    # Width scales with the number of batch-size groups so the x-axis stays
    # legible; capped to keep the figure printable. The legend now lives inside
    # the axes (top-left), so no extra right-margin budget is needed.
    fig_w = max(6.0, min(12.0, 1.2 * n_groups + 2.0))

    # Shared marker+line styling. The line style and marker are chosen per
    # category by _linestyle_for / _marker_for; the color is per-solver. White
    # marker edges keep overlapping markers legible.
    _line_kw = dict(linewidth=1.6, markersize=8, alpha=_ALPHA,
                    markeredgecolor="white", markeredgewidth=0.6)
    _err_kw = dict(capsize=2, elinewidth=0.8, ecolor="#444444")

    def _inside_legend(ax):
        # Two-row legend in the top-left corner, inside the axes, with an
        # opaque white background -- matches plot_results.py. Extra y-headroom
        # keeps it clear of the tallest series (a large factor on the log axes,
        # a smaller one on the linear iter axis).
        _lo, _hi = ax.get_ylim()
        ax.set_ylim(_lo, _hi * (8.0 if ax.get_yscale() == "log" else 1.8))
        _ncol = max(1, (len(active_solvers) + 1) // 2)
        _leg = ax.legend(
            loc="upper left",
            ncol=_ncol,
            frameon=True,
            fontsize=14,
            columnspacing=1.0,
            handletextpad=0.4,
            borderaxespad=0.3,
        )
        _leg.get_frame().set_facecolor("white")
        _leg.get_frame().set_edgecolor("none")
        _leg.get_frame().set_alpha(1.0)

    def _draw_solve_time(ax, **line_kw):
        # Solve time vs batch size, one marker+line series per solver. Sets up
        # the axis (scale, ticks, labels, grid, spines) but draws no legend --
        # the caller owns legend placement. Extra kwargs override _line_kw (e.g.
        # a thinner linewidth for the crowded combined figure).
        _lkw = {**_line_kw, **line_kw}
        for name in active_solvers:
            median = np.array(results[name]["solve_median"], dtype=np.float64)
            stderr = np.array(results[name]["solve_stderr"], dtype=np.float64)
            # NaN points are simply skipped by matplotlib; force any negative
            # stderr (shouldn't happen, but guard) to zero so it doesn't extend
            # a downward error bar past zero on the log scale.
            ax.errorbar(
                batch_sizes, median,
                yerr=np.where(np.isfinite(stderr), np.abs(stderr), 0.0),
                color=_color_map.get(name, "k"),
                marker=_marker_for(name),
                linestyle=_linestyle_for(name),
                label=_label_for(name),
                **_err_kw,
                **_lkw,
            )
        _apply_batch_xaxis(ax)
        ax.set_xlabel(r"Batch size $B$")
        ax.set_ylabel(r"Solve time (ms)")
        ax.set_yscale("log")
        ax.grid(True, axis="both", which="major", alpha=0.5)
        ax.grid(True, axis="both", which="minor", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    def _draw_throughput(ax, **line_kw):
        # Throughput vs batch size (log-log), one marker+line series per solver.
        # Same axis setup contract as _draw_solve_time: no legend drawn here.
        # Extra kwargs override _line_kw (e.g. a thinner linewidth).
        _lkw = {**_line_kw, **line_kw}
        for name in active_solvers:
            tp = np.array(results[name]["throughput"], dtype=np.float64)
            tp_se = np.array(results[name]["throughput_stderr"], dtype=np.float64)
            if np.all(np.isnan(tp)):
                continue
            ax.errorbar(
                batch_sizes, tp,
                yerr=np.where(np.isfinite(tp_se), np.abs(tp_se), 0.0),
                color=_color_map.get(name, "k"),
                marker=_marker_for(name),
                linestyle=_linestyle_for(name),
                label=_label_for(name),
                **_err_kw,
                **_lkw,
            )
        _apply_batch_xaxis(ax)
        ax.set_xlabel(r"Batch size $B$")
        ax.set_ylabel(r"Throughput (QPs/s)")
        ax.set_yscale("log")
        ax.grid(True, axis="both", which="major", alpha=0.5)
        ax.grid(True, axis="both", which="minor", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    # ---- Figure 1: solve time ----------------------------------------
    fig1, ax_time = plt.subplots(figsize=(fig_w, 4.5))
    _draw_solve_time(ax_time)
    _inside_legend(ax_time)
    fig1.tight_layout()
    out_pdf_t = out_dir / f"{prefix}_solve_time_lineplot.pdf"
    fig1.savefig(out_pdf_t, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_t}")

    # ---- Figure 2: max IPM iteration count ---------------------------
    # Single linear y-axis (no break). Solvers that don't expose per-problem
    # iter info (e.g. qpth) report n_iter_max == -1 across all batch sizes and
    # simply produce no line here (they still appear in the solve-time legend).
    fig_it, ax_iter = plt.subplots(figsize=(fig_w, 4.5))
    for name in active_solvers:
        iters = np.array(
            results[name].get("n_iter_max", [-1] * n_groups),
            dtype=np.float64,
        )
        # Replace -1 ("no info") with NaN so matplotlib silently skips that
        # individual point within the series.
        iters_plot = np.where(iters >= 0, iters, np.nan)
        if np.all(np.isnan(iters_plot)):
            continue                          # solver never exposes iter info
        ax_iter.plot(
            batch_sizes, iters_plot,
            color=_color_map.get(name, "k"),
            marker=_marker_for(name),
            linestyle=_linestyle_for(name),
            label=_label_for(name),
            **_line_kw,
        )
    _apply_batch_xaxis(ax_iter)
    ax_iter.set_xlabel(r"Batch size $B$")
    ax_iter.set_ylabel(r"Max iterations")
    ax_iter.set_ylim(bottom=0)
    ax_iter.grid(True, axis="both", which="major", alpha=0.5)
    ax_iter.set_axisbelow(True)
    ax_iter.spines["right"].set_visible(False)
    ax_iter.spines["top"].set_visible(False)
    _inside_legend(ax_iter)
    fig_it.tight_layout()
    out_pdf_it = out_dir / f"{prefix}_max_iter.pdf"
    fig_it.savefig(out_pdf_it, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_it}")

    # ---- Figure 3: throughput line plot ------------------------------
    fig2, ax2 = plt.subplots(figsize=(fig_w, 4.5))
    _draw_throughput(ax2)
    _inside_legend(ax2)
    fig2.tight_layout()
    out_pdf_tp = out_dir / f"{prefix}_throughput.pdf"
    fig2.savefig(out_pdf_tp, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_tp}")

    # ---- Figure 4: solve time (left) + throughput (right), shared legend --
    # Two log-y views side by side with one shared legend on top. Panels are
    # kept tight (roughly square) so the pair doesn't sprawl horizontally.
    fig_c, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.5))
    # Thinner lines + smaller markers here: two panels' worth of series in one
    # figure reads crowded at the standalone linewidth.
    _combo_kw = dict(linewidth=1.0, markersize=8)
    _draw_solve_time(axL, **_combo_kw)
    _draw_throughput(axR, **_combo_kw)
    # One legend for both panels: the left panel carries every active solver,
    # so its handles are authoritative. Two rows, centered above the panels.
    handles, labels = axL.get_legend_handles_labels()
    _ncol = max(1, (len(labels) + 1) // 2)
    # Reserve top space for the shared legend, then anchor it there.
    fig_c.tight_layout(rect=[0, 0, 1, 0.86])
    fig_c.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=_ncol,
        frameon=False,
        fontsize=14,
        columnspacing=1.4,
        handletextpad=0.4,
    )
    out_pdf_c = out_dir / f"{prefix}_solve_time_throughput.pdf"
    fig_c.savefig(out_pdf_c, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_c}")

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
