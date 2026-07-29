"""
Plot the JSON output of ``benchmark_projection.py``.

Reads a JSON file written by the benchmark and emits ONE PDF alongside it:

    <json_stem>_solve_time_throughput.pdf    solve time + throughput, shared legend

With ``--no-stacked`` the block-diagonal "stacked" mega-QP reference solvers
are left out entirely and the figure is written to

    <json_stem>_solve_time_throughput_no_stacked.pdf

so both variants can coexist next to the JSON.

Usage:
    python plot_results_lineplot.py results/benchmark_projection.json
    python plot_results_lineplot.py results/cfg01_n5_l25_B16-2048.json --no-show
    python plot_results_lineplot.py results/cfg01_n5_l25_B16-2048.json --no-stacked
"""
import argparse
import json
from pathlib import Path

import numpy as np

from solver_colors import solver_label as _label_for


# Canonical solver order for left-to-right bar arrangement. Kept in sync
# with SOLVER_NAMES in benchmark_projection.py -- duplicated here so this
# plotter doesn't pull in torch/jax/cupy through the solver wrappers.
# Left-to-right / legend order: the batched GPU solvers first
# (cupiqp-dense, cupiqp-sparse, qpax), then the CPU baselines
# (piqp-dense, piqp-sparse), and finally the block-diagonal "stacked" mega-QP
# solvers (cupiqp-sparse-stacked, cuclarabel, qoco-gpu, moreau-stacked).
SOLVER_NAMES = [
    "cupiqp-dense",
    "cupiqp-sparse",
    "qpax",
    "moreau",
    "moreau-cudss",
    "moreau-qdldl",
    # "qpth",  # retained in style tables for historical results
    "piqp-dense",
    "piqp-sparse",
    "cupiqp-sparse-stacked",
    "cuclarabel",
    "qoco-gpu",
    "moreau-stacked",
]

# _PLOT_COLORS = {
#     "cupiqp-dense":      "#1f77b4",
#     "cupiqp-sparse":     "#d62728",
#     "cupiqp-multistage": "#9467bd",   # not used in this benchmark
#     "qpax":              "#ff7f0e",
#     "qpth":              "#2ca02c",
#     "moreau":      "#9467bd",
# }

_PLOT_COLORS = {
    "cupiqp-dense":          "#1f77b4",
    "cupiqp-sparse":         "#d62728",
    "cupiqp-sparse-stacked": "#2ca02c",
    "cupiqp-multistage":     "#9467bd",   # not used in this benchmark
    "qpax":              "chocolate",
    "qpth":              "olive",
    "moreau":      "steelblue",
    "moreau-cudss": "steelblue",
    "moreau-qdldl": "#000000",
    # Block-diagonal mega-QP baselines (match the single-scale plot palette).
    "cuclarabel":        "#ff7f0e",   # orange
    "qoco-gpu":          "#bcbd22",   # olive
    "moreau-stacked": "slategray",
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
    "moreau":  "D",
    "moreau-cudss": "D",
    "moreau-qdldl": "d",
    "cuclarabel":    "v",
    "qoco-gpu":      "<",
    "moreau-stacked": "d",
    "piqp-sparse":   "X",
    "piqp-dense":    "x",
}

# Solver categories -> line style. The native batched GPU solvers, the CPU
# baselines, and the block-diagonal "stacked" mega-QP solvers each get a
# distinct line style so the three groups read at a glance; individual solvers
# within a group stay distinguishable by their per-solver marker and color.
_CPU_SOLVERS = {"piqp-dense", "piqp-sparse", "moreau-qdldl"}
_STACKED_SOLVERS = {"cupiqp-sparse-stacked", "cuclarabel", "qoco-gpu",
                    "moreau-stacked"}

# Line style + marker per category: native batched (solid, circle), CPU
# (dashed, square), stacked mega-QP (dash-dot, triangle). Every solver in a
# group shares its group's line style and marker; individual solvers within a
# group stay distinguishable by color.
# Solvers present in the JSON but NOT drawn: qoco-gpu behaves like
# cuclarabel (both stacked mega-QP conic solvers) and piqp-dense adds
# nothing over piqp-sparse; both only clutter the figures.
_HIDDEN_SOLVERS = {"qoco-gpu", "piqp-dense"}

# Line-width hierarchy: the cuPIQP headline solvers keep the full width,
# every other solver is thinner, and the stacked reference curves (gray,
# dashed) are thinnest -- so visual weight ranks cuPIQP > others > stacked.
def _linewidth_for(name: str) -> float:
    if name in ("cupiqp-dense", "cupiqp-sparse"):
        return 1.6
    if _category_for(name) == "stacked":
        return 1.0
    return 1.2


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
    """Line style for a solver's series: per-name override for the dotted
    GPU pair, otherwise chosen by its category."""
    return _LINESTYLE_OVERRIDES.get(name, _LINESTYLES[_category_for(name)])


# The cuPIQP pair shares ONE marker: they are told apart by color alone
# (dense tab-blue, sparse red), which keeps the headline family visually
# compact.
_MARKER_OVERRIDES = {
    "cupiqp-dense": "o",
    "cupiqp-sparse": "o",
}

# No per-name line-style overrides: every native batched GPU solver (cuPIQP
# family, qpax, moreau-cudss) draws with its category's solid line; stacked
# stays dashed and CPU dash-dot. Solvers are told apart by color and marker.
_LINESTYLE_OVERRIDES = {}


def _marker_for(name: str) -> str:
    """Marker for a solver's series: per-name override for the cuPIQP
    family, otherwise chosen by its category."""
    return _MARKER_OVERRIDES.get(name, _MARKERS[_category_for(name)])


# Legend text comes from solver_colors.solver_label (imported above as
# _label_for): shared across every figure of this benchmark, solver names
# set in \textsc small caps.


def plot_results(results, batch_sizes, params, out_dir: Path, prefix: str,
                 show: bool = True, legend: bool = True,
                 exclude_stacked: bool = False):
    """Render ONE figure next to ``out_dir``:

    ``{prefix}_solve_time_throughput.pdf`` -- solve time (left, log y) and
    throughput (right, log y) side by side, sharing one legend above the
    panels. With ``exclude_stacked=True`` the stacked mega-QP reference
    solvers are dropped and the file gets a ``_no_stacked`` suffix instead.

    Iteration counts are NOT drawn here anymore: the per-config
    ``<tag>_iteration_panels.pdf`` (plot_iteration_panels.py) covers them
    with distributions and the native-vs-stacked comparison.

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
        # Journal-size fonts: the figure fills the full line width of a
        # one-column paper, so labels/ticks/legend match the panel figures
        # (19/17/16pt).
        "font.size": 19,
        "axes.labelsize": 19,
        "axes.titlesize": 19,
        "legend.fontsize": 17,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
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
        and name not in _HIDDEN_SOLVERS
        and not (exclude_stacked and _category_for(name) == "stacked")
        and not np.all(np.isnan(np.array(results[name]["solve_median"])))
    ]
    n_groups = len(batch_sizes)

    # Assign colors straight from matplotlib's default cycle, in plot order,
    # over only the solvers actually plotted -- a solver that is not plotted
    # consumes no color slot. Matches plot_results_barplot.py so the two share a
    # color profile.
    _default_cycle = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    # >10 active solvers would wrap the 10-color cycle onto cupiqp-dense's
    # blue; extend with distinct extras (same list as plot_results_barplot.py and the
    # iteration figures, so all figures share one color profile).
    _default_cycle += ["#8c6d31", "#393b79", "#637939", "#843c39"]
    _color_map = {
        name: _default_cycle[i % len(_default_cycle)]
        for i, name in enumerate(active_solvers)
    }
    # Same explicit overrides as the other plotters.
    # Semantic color groups (consistent across every figure):
    #   highlights-> the cuPIQP family: sparse red, dense tab-blue -- two
    #                distinct colors, same marker, told apart by hue
    #   greens    -> non-cuPIQP GPU solvers (qpax bright, moreau-cudss
    #                dark), drawn DOTTED so they never read as cuPIQP
    #   blues     -> single-core CPU solvers (moreau-qdldl muted gray-blue
    #                so it recedes, piqp-sparse light steel)
    #   grays     -> stacked reference formulations (dark -> light)
    _color_map.update({k: v for k, v in {
        "cupiqp-dense":   "#1f77b4",
        "cupiqp-sparse":  "#e31a1c",
        "qpax":           "#4daf4a",
        "moreau-cudss":   "#1b7837",
        "moreau-qdldl":   "#7d99b8",
        "piqp-sparse":    "#6baed6",
    }.items() if k in _color_map})
    # Stacked-formulation solvers recede into grays (dark -> light).
    _color_map.update({k: v for k, v in {
        "cupiqp-sparse-stacked": "#3b3b3b",
        "cuclarabel":            "#6e6e6e",
        "qoco-gpu":              "#9c9c9c",
        "moreau-stacked":        "#a8a8a8",
    }.items() if k in _color_map})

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
        # Three-row legend in the top-left corner, inside the axes, with an
        # opaque white background -- matches plot_results_barplot.py. Extra y-headroom
        # keeps it clear of the tallest series (a large factor on the log axes,
        # a smaller one on the linear iter axis).
        _lo, _hi = ax.get_ylim()
        ax.set_ylim(_lo, _hi * (14.0 if ax.get_yscale() == "log" else 2.1))
        _ncol = max(1, (len(active_solvers) + 2) // 3)
        _leg = ax.legend(
            loc="upper left",
            ncol=_ncol,
            frameon=True,
            fontsize=16,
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
                **{**_lkw, "linewidth": _linewidth_for(name)},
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
                **{**_lkw, "linewidth": _linewidth_for(name)},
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


    # ---- Combined figure: solve time (left) + throughput (right), shared legend --
    # Two log-y views side by side with one shared legend on top. Panels are
    # kept tight (roughly square) so the pair doesn't sprawl horizontally.
    fig_c, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.5))
    # Thinner lines + smaller markers here: two panels' worth of series in one
    # figure reads crowded at the standalone linewidth.
    _combo_kw = dict(linewidth=1.5, markersize=8)
    _draw_solve_time(axL, **_combo_kw)
    _draw_throughput(axR, **_combo_kw)
    # One legend for both panels: the left panel carries every active solver,
    # so its handles are authoritative. Three rows, centered above the panels
    # (two rows spanned wider than the panels with 10+ solvers).
    if legend:
        handles, labels = axL.get_legend_handles_labels()
        _ncol = max(1, (len(labels) + 2) // 3)
        # Reserve top space for the shared legend, then anchor it there.
        fig_c.tight_layout(rect=[0, 0, 1, 0.78])
        fig_c.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=_ncol,
            frameon=False,
            fontsize=16,
            columnspacing=1.4,
            handletextpad=0.4,
        )
    else:
        # SAME layout rect as the legend case: the axes geometry must be
        # identical across configs so the figures stack with equal plot
        # proportions in the paper -- bbox_inches="tight" then crops the
        # empty legend band, so only the band differs between PDFs.
        fig_c.tight_layout(rect=[0, 0, 1, 0.78])
    _suffix = "_no_stacked" if exclude_stacked else ""
    out_pdf_c = out_dir / f"{prefix}_solve_time_throughput{_suffix}.pdf"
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
    p.add_argument("--no-legend", action="store_true",
                   help="Draw no legend (e.g. for every config after the "
                        "first, whose figure carries the legend).")
    p.add_argument("--no-stacked", action="store_true",
                   help="Leave the stacked mega-QP reference solvers out and "
                        "write the figure with a _no_stacked suffix.")
    p.add_argument("--no-show", action="store_true",
                   help="Skip plt.show() (useful for headless / scripted runs).")
    args = p.parse_args()

    results, batch_sizes, params = load_json(args.json_path)
    plot_results(
        results, batch_sizes, params,
        out_dir=args.json_path.parent,
        prefix=args.json_path.stem,
        show=not args.no_show,
        legend=not args.no_legend,
        exclude_stacked=args.no_stacked,
    )
