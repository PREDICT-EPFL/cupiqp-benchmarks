"""
Plot the batched chain-of-mass OCP-QP benchmark results.

Produces three PDFs next to the input JSON, in the line+marker style shared with
``projection_to_polyhedron``:

    {prefix}_performance.pdf   -- solve time (left) and speedup over HPIPM
                                  (right) vs batch size, side by side.
    {prefix}_throughput.pdf    -- throughput (QPs/s) vs batch size.
    {prefix}_iterations.pdf    -- max IPM iterations vs batch size.

Usage:
    python plot_results.py results/cfg01_M3_N20_B64-2048.json --no-show
"""

import argparse
import json
from pathlib import Path

import numpy as np


# The moreau variants sit with the natively batched solvers (one IP trajectory
# per QP, like cuPIQP) -- NOT with the stacked block-diagonal ones (cuclarabel,
# qoco-gpu); they consume the flat per-QP sparse data but batch natively.
# moreau-cudss pins the KKT backend to cuDSS (GPU); moreau-qdldl pins it to
# qdldl on a single CPU core. Plain "moreau" (auto-tuned backend) is kept for
# older JSONs.
SOLVER_NAMES = ["cupiqp-ocp", "cupiqp-sparse", "moreau", "moreau-cudss",
                "moreau-qdldl", "piqp-multistage",
                "cuclarabel", "hpipm", "qoco-gpu"]

_PLOT_COLORS = {
    "cupiqp-ocp":      "#1f77b4",
    "cupiqp-sparse":   "#d62728",
    "moreau":    "#e377c2",
    "moreau-cudss":    "#9467bd",
    "moreau-qdldl":    "#17becf",
    "piqp-multistage": "#9467bd",
    "cuclarabel":      "#ff7f0e",
    "hpipm":           "#2ca02c",
    "qoco-gpu":        "#8c564b",
}
_PLOT_MARKERS = {
    "cupiqp-ocp":      "o",
    "cupiqp-sparse":   "P",
    "moreau":    "D",
    "moreau-cudss":    "D",
    "moreau-qdldl":    "X",
    "piqp-multistage": "d",
    "cuclarabel":      "^",
    "hpipm":           "s",
    "qoco-gpu":        "v",
}

# LaTeX-friendly display names for the legend.
_PLOT_LABELS = {
    "cupiqp-ocp":      r"\textsc{cuPIQP}-multistage",
    "cupiqp-sparse":   r"\textsc{cuPIQP}-sparse",
    "moreau":    r"\textsc{Moreau}",
    "moreau-cudss":    r"\textsc{Moreau}-cuDSS",
    "moreau-qdldl":    r"\textsc{Moreau}-QDLDL",
    "piqp-multistage": r"\textsc{PIQP}-multistage",
    "cuclarabel":      r"\textsc{cuClarabel} (stacked)",
    "hpipm":           r"\textsc{HPIPM}",
    "qoco-gpu":        r"\textsc{QOCO-GPU}",
}


# Solvers present in the JSONs but excluded from every figure.
_HIDDEN_SOLVERS = {"qoco-gpu"}


def _ordered_active(results):
    keys = list(SOLVER_NAMES) + [k for k in results if k not in SOLVER_NAMES]
    active = [
        name for name in keys
        if name in results
        and name not in _HIDDEN_SOLVERS
        and not np.all(np.isnan(np.array(results[name]["solve_median"], dtype=float)))
    ]
    # Plain "moreau" (auto-tuned backend) is superseded by the pinned
    # moreau-cudss / moreau-qdldl variants; hide it when either is present so
    # the figures do not carry a third, redundant moreau curve.
    if "moreau-cudss" in active or "moreau-qdldl" in active:
        active = [n for n in active if n != "moreau"]
    return active


def _style_log_batch_axis(ax, B, batch_sizes):
    """Log x-axis with the batch sizes as the only major ticks."""
    from matplotlib.ticker import NullLocator
    ax.set_xscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(B.min() * 0.85, B.max() * 1.35)


def _despine(ax):
    """Drop the top and right spines so the panel is not boxed in."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_solve_time(ax, results, active, B):
    """Solve-time (ms) line+marker series."""
    for name in active:
        median = np.array(results[name]["solve_median"], dtype=float)
        stderr = np.array(results[name]["solve_stderr"], dtype=float)
        ax.errorbar(B, median,
                    yerr=np.where(np.isfinite(stderr), np.abs(stderr), 0.0),
                    color=_PLOT_COLORS.get(name, "k"),
                    marker=_PLOT_MARKERS.get(name, "o"),
                    label=_PLOT_LABELS.get(name, name),
                    linewidth=1.8, markersize=7, capsize=2)
    ax.set_ylabel(r"Solve time (ms)")
    ax.set_yscale("log")
    _y_lo, _y_hi = ax.get_ylim()
    ax.set_ylim(_y_lo, _y_hi * 1.5)


def _plot_throughput(ax, results, active, B):
    """Throughput (QPs/s) line+marker series."""
    for name in active:
        tp = np.array(results[name]["throughput"], dtype=float)
        tp_se = np.array(results[name]["throughput_stderr"], dtype=float)
        if np.all(np.isnan(tp)):
            continue
        ax.errorbar(B, tp, yerr=tp_se,
                    color=_PLOT_COLORS.get(name, "k"),
                    marker=_PLOT_MARKERS.get(name, "o"),
                    label=_PLOT_LABELS.get(name, name),
                    linewidth=1.8, markersize=7, capsize=2)
    ax.set_ylabel(r"Throughput (QPs/s)")
    ax.set_yscale("log")


def _plot_speedup(ax, results, active, B):
    """Speedup over HPIPM (t_HPIPM / t_solver) line+marker series, linear y.

    HPIPM is the reference, so it plots as the flat speedup = 1 line drawn in its
    own colour/marker (matching its entry in the solve-time legend). The area
    between each GPU-solver curve and that parity line is shaded where the curve
    exceeds 1, and each GPU solver is annotated with its speedup at the largest
    batch size it solved.
    """
    from matplotlib.ticker import AutoMinorLocator

    reference = "hpipm"
    if reference not in results:
        return
    ref = np.array(results[reference]["solve_median"], dtype=float)
    # HPIPM itself is the parity line at speedup = 1, styled like the solve-time
    # plot so the shared legend entry reads across both panels.
    ax.plot(B, np.ones_like(B),
            color=_PLOT_COLORS.get(reference, "0.5"),
            marker=_PLOT_MARKERS.get(reference, "s"),
            label=_PLOT_LABELS.get(reference, reference),
            linewidth=1.8, markersize=7, zorder=2)
    all_speedups = []
    for name in active:
        if name == reference:
            continue
        tgt = np.array(results[name]["solve_median"], dtype=float)
        speedup = np.where((tgt > 0) & np.isfinite(ref), ref / tgt, np.nan)
        finite = np.isfinite(speedup)
        if not finite.any():
            continue
        all_speedups.append(speedup[finite])
        color = _PLOT_COLORS.get(name, "k")
        # Shade between the parity line and the curve, only where speedup >= 1.
        ax.fill_between(B, 1.0, speedup, where=finite & (speedup >= 1.0),
                        color=color, alpha=0.15, linewidth=0, zorder=1)
        ax.plot(B, speedup,
                color=color,
                marker=_PLOT_MARKERS.get(name, "o"),
                label=_PLOT_LABELS.get(name, name),
                linewidth=1.8, markersize=7, zorder=3)
        # Mark the speedup at the largest batch size (the last finite point,
        # so a solver that ran out of memory at the top B is annotated at the
        # largest B it actually solved), not the peak speedup. Only the cuPIQP
        # solvers get a number; the baselines' curves speak for themselves.
        if name in ("cupiqp-ocp", "cupiqp-sparse"):
            j = int(np.nonzero(finite)[0][-1])
            ax.annotate(rf"${speedup[j]:.1f}\times$", xy=(B[j], speedup[j]),
                        xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12, color=color,
                        zorder=4)
    ax.set_ylabel(r"Speedup over \textsc{HPIPM}")
    # Linear y-axis (matplotlib default); include any sub-1 dips and the parity
    # line, with extra headroom above the peak for the annotations.
    if all_speedups:
        flat = np.concatenate(all_speedups)
        lo, hi = min(1.0, float(flat.min())), float(flat.max())
        pad = 0.05 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 4.0 * pad)
    # Minor ticks on y only (the x-axis keeps its explicit batch-size ticks), so
    # the minor grid drawn by the caller has something to hang on.
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def plot_results(results, batch_sizes, params, out_dir: Path, prefix: str,
                 show: bool = True, legend: bool = True):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    active = _ordered_active(results)
    B = np.array(batch_sizes, dtype=float)

    # ---- Figure 1: solve time | speedup over HPIPM --------------------
    fig1, (axL, axR) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    _plot_solve_time(axL, results, active, B)
    axL.set_xlabel(r"Batch size $B$")
    _style_log_batch_axis(axL, B, batch_sizes)
    axL.grid(True, which="major", alpha=0.5)
    axL.grid(True, which="minor", axis="y", alpha=0.2)
    axL.set_axisbelow(True)
    _despine(axL)

    _plot_speedup(axR, results, active, B)
    axR.set_xlabel(r"Batch size $B$")
    _style_log_batch_axis(axR, B, batch_sizes)
    axR.grid(True, which="major", alpha=0.5)
    axR.grid(True, which="minor", axis="y", alpha=0.2)
    axR.set_axisbelow(True)
    _despine(axR)

    # Shared legend on top (drawn from the solve-time panel, which has every
    # active solver, including the HPIPM reference absent from the speedup
    # panel). Legends are drawn only when ``legend`` is True (the first config
    # of a sweep); the later configs share them, and the tight_layout rect is
    # identical in both branches so every page keeps the same width when the
    # figures are stacked in the paper.
    if legend:
        handles, labels = axL.get_legend_handles_labels()
        leg = fig1.legend(handles, labels, loc="upper center",
                          bbox_to_anchor=(0.5, 1.00), ncol=len(active),
                          frameon=True, columnspacing=1.4, handletextpad=0.4)
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor("none")
    fig1.tight_layout(rect=[0, 0, 1, 0.95])
    out_st = out_dir / f"{prefix}_performance.pdf"
    fig1.savefig(out_st, bbox_inches="tight")
    print(f"Figure saved to {out_st}")

    # ---- Figure 2: throughput vs batch size ---------------------------
    figT, axT = plt.subplots(figsize=(7.0, 5.0))
    _plot_throughput(axT, results, active, B)
    axT.set_xlabel(r"Batch size $B$")
    _style_log_batch_axis(axT, B, batch_sizes)
    if legend:
        axT.legend(loc="best", frameon=True)
    axT.grid(True, which="major", alpha=0.5)
    axT.grid(True, which="minor", axis="y", alpha=0.2)
    axT.set_axisbelow(True)
    _despine(axT)
    figT.tight_layout()
    out_tp = out_dir / f"{prefix}_throughput.pdf"
    figT.savefig(out_tp, bbox_inches="tight")
    print(f"Figure saved to {out_tp}")

    # ---- Figure 3: max IPM iterations vs batch size -------------------
    iter_cap = float(params.get("max_iter", 300))
    fig2, ax2 = plt.subplots(figsize=(7.0, 5.0))
    plotted_any = False
    max_seen = 0.0
    for name in active:
        iters = np.array(results[name].get("n_iter_max", [-1] * len(B)),
                         dtype=float)
        iters = np.where(iters >= 0, iters, np.nan)
        if np.all(np.isnan(iters)):
            continue                          # solver never exposes iter info
        plotted_any = True
        max_seen = max(max_seen, float(np.nanmax(iters)))
        ax2.plot(B, iters,
                 color=_PLOT_COLORS.get(name, "k"),
                 marker=_PLOT_MARKERS.get(name, "o"),
                 label=_PLOT_LABELS.get(name, name),
                 linewidth=1.8, markersize=8)
    # Dashed cap line where the solver gives up -- only when it sits close
    # enough to the data to be informative; otherwise it just squashes the
    # markers against the bottom of the axis.
    if iter_cap <= 2.0 * max(max_seen, 1.0):
        ax2.axhline(iter_cap, linestyle="--", color="black", linewidth=0.9,
                    alpha=0.9, label=r"iteration cap")
    ax2.set_xlabel(r"Batch size $B$")
    ax2.set_ylabel(r"Max IPM iterations")
    _style_log_batch_axis(ax2, B, batch_sizes)
    if plotted_any and legend:
        ax2.legend(loc="best", frameon=True)
    ax2.grid(True, which="major", alpha=0.5)
    ax2.set_axisbelow(True)
    _despine(ax2)
    fig2.tight_layout()
    out_it = out_dir / f"{prefix}_iterations.pdf"
    fig2.savefig(out_it, bbox_inches="tight")
    print(f"Figure saved to {out_it}")

    if show:
        plt.show()


def load_json(path: Path):
    payload = json.loads(path.read_text())
    return payload["results"], payload["batch_sizes"], payload["params"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_path", type=Path,
                   help="Path to a JSON file written by benchmark_chain_mass_batched.py.")
    p.add_argument("--no-show", action="store_true",
                   help="Skip plt.show() (useful for headless / scripted runs).")
    p.add_argument("--no-legend", action="store_true",
                   help="Skip every legend. Used for all but the first config "
                        "of a sweep, whose figures carry the shared legends.")
    args = p.parse_args()

    results, batch_sizes, params = load_json(args.json_path)
    plot_results(results, batch_sizes, params,
                 out_dir=args.json_path.parent, prefix=args.json_path.stem,
                 show=not args.no_show, legend=not args.no_legend)
