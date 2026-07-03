"""
Plot the batched chain-of-mass OCP-QP benchmark results.

Produces two PDFs next to the input JSON:

    {prefix}_solve_time.pdf   -- median solve time vs batch size (grouped bars)
    {prefix}_throughput.pdf   -- throughput (QPs/s) vs batch size (log-log)

Usage:
    python plot_results.py results/cfg01_M3_N20_B64-2048.json --no-show
"""

import argparse
import json
from pathlib import Path

import numpy as np


SOLVER_NAMES = ["cupiqp-ocp", "cupiqp-sparse", "piqp-multistage", "hpipm"]

_PLOT_COLORS = {
    "cupiqp-ocp":      "#1f77b4",
    "cupiqp-sparse":   "#d62728",
    "piqp-multistage": "#9467bd",
    "hpipm":           "#2ca02c",
}
_PLOT_MARKERS = {
    "cupiqp-ocp":      "o",
    "cupiqp-sparse":   "P",
    "piqp-multistage": "D",
    "hpipm":           "s",
}

# LaTeX-friendly display names for the legend.
_PLOT_LABELS = {
    "cupiqp-ocp":      r"cuPIQP-OCP",
    "cupiqp-sparse":   r"cuPIQP-sparse",
    "piqp-multistage": r"PIQP-multistage",
    "hpipm":           r"HPIPM",
}


def _ordered_active(results):
    keys = list(SOLVER_NAMES) + [k for k in results if k not in SOLVER_NAMES]
    return [
        name for name in keys
        if name in results
        and not np.all(np.isnan(np.array(results[name]["solve_median"], dtype=float)))
    ]


def plot_results(results, batch_sizes, params, out_dir: Path, prefix: str,
                 show: bool = True):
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
    M, N = params.get("M"), params.get("N")
    title = (rf"Chain-of-mass OCP-QP: $M={M}$, $N={N}$ "
             rf"($n_x={params.get('nx')}$, $n_u={params.get('nu')}$)")

    active = _ordered_active(results)
    n_solvers = max(len(active), 1)
    n_groups = len(batch_sizes)
    group_centers = np.arange(n_groups, dtype=np.float64)
    bar_width = 0.8 / n_solvers

    # ---- Figure 1: solve-time marker+line -----------------------------
    B = np.array(batch_sizes, dtype=float)
    fig1, ax = plt.subplots(figsize=(7.0, 5.0))
    for name in active:
        median = np.array(results[name]["solve_median"], dtype=float)
        stderr = np.array(results[name]["solve_stderr"], dtype=float)
        ax.errorbar(B, median, yerr=np.where(np.isfinite(stderr), np.abs(stderr), 0.0),
                    color=_PLOT_COLORS.get(name, "k"),
                    marker=_PLOT_MARKERS.get(name, "o"),
                    label=_PLOT_LABELS.get(name, name),
                    linewidth=1.8, markersize=7, capsize=2)
    ax.set_xlabel(r"Batch size $B$")
    ax.set_ylabel(r"Solve time (ms)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    # Keep the custom batch-size major ticks on x, but allow y minor ticks so the
    # log y-axis can carry a minor grid.
    from matplotlib.ticker import NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(B.min() * 0.85, B.max() * 1.35)
    ax.set_title(title)

    # ---- speedup arrows: cuPIQP-OCP vs HPIPM, per batch size ----------
    # A double-headed arrow links the cuPIQP-OCP point up to the HPIPM point at
    # each batch size, annotated with the speedup factor (HPIPM / cuPIQP-OCP).
    # The arrow is offset slightly right of the data points to stay legible.
    if "cupiqp-ocp" in active and "hpipm" in active:
        ocp_med = np.array(results["cupiqp-ocp"]["solve_median"], dtype=float)
        hp_med = np.array(results["hpipm"]["solve_median"], dtype=float)
        for g in range(n_groups):
            lo, hi = ocp_med[g], hp_med[g]
            if not (np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi > lo):
                continue
            speedup = hi / lo
            xa = B[g] * 1.10
            ax.annotate(
                "", xy=(xa, hi), xytext=(xa, lo),
                arrowprops=dict(arrowstyle="<->", color="black",
                                lw=1.2, shrinkA=0, shrinkB=0),
                zorder=3,
            )
            label = (rf"${speedup:.0f}\times$" if speedup >= 10
                     else rf"${speedup:.1f}\times$")
            ax.text(
                xa, np.sqrt(lo * hi), label,
                ha="center", va="center", fontsize=11, color="black",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.9),
                zorder=4,
            )
    _y_lo, _y_hi = ax.get_ylim()
    ax.set_ylim(_y_lo, _y_hi * 2.0)
    leg = ax.legend(loc="upper left", ncol=2, frameon=True)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")
    ax.grid(True, which="major", alpha=0.5)
    ax.grid(True, which="minor", axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig1.tight_layout()
    out_t = out_dir / f"{prefix}_solve_time.pdf"
    fig1.savefig(out_t, bbox_inches="tight")
    print(f"Figure saved to {out_t}")

    # ---- Figure 2: throughput log-log ---------------------------------
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.5))
    B = np.array(batch_sizes, dtype=float)
    for name in active:
        tp = np.array(results[name]["throughput"], dtype=float)
        tp_se = np.array(results[name]["throughput_stderr"], dtype=float)
        if np.all(np.isnan(tp)):
            continue
        ax2.errorbar(B, tp, yerr=tp_se,
                     color=_PLOT_COLORS.get(name, "k"),
                     marker=_PLOT_MARKERS.get(name, "o"),
                     linewidth=1.5, markersize=6, capsize=2,
                     label=_PLOT_LABELS.get(name, name))
    ax2.set_xlabel(r"Batch size $B$")
    ax2.set_ylabel(r"Throughput (QPs/s)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title(title)
    ax2.legend(loc="best", frameon=True)
    ax2.grid(True, which="major", alpha=0.5)
    ax2.grid(True, which="minor", alpha=0.2)
    fig2.tight_layout()
    out_tp = out_dir / f"{prefix}_throughput.pdf"
    fig2.savefig(out_tp, bbox_inches="tight")
    print(f"Figure saved to {out_tp}")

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
    args = p.parse_args()

    results, batch_sizes, params = load_json(args.json_path)
    plot_results(results, batch_sizes, params,
                 out_dir=args.json_path.parent, prefix=args.json_path.stem,
                 show=not args.no_show)
