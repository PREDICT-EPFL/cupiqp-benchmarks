"""
Per-configuration speedup figures: GPU-solver speedup over HPIPM.

For each benchmark JSON (one (M, N) configuration) this writes a compact,
single-column figure of

    speedup(B) = t_HPIPM(B) / t_solver(B)

versus batch size B, for the two GPU solvers cuPIQP-OCP (solid, filled markers)
and cuPIQP-sparse (dashed, hollow markers). The area between each speedup curve
and the parity line (speedup = 1) is shaded, so the region above 1 -- the range
where the GPU backend beats HPIPM -- reads at a glance. Only points above
1 are shaded. Curves of unequal length are handled cleanly (a configuration with
no data at the largest batch size simply stops early).

One PDF is written per input JSON, named ``{json-stem}_speedup.pdf`` next to it.
Use ``plot_results.py`` for the per-configuration solve-time/throughput panels.

Usage:
    python plot_speedup_summary.py results/cfg01_M3_N20_B64-4096.json \
        results/cfg02_M5_N40_B64-4096.json --no-show

    # or auto-discover results/cfg*.json
    python plot_speedup_summary.py --no-show
"""

import argparse
import json
from pathlib import Path

import numpy as np


_REFERENCE = "hpipm"        # numerator of the ratio

# GPU solvers to show. Distinct color + line style + marker shape per backend
# (solid line, circle = cuPIQP-OCP; dashed line, square = cuPIQP-sparse) so the
# two read apart in grayscale as well as color.
_SOLVERS = [
    dict(key="cupiqp-ocp", label=r"\textsc{cuPIQP}-multistage", color="#1f77b4",
         marker="o", linestyle="-"),
    dict(key="cupiqp-sparse", label=r"\textsc{cuPIQP}-sparse", color="#d62728",
         marker="s", linestyle="--"),
]


def _speedup(payload, solver_key):
    """(batch_sizes, speedup) of ``solver_key`` over HPIPM, or None if missing."""
    results = payload["results"]
    if _REFERENCE not in results or solver_key not in results:
        return None
    B = np.array(payload["batch_sizes"], dtype=float)
    ref = np.array(results[_REFERENCE]["solve_median"], dtype=float)
    tgt = np.array(results[solver_key]["solve_median"], dtype=float)
    speedup = np.where((tgt > 0) & np.isfinite(ref), ref / tgt, np.nan)
    if np.all(np.isnan(speedup)):
        return None
    return B, speedup


def plot_config_speedup(payload, out_path: Path, show: bool = True):
    """Write the speedup-over-HPIPM figure for a single configuration."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig, ax = plt.subplots(figsize=(3.35, 2.7))

    all_B = set()
    all_speedups = []
    for solver in _SOLVERS:
        curve = _speedup(payload, solver["key"])
        if curve is None:
            continue
        B, speedup = curve
        all_B.update(int(b) for b in B)
        finite = np.isfinite(speedup)
        all_speedups.append(speedup[finite])

        # Shade the area between the curve and the parity line, only where the
        # speedup exceeds 1 (the GPU backend is actually faster than HPIPM).
        ax.fill_between(B, 1.0, speedup, where=finite & (speedup >= 1.0),
                        color=solver["color"], alpha=0.15, linewidth=0,
                        zorder=1)
        # Unequal-length curves are handled by NaN: matplotlib breaks the line
        # and skips missing markers (e.g. (10,80) has no B=4096).
        ax.plot(B, speedup, label=solver["label"], color=solver["color"],
                marker=solver["marker"], linestyle=solver["linestyle"],
                linewidth=1.5, markersize=5,
                markerfacecolor=solver["color"],
                markeredgecolor=solver["color"], markeredgewidth=1.0,
                clip_on=False, zorder=3)
        # Annotate the peak speedup (the largest value, not the largest batch
        # size -- the two can differ when the curve turns over).
        if finite.any():
            j = int(np.nanargmax(speedup))
            ax.annotate(rf"${speedup[j]:.1f}\times$", xy=(B[j], speedup[j]),
                        xytext=(-3, 3), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.5,
                        color=solver["color"])

    if not all_speedups:
        raise SystemExit(f"No GPU-solver speedup data in {out_path}.")

    # Parity reference: GPU solver no faster than HPIPM.
    ax.axhline(1.0, linestyle="--", color="0.5", linewidth=0.8, zorder=2)

    # Base-2 log x-axis with the batch sizes spelled out as tick labels.
    ticks = sorted(all_B)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], rotation=45)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(min(ticks) * 0.9, max(ticks) * 1.1)

    # Linear y starting at the parity value (1.0), with headroom so the
    # endpoint labels clear the top border.
    flat = np.concatenate(all_speedups)
    ax.set_ylim(1.0, float(flat.max()) * 1.12)

    ax.set_xlabel(r"Batch size $B$")
    ax.set_ylabel(r"Speedup over \textsc{HPIPM}")
    ax.grid(True, which="major", alpha=0.4)
    ax.set_axisbelow(True)

    # Drop the top/right spines so the plot is not boxed in.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Compact frameless legend above the plot, in a single row.
    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                    ncol=len(_SOLVERS), frameon=False, handlelength=2.2,
                    columnspacing=1.6, handletextpad=0.4, borderaxespad=0.0)

    fig.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", bbox_extra_artists=(leg,))
    print(f"Figure saved to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def _sort_key(path: Path):
    """Order discovered files by (M, N) read from their params block."""
    try:
        p = json.loads(path.read_text())["params"]
        return (int(p.get("M", 0)), int(p.get("N", 0)))
    except Exception:
        return (0, 0)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_paths", type=Path, nargs="*",
                   help="Benchmark JSON files, one per (M, N) config. If omitted, "
                        "auto-discovers results/cfg*.json (sorted by M, N).")
    p.add_argument("--no-show", action="store_true",
                   help="Skip plt.show() (useful for headless / scripted runs).")
    args = p.parse_args()

    paths = args.json_paths
    if not paths:
        paths = sorted((here / "results").glob("cfg*.json"), key=_sort_key)
        if not paths:
            raise SystemExit("No JSON files given and none found under results/.")

    for path in paths:
        payload = json.loads(Path(path).read_text())
        if _REFERENCE not in payload["results"]:
            print(f"  skipping {path}: no {_REFERENCE} solve times")
            continue
        out_path = path.parent / f"{path.stem}_speedup.pdf"
        plot_config_speedup(payload, out_path=out_path, show=not args.no_show)
