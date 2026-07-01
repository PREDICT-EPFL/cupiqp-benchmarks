"""
Render figures for the socu-vs-cuDSS block-tridiagonal benchmark.

Two modes:

  Single config (one JSON):
      python plot_results.py results/<tag>.json [--no-show]
  writes ``results/<tag>_time.pdf`` -- solve time (ms) vs batch size (log-log)
  over a speedup panel.

  Combined (several JSONs + --combined):
      python plot_results.py results/cfg01.json results/cfg02.json ... \
          --combined results/socu_vs_cudss.pdf [--no-show]
  writes a single publication-quality figure: one column per configuration,
  top row = solve time (log-log, socu vs cuDSS), bottom row = speedup
  (cuDSS time / socu time).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import matplotlib.lines as mlines


# --------------------------------------------------------------------------- #
# Publication style
# --------------------------------------------------------------------------- #
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    # --- Fonts ------------------------------------------------------------
    # Paper build: use the default LaTeX font (Computer Modern) via a real
    # LaTeX pass. Requires a LaTeX install (latex + dvipng).
    "text.usetex": True,
    "font.family": "serif",
    # The DejaVu Sans style used during development is kept here (commented
    # out) so it is easy to switch back -- just comment the two LaTeX lines
    # above and uncomment the three below:
    # "font.family": "sans-serif",
    # "font.sans-serif": ["DejaVu Sans"],
    # "mathtext.fontset": "dejavusans",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "axes.linewidth": 1.0,
    "axes.edgecolor": "#444444",
    "legend.fontsize": 14,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.solid_capstyle": "round",
})

# Wong colorblind-safe palette.
_C_SOCU = "#0072B2"     # blue
_C_CUDSS = "#D55E00"    # vermillion
_C_SPEED = "#009E73"    # green   -- speedup (both phases)
_C_REF = "#888888"

_DASH = (0, (4, 2))

_STYLE = {
    "socu":  dict(color=_C_SOCU,  marker="o", label="socu"),
    "cudss": dict(color=_C_CUDSS, marker="s", label="cuDSS"),
}
# Factorization: solid line, filled markers.
_FAC_KW = dict(linewidth=2.3, markersize=7.0, linestyle="-",
               markeredgecolor="white", markeredgewidth=0.7)
# Triangular solve (forward + backward substitution): dashed line, hollow markers.
_SOL_KW = dict(linewidth=1.9, markersize=6.5, linestyle=_DASH,
               markerfacecolor="white", markeredgewidth=1.4)
# Speedup lines.
_SPEED_KW = dict(linewidth=2.3, markersize=7.0,
                 markeredgecolor="white", markeredgewidth=0.7)


def _arr(res, name, key):
    return np.asarray(res[name][key], dtype=float)


def _load(path: Path):
    return json.loads(path.read_text())


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _config_label(params):
    n, N = params["n"], params["N"]
    return rf"$n = {n}$, $N = {N}$"


def _set_batch_xaxis(ax, batch, label=False):
    ax.set_xscale("log", base=2)
    ax.set_xticks(batch)
    ax.set_xticklabels([f"{int(b)}" for b in batch], rotation=45, ha="right")
    ax.xaxis.set_minor_locator(LogLocator(base=2, subs=[]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if label:
        ax.set_xlabel("Batch size")


# --------------------------------------------------------------------------- #
# Combined publication figure
# --------------------------------------------------------------------------- #
# Slightly larger fonts for the combined publication figure only (the
# single-config figures keep the module-level rcParams sizes).
_COMBINED_RC = {
    "font.size": 15,
    "axes.labelsize": 19,
    "axes.titlesize": 18,
    "legend.fontsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
}


def plot_combined(payloads, out_path: Path, show: bool):
  with plt.rc_context(_COMBINED_RC):
    ncfg = len(payloads)
    fig, axes = plt.subplots(
        2, ncfg, figsize=(4.3 * ncfg + 0.6, 7.0),
        height_ratios=[1.55, 1.0], sharex="col",
        constrained_layout=True,
    )
    if ncfg == 1:
        axes = axes.reshape(2, 1)

    panel_letters = "abcdefghij"

    for j, payload in enumerate(payloads):
        batch = np.asarray(payload["batch_sizes"], dtype=float)
        res = payload["results"]
        params = payload["params"]

        ax_t = axes[0, j]
        ax_s = axes[1, j]

        # --- top: factorization (solid) and triangular solve (dashed) -- #
        for name in ("cudss", "socu"):
            color = _STYLE[name]["color"]
            marker = _STYLE[name]["marker"]
            ax_t.plot(batch, _arr(res, name, "factor_ms"), color=color,
                      marker=marker, **_FAC_KW)
            ax_t.plot(batch, _arr(res, name, "solve_ms"), color=color,
                      marker=marker, **_SOL_KW)
        ax_t.set_yscale("log")
        ax_t.set_title(_config_label(params), pad=10)
        ax_t.grid(True, which="major", alpha=0.35)
        ax_t.grid(True, which="minor", axis="y", alpha=0.12)
        _despine(ax_t)
        _set_batch_xaxis(ax_t, batch, label=False)
        ax_t.text(0.04, 0.93, f"({panel_letters[j]})", transform=ax_t.transAxes,
                  fontsize=15, fontweight="bold", va="top")
        if j == 0:
            ax_t.set_ylabel("Time (ms)")

        # --- bottom: factor (solid) and solve (dashed) speedup --------- #
        # Both green; each shaded down to y=1, so the overlap is more opaque.
        # The solid/dashed convention matches the top legend (factorization /
        # triangular solve), so no separate speedup legend is needed.
        fac_speedup = np.divide(_arr(res, "cudss", "factor_ms"),
                                _arr(res, "socu", "factor_ms"))
        sol_speedup = np.divide(_arr(res, "cudss", "solve_ms"),
                                _arr(res, "socu", "solve_ms"))
        ax_s.fill_between(batch, 1.0, fac_speedup, color=_C_SPEED, alpha=0.15)
        ax_s.fill_between(batch, 1.0, sol_speedup, color=_C_SPEED, alpha=0.15)
        ax_s.plot(batch, fac_speedup, color=_C_SPEED, marker="^",
                  linestyle="-", **_SPEED_KW)
        ax_s.plot(batch, sol_speedup, color=_C_SPEED, marker="v",
                  linestyle=_DASH, **_SPEED_KW)
        ax_s.axhline(1.0, color=_C_REF, linestyle="--", linewidth=1.1)
        ax_s.grid(True, which="major", alpha=0.35)
        _despine(ax_s)
        _set_batch_xaxis(ax_s, batch, label=True)
        ax_s.text(0.04, 0.93, f"({panel_letters[ncfg + j]})",
                  transform=ax_s.transAxes, fontsize=15, fontweight="bold",
                  va="top")
        if j == 0:
            ax_s.set_ylabel(r"Speedup ($t_{\mathrm{cuDSS}} / t_{\mathrm{socu}}$)")

    # Shared, uniform speedup y-limits across the bottom row.
    s_max = 0.0
    for p in payloads:
        r = p["results"]
        s_max = max(
            s_max,
            np.nanmax(_arr(r, "cudss", "factor_ms") / _arr(r, "socu", "factor_ms")),
            np.nanmax(_arr(r, "cudss", "solve_ms") / _arr(r, "socu", "solve_ms")),
        )
    for j in range(ncfg):
        axes[1, j].set_ylim(0.0, s_max * 1.12)

    # Shared top legend: solver colour + phase line style.
    handles = [
        mlines.Line2D([], [], color=_STYLE["socu"]["color"], marker="o",
                      markeredgecolor="white", markeredgewidth=0.8,
                      linewidth=2.3, markersize=7.0, label="socu"),
        mlines.Line2D([], [], color=_STYLE["cudss"]["color"], marker="s",
                      markeredgecolor="white", markeredgewidth=0.8,
                      linewidth=2.3, markersize=7.0, label="cuDSS"),
        mlines.Line2D([], [], color=_C_REF, linestyle="-", linewidth=2.3,
                      label="factorization"),
        mlines.Line2D([], [], color=_C_REF, linestyle=_DASH, linewidth=1.9,
                      label="triangular solve"),
    ]
    # "outside" reserves space above the column titles under constrained_layout,
    # so the shared legend never overlaps them.
    fig.legend(handles=handles, loc="outside upper center", ncol=4,
               frameon=False, columnspacing=1.8, handletextpad=0.6)

    # Align the "Time (ms)" and "Speedup ..." labels on the left column.
    fig.align_ylabels(axes[:, 0])

    fig.savefig(out_path)
    print(f"Saved {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Single-config figure
# --------------------------------------------------------------------------- #
def plot_single(payload, out_path: Path, show: bool):
    batch = np.asarray(payload["batch_sizes"], dtype=float)
    res = payload["results"]
    params = payload["params"]

    fig, (ax_t, ax_s) = plt.subplots(
        2, 1, figsize=(6.4, 7.0), height_ratios=[1.55, 1.0],
        sharex=True, constrained_layout=True,
    )

    # Top: factorization (solid) and triangular solve (dashed) per solver.
    for name in ("cudss", "socu"):
        color = _STYLE[name]["color"]
        marker = _STYLE[name]["marker"]
        ax_t.plot(batch, _arr(res, name, "factor_ms"), color=color,
                  marker=marker, **_FAC_KW)
        ax_t.plot(batch, _arr(res, name, "solve_ms"), color=color,
                  marker=marker, **_SOL_KW)
    ax_t.set_yscale("log")
    ax_t.set_ylabel("Time (ms)")
    ax_t.grid(True, which="major", alpha=0.35)
    ax_t.grid(True, which="minor", axis="y", alpha=0.12)
    _despine(ax_t)
    _set_batch_xaxis(ax_t, batch, label=False)

    handles = [
        mlines.Line2D([], [], color=_STYLE["socu"]["color"], marker="o",
                      markeredgecolor="white", markeredgewidth=0.8,
                      linewidth=2.3, markersize=7.0, label="socu"),
        mlines.Line2D([], [], color=_STYLE["cudss"]["color"], marker="s",
                      markeredgecolor="white", markeredgewidth=0.8,
                      linewidth=2.3, markersize=7.0, label="cuDSS"),
        mlines.Line2D([], [], color=_C_REF, linestyle="-", linewidth=2.3,
                      label="factorization"),
        mlines.Line2D([], [], color=_C_REF, linestyle=_DASH, linewidth=1.9,
                      label="triangular solve"),
    ]
    ax_t.legend(handles=handles, frameon=False, loc="upper left", ncol=2,
                columnspacing=1.4, handlelength=2.2)
    ax_t.set_title(rf"Block-tridiagonal solve  ($n={params['n']}$, "
                   rf"$N={params['N']}$, {params['dtype']})")

    # Bottom: factor (solid) and solve (dashed) speedup, both green, each shaded
    # down to y=1; the solid/dashed convention matches the top legend.
    fac_speedup = np.divide(_arr(res, "cudss", "factor_ms"),
                            _arr(res, "socu", "factor_ms"))
    sol_speedup = np.divide(_arr(res, "cudss", "solve_ms"),
                            _arr(res, "socu", "solve_ms"))
    ax_s.fill_between(batch, 1.0, fac_speedup, color=_C_SPEED, alpha=0.15)
    ax_s.fill_between(batch, 1.0, sol_speedup, color=_C_SPEED, alpha=0.15)
    ax_s.plot(batch, fac_speedup, color=_C_SPEED, marker="^", linestyle="-",
              **_SPEED_KW)
    ax_s.plot(batch, sol_speedup, color=_C_SPEED, marker="v", linestyle=_DASH,
              **_SPEED_KW)
    ax_s.axhline(1.0, color=_C_REF, linestyle="--", linewidth=1.1)
    ax_s.set_ylabel(r"Speedup ($t_{\mathrm{cuDSS}} / t_{\mathrm{socu}}$)")
    ax_s.set_ylim(bottom=0.0)
    ax_s.grid(True, which="major", alpha=0.35)
    _despine(ax_s)
    _set_batch_xaxis(ax_s, batch, label=True)

    fig.align_ylabels([ax_t, ax_s])
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("json", type=Path, nargs="+")
    p.add_argument("--combined", type=Path, default=None,
                   help="write a combined multi-config figure to this path")
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()

    payloads = [_load(j) for j in args.json]

    if args.combined is not None or len(payloads) > 1:
        out = args.combined or args.json[0].with_name("socu_vs_cudss.pdf")
        plot_combined(payloads, out, show=not args.no_show)
    else:
        out = args.json[0].with_name(args.json[0].stem + "_time.pdf")
        plot_single(payloads[0], out, show=not args.no_show)


if __name__ == "__main__":
    main()
