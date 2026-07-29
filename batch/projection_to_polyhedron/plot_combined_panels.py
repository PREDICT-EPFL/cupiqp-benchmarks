#!/usr/bin/env python
"""Per-config 2x3 combined iteration + solve-time panels.

One figure per config: median solve times on the TOP row and iteration
counts on the BOTTOM row (the same panels as ``plot_iteration_panels.py``),
so the effect of the batched formulation on runtime and on convergence
reads in a single glance.

Column layout (both rows):

  left    "cuPIQP-sparse (native vs stacked)"  -- natively batched
          cupiqp-sparse against the block-diagonal STACKED formulation;
  middle  "Moreau-cuDSS (native vs stacked)"  -- the same comparison for
          moreau-cudss (iterations: only the cuDSS backend is drawn, the
          KKT backend does not affect iteration counts);
  right   "Others" -- every remaining solver (cupiqp-dense, qpax,
          moreau-qdldl, piqp-sparse, cuclarabel) in BOTH rows; none of
          them has a stacked counterpart of its own.

Row styles: marker+line medians with error bars on the log-scale time row,
per-QP boxes + max lines on the iteration row (matching the standalone
``plot_iteration_panels.py`` figure); colors, markers, and line styles
follow the shared profile (``solver_colors.solver_color_map``).

Usage:
    python plot_combined_panels.py                       # canonical configs
    python plot_combined_panels.py results/ill_cond/cfgXX.json ...

Writes ``<json-stem>_combined_panels.pdf`` next to each JSON. Stats tables
are NOT repeated here -- ``plot_iteration_panels.py`` already writes the
``iteration_panels.log`` table.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from solver_colors import solver_color_map, solver_label

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "ill_cond"

DEFAULT_JSONS = [
    RESULTS / "cfg01_n10_l30_d10_B128-8192.json",
    RESULTS / "cfg02_n20_l60_d10_B128-8192.json",
    RESULTS / "cfg03_n40_l120_d10_B128-8192.json",
]

# Marker per solver (matches the families used across the other figures).
MARKERS = {
    "cupiqp-dense": "o", "cupiqp-sparse": "P", "cupiqp-sparse-stacked": "p",
    "qpax": "s", "piqp-dense": ">", "piqp-sparse": "<",
    "cuclarabel": "^", "qoco-gpu": "X",
    "moreau": "D", "moreau-cudss": "D", "moreau-qdldl": "D",
    "moreau-stacked": "d",
}

_STACKED = ("cupiqp-sparse-stacked", "cuclarabel", "qoco-gpu",
            "moreau-stacked")
_CPU = ("piqp-dense", "piqp-sparse", "moreau-qdldl")


def _linestyle(name):
    """Formulation-encoding line style: solid = natively batched GPU
    (cuPIQP, qpax, moreau-cudss -- each family sits in its own panel, so
    solid never reads ambiguous here), dash-dot = CPU loop,
    dashed = stacked mega-QP."""
    if name in _STACKED:
        return "--"
    if name in _CPU:
        return "-."
    return "-"


def _linewidth(name):
    if name.startswith("cupiqp") and name not in _STACKED:
        return 2.0
    if name in _STACKED:
        return 1.3
    return 1.5


def _iters_max(rec):
    """Valid ``n_iter_max`` series (np.nan where missing/failed)."""
    v = np.asarray(rec.get("n_iter_max", []), dtype=float)
    v[v < 0] = np.nan
    return v


def _times(rec):
    """Valid ``solve_median`` / ``solve_stderr`` series (np.nan where
    missing/failed)."""
    med = np.asarray(rec.get("solve_median", []), dtype=float)
    err = np.asarray(rec.get("solve_stderr", []), dtype=float)
    med[med <= 0] = np.nan
    if err.size != med.size:
        err = np.zeros_like(med)
    return med, np.where(np.isfinite(err), np.abs(err), 0.0)


def _boxes(ax, per_qp, pos, color, face, width=0.5):
    data = [np.asarray(r, dtype=int) for r in per_qp]
    ok = [i for i, r in enumerate(data) if r.size]
    ax.boxplot([data[i] for i in ok], positions=np.asarray(pos)[ok],
               widths=width, showfliers=False, patch_artist=True, zorder=2,
               medianprops=dict(color=color, linewidth=2.2),
               boxprops=dict(facecolor=face, edgecolor=color, linewidth=1.8),
               whiskerprops=dict(color=color, linewidth=1.8),
               capprops=dict(color=color, linewidth=1.8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jsons", nargs="*", type=Path, default=None,
                    help="benchmark JSON files (default: the canonical "
                         "ill-cond configs)")
    args = ap.parse_args()
    paths = args.jsons or DEFAULT_JSONS

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import AutoMinorLocator

    use_tex = shutil.which("latex") is not None and shutil.which("dvipng") is not None
    plt.rcParams.update({
        "text.usetex": use_tex, "font.family": "serif",
        "font.serif": ["Computer Modern Roman"], "mathtext.fontset": "cm",
        "font.size": 19, "axes.labelsize": 19, "legend.fontsize": 16,
        "xtick.labelsize": 17, "ytick.labelsize": 17, "axes.linewidth": 1.1,
    })

    for jidx, jpath in enumerate(paths):
        d = json.loads(Path(jpath).read_text())
        results = d["results"]
        batch_sizes = d["batch_sizes"]
        pos = np.arange(len(batch_sizes))
        cmap = solver_color_map(d)

        fig, axes = plt.subplots(2, 3, figsize=(11.0, 8.2))
        (st_b, st_c, st_a) = axes[0]        # TOP row: solve time
        (it_b, it_c, it_a) = axes[1]        # BOTTOM row: iterations
        legend_specs = []

        # ================= BOTTOM ROW: iterations =========================
        # (a) every remaining solver's max iterations; only the
        # cupiqp-sparse and moreau-cudss families are omitted (shown in
        # detail in the family panels). cupiqp-dense and moreau-qdldl stay,
        # matching the solve-time row's "Others" panel.
        for name in cmap:                       # cmap preserves canonical order
            if (name in ("cupiqp-sparse", "cupiqp-sparse-stacked",
                         "moreau-cudss", "moreau", "moreau-stacked")
                    or name in ("qoco-gpu", "piqp-dense")):
                continue
            v = _iters_max(results[name])
            if np.all(np.isnan(v)):
                continue
            it_a.plot(pos, v, linestyle=_linestyle(name),
                      linewidth=_linewidth(name) if name not in _STACKED else 1.3,
                      marker=MARKERS.get(name, "o"), markersize=7.5,
                      markerfacecolor="none", markeredgewidth=1.7,
                      color=cmap[name], label=solver_label(name, tex=use_tex))

        # ONE shared y-range across the iteration row.
        span = []
        for name in cmap:
            v = _iters_max(results[name])
            span += [x for x in v if np.isfinite(x)]
        for nat in ("cupiqp-sparse", "moreau-cudss"):
            for row in results.get(nat, {}).get("n_iter_per_qp") or []:
                if row:
                    span += [min(row), max(row)]
        y_lo = (min(span) - 1.0) if span else 0.0
        y_hi = (max(span) + 1.0) if span else 1.0
        for ax in (it_a, it_b, it_c):
            ax.set_ylim(y_lo, y_hi + 0.05 * (y_hi - y_lo))
            ax.yaxis.set_minor_locator(AutoMinorLocator())

        # (b)/(c) native per-QP boxes + batched max + stacked max.
        for ax, nat, stk in (
                (it_b, "cupiqp-sparse", "cupiqp-sparse-stacked"),
                (it_c, "moreau-cudss", "moreau-stacked")):
            handles = []
            c_nat = cmap.get(nat, "k")
            per_qp = results.get(nat, {}).get("n_iter_per_qp")
            if per_qp:
                _boxes(ax, [r or [] for r in per_qp], pos, c_nat, "white")
                # Whiskers stop at 1.5 IQR (fliers suppressed), so the max
                # is drawn explicitly and connected.
                nat_max = [max(r) if r else np.nan for r in per_qp]
                nat_lw = 2.0 if nat.startswith("cupiqp") else 1.5
                nat_ls = "-"
                ax.plot(pos, nat_max, linestyle=nat_ls, linewidth=nat_lw,
                        marker="D", markersize=7.5, color=c_nat,
                        markeredgewidth=0, zorder=4)
                handles.append(Patch(facecolor="white", edgecolor=c_nat,
                                     linewidth=0.9,
                                     label="batched (per-problem)"))
                handles.append(Line2D([0], [0], linestyle=nat_ls,
                                      linewidth=nat_lw,
                                      marker="D", markersize=7.0, color=c_nat,
                                      markeredgewidth=0, label="batched"))
            c_stk = cmap.get(stk, "k")
            v = _iters_max(results.get(stk, {}))
            if v.size:
                ax.plot(pos, v, linestyle="--", linewidth=1.3,
                        marker=MARKERS.get(stk, "o"), markersize=8.0,
                        markerfacecolor="none", markeredgewidth=1.8,
                        color=c_stk, zorder=3)
                handles.append(Line2D([0], [0], linestyle="--", linewidth=1.3,
                                      marker=MARKERS.get(stk, "o"),
                                      markersize=8.0, markerfacecolor="none",
                                      markeredgewidth=1.8, color=c_stk,
                                      label="stacked"))
            # Skip the spec when this family has no data in the JSON (e.g.
            # the well-cond sweep has no moreau/stacked runs): fig.legend
            # with EMPTY handles would auto-collect every labeled artist of
            # the figure and draw a duplicate solver legend.
            if jidx == 0 and handles:
                # Column-major fill with ncol=2: col1 = [batched,
                # per-problem], col2 = [stacked]; negative columnspacing
                # pulls 'stacked' next to the short 'batched' entry.
                order = [1, 0, 2] if len(handles) == 3 else list(range(len(handles)))
                oh = [handles[i] for i in order]
                legend_specs.append((ax, oh, [h.get_label() for h in oh], -5.0))
        it_b.set_ylabel("Iterations")
        # Titles sit on the TOP (solve-time) row only; each applies to the
        # whole column.
        st_b.set_title(solver_label("cupiqp-sparse", tex=use_tex)
                       + "\n(native vs stacked)", fontsize=19, pad=8)
        st_c.set_title(solver_label("moreau-cudss", tex=use_tex)
                       + "\n(native vs stacked)", fontsize=19, pad=8)
        st_a.set_title("Others", fontsize=19, pad=8)

        # ================= BOTTOM ROW: solve time =========================
        def _series(ax, name, label=None, zorder=3):
            med, err = _times(results.get(name, {}))
            if not med.size or np.all(np.isnan(med)):
                return None
            ax.errorbar(pos, med, yerr=err,
                        linestyle=_linestyle(name), linewidth=_linewidth(name),
                        marker=MARKERS.get(name, "o"), markersize=7.5,
                        markerfacecolor="none", markeredgewidth=1.7,
                        color=cmap.get(name, "k"), label=label,
                        capsize=2, elinewidth=0.8, ecolor="#444444",
                        zorder=zorder)
            return med

        # (a) every remaining solver; cupiqp-dense and moreau-qdldl stay
        # here (no stacked counterpart of their own).
        for name in cmap:
            if (name in ("cupiqp-sparse", "cupiqp-sparse-stacked",
                         "moreau-cudss", "moreau", "moreau-stacked")
                    or name in ("qoco-gpu", "piqp-dense")):
                continue
            _series(st_a, name, label=solver_label(name, tex=use_tex))
        if jidx == 0:
            h_a, l_a = st_a.get_legend_handles_labels()
            if h_a:
                legend_specs.append((st_a, h_a, l_a, 0.7))

        # Shared log-y range across the time row.
        span = []
        for name in cmap:
            med, _ = _times(results.get(name, {}))
            span += [x for x in med if np.isfinite(x)]
        t_lo = min(span) / 1.4 if span else 1.0
        t_hi = max(span) * 1.4 if span else 10.0

        # (b)/(c) native batched vs stacked.
        for ax, nat, stk in ((st_b, "cupiqp-sparse", "cupiqp-sparse-stacked"),
                             (st_c, "moreau-cudss", "moreau-stacked")):
            _series(ax, nat, zorder=4)
            _series(ax, stk)
        for ax in (st_a, st_b, st_c):
            ax.set_yscale("log")
            ax.set_ylim(t_lo, t_hi)
        st_b.set_ylabel("Solve time (ms)")

        # ================= shared cosmetics ===============================
        for ax in axes.ravel():
            ax.set_xticks(pos)
            ax.set_xlim(-0.6, len(batch_sizes) - 0.4)
            ax.grid(axis="y", which="major", linestyle="-", linewidth=0.7,
                    color="0.75")
            ax.grid(axis="y", which="minor", linestyle="-", linewidth=0.45,
                    color="0.87")
            ax.tick_params(axis="y", which="minor", length=2)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        # Batch-size tick labels + x label only on the bottom row; the top
        # row shares the categorical x axis and stays label-free.
        for ax in axes[0]:
            ax.set_xticklabels([])
        for ax in axes[1]:
            ax.set_xticklabels([str(b) for b in batch_sizes], rotation=45,
                               ha="right", rotation_mode="anchor")
            ax.set_xlabel(r"Batch size $B$")

        fig.subplots_adjust(left=0.075, right=0.995, top=0.80, bottom=0.11,
                            wspace=0.15, hspace=0.12)
        # Legend band above the TOP row only (cfg01): family legends
        # centered above their column, the wide "Others" legend
        # right-aligned to its panel so it never overhangs the page. The
        # family legends were collected on the bottom (iteration) axes, so
        # remap each to the top-row axes of the same column for anchoring.
        _top_of_column = {it_b: st_b, it_c: st_c, it_a: st_a}
        for lax, lh, ll, csp in legend_specs:
            bb = _top_of_column.get(lax, lax).get_position()
            if lax is st_a:
                loc, anchor = "upper right", (bb.x1, 0.995)
            else:
                loc, anchor = "upper left", (bb.x0 - 0.025, 0.995)
            # The \textsc solver labels are wider than the old raw keys, so
            # the "Others" box (fontsize 14, not the rcParam 16) needs the
            # band's middle free: the family legends stack in ONE column.
            fig.legend(handles=lh, labels=ll,
                       ncol=2 if lax is st_a else 1,
                       frameon=False, borderpad=0.5,
                       handletextpad=0.3, columnspacing=csp,
                       handlelength=1.3, fontsize=14,
                       loc=loc, bbox_to_anchor=anchor)
        out_pdf = Path(jpath).with_name(Path(jpath).stem + "_combined_panels.pdf")
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure saved to {out_pdf}")


if __name__ == "__main__":
    main()
