#!/usr/bin/env python
"""Per-config 1x3 iteration panels from the benchmark JSON.

For EACH config JSON this draws one figure with three panels sharing the
batch-size x axis:

  (a) "cuPIQP-sparse (native vs stacked)": per-QP box plot of the natively
      batched run (``results["cupiqp-sparse"]["n_iter_per_qp"]``) with the
      batched run's per-batch-size MAX drawn as filled diamonds and the
      STACKED formulation's max iteration count (``cupiqp-sparse-stacked``)
      drawn as a line on top;
  (b) "Moreau-cuDSS (native vs stacked)": the same comparison for moreau. Only
      the cuDSS backend is drawn -- the KKT backend is assumed not to affect
      iteration counts (the CPU backends agree with it on cfg02/cfg03), so
      one representative series keeps the panel readable;
  (c) "Others": max iteration count vs batch size (``n_iter_max``) for every
      remaining solver (cupiqp-dense, qpax, moreau-qdldl, piqp-sparse,
      cuclarabel) -- the cupiqp-sparse and moreau-cudss families are already
      shown in detail in (a)/(b), so repeating their lines here would only
      clutter.

Colors follow the shared solve-time/throughput color profile (see
``solver_colors.solver_color_map``), so a solver has the same color here as
in every other figure of this benchmark.

Usage:
    python plot_iteration_panels.py                       # canonical configs
    python plot_iteration_panels.py results/ill_cond/cfgXX.json ...

Writes ``<json-stem>_iteration_panels.pdf`` next to each JSON plus a combined
``iteration_panels.log`` stats table. No PNG and no CSV are written by design.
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


def _iters_max(rec):
    """Valid ``n_iter_max`` series (np.nan where missing/failed)."""
    v = np.asarray(rec.get("n_iter_max", []), dtype=float)
    v[v < 0] = np.nan
    return v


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

    log_lines = []

    def emit(s=""):
        log_lines.append(s)
        print(s)

    for jidx, jpath in enumerate(paths):
        d = json.loads(Path(jpath).read_text())
        results = d["results"]
        batch_sizes = d["batch_sizes"]
        pos = np.arange(len(batch_sizes))
        cmap = solver_color_map(d)

        fig, (ax_b, ax_c, ax_a) = plt.subplots(1, 3, figsize=(11.0, 4.5))
        legend_specs = []

        # ---- (a) max iterations -----------------------------------------
        # Only the cupiqp-sparse and moreau-cudss families are OMITTED
        # here: their batched-vs-stacked iteration behavior is what panels
        # (b)/(c) show in detail. cupiqp-dense and moreau-qdldl stay -- they
        # have no stacked counterpart of their own.
        for name in cmap:                       # cmap preserves canonical order
            if (name in ("cupiqp-sparse", "cupiqp-sparse-stacked",
                         "moreau-cudss", "moreau", "moreau-stacked")
                    or name in ("qoco-gpu", "piqp-dense")):
                continue
            v = _iters_max(results[name])
            if np.all(np.isnan(v)):
                continue
            # Line style encodes the formulation: solid = natively batched,
            # dashed = stacked mega-QP, dash-dot = CPU per-problem loop.
            if name in ("cupiqp-sparse-stacked", "cuclarabel",
                        "qoco-gpu", "moreau-stacked"):
                ls = "--"
            elif name in ("piqp-dense", "piqp-sparse", "moreau-qdldl"):
                ls = "-."
            else:
                ls = "-"
            ax_a.plot(pos, v, linestyle=ls,
                      linewidth=1.3 if ls == "--" else 1.5,
                      marker=MARKERS.get(name, "o"), markersize=7.5,
                      markerfacecolor="none", markeredgewidth=1.7,
                      color=cmap[name], label=solver_label(name, tex=use_tex))
        ax_a.set_title("Others", fontsize=19, pad=8)
        if jidx == 0:
            h_a, l_a = ax_a.get_legend_handles_labels()
            if h_a:
                legend_specs.append((ax_a, h_a, l_a, 0.7))

        # ---- (b)/(c) native boxes + stacked max line -------------------
        # ONE shared y-range across all three panels of the config: panel
        # (a)'s per-solver maxima (qpax's fixed budget usually sets the top)
        # plus the per-QP distributions drawn in (b)/(c).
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
        ax_a.set_ylim(y_lo, y_hi + 0.05 * (y_hi - y_lo))

        for ax, nats, stk, ttl in (
                (ax_b, [("cupiqp-sparse", "batched", 0.0)],
                 "cupiqp-sparse-stacked",
                 solver_label("cupiqp-sparse", tex=use_tex)),
                (ax_c, [("moreau-cudss", "batched", 0.0)],
                 "moreau-stacked",
                 solver_label("moreau-cudss", tex=use_tex))):
            handles = []
            for nat, nlbl, offs in nats:
                c_nat = cmap.get(nat, "k")
                per_qp = results.get(nat, {}).get("n_iter_per_qp")
                if not per_qp:
                    continue
                width = 0.5 if offs == 0.0 else 0.30
                _boxes(ax, [r or [] for r in per_qp], pos + offs, c_nat,
                       "white", width)
                # Batched max per batch size: the box whiskers stop at 1.5 IQR
                # (fliers suppressed), so the max is drawn explicitly.
                nat_max = [max(r) if r else np.nan for r in per_qp]
                nat_lw = 2.0 if nat.startswith("cupiqp") else 1.5
                nat_ls = "-"
                ax.plot(pos + offs, nat_max, linestyle=nat_ls,
                        linewidth=nat_lw,
                        marker="D", markersize=7.5, color=c_nat,
                        markeredgewidth=0, zorder=4)
                handles.append(Patch(facecolor="white", edgecolor=c_nat,
                                     linewidth=0.9,
                                     label=f"{nlbl} (per-problem)"))
                handles.append(Line2D([0], [0], linestyle=nat_ls,
                                      linewidth=nat_lw,
                                      marker="D", markersize=7.0, color=c_nat,
                                      markeredgewidth=0,
                                      label=f"{nlbl}"))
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
            ax.set_title(f"{ttl}\n(native vs stacked)", fontsize=19, pad=8)
            ax.set_ylim(y_lo, y_hi + 0.05 * (y_hi - y_lo))
            # Skip the spec when this family has no data in the JSON (e.g.
            # the well-cond sweep has no moreau/stacked runs): fig.legend
            # with EMPTY handles would auto-collect every labeled artist of
            # the figure and draw a duplicate solver legend.
            if jidx == 0 and handles:
                # Column-major fill with ncol=2: col1 = [batched,
                # per-problem], col2 = [stacked] -> visual row 1 is the two
                # compact line entries, row 2 the wide box entry.
                order = [1, 0, 2] if len(handles) == 3 else list(range(len(handles)))
                oh = [handles[i] for i in order]
                # negative columnspacing pulls the 'stacked' column left
                # into the whitespace after the short 'batched' entry (the
                # column width is set by the wide per-problem row below).
                legend_specs.append((ax, oh, [h.get_label() for h in oh], -5.0))

        ax_b.set_ylabel("Iterations")
        for ax in (ax_a, ax_b, ax_c):
            ax.set_xticks(pos)
            ax.set_xticklabels([str(b) for b in batch_sizes], rotation=45,
                               ha="right", rotation_mode="anchor")
            ax.set_xlim(-0.6, len(batch_sizes) - 0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(axis="y", which="major", linestyle="-", linewidth=0.7,
                    color="0.75")
            ax.grid(axis="y", which="minor", linestyle="-", linewidth=0.45,
                    color="0.87")
            ax.tick_params(axis="y", which="minor", length=2)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_xlabel(r"Batch size $B$")

        fig.subplots_adjust(left=0.065, right=0.995, top=0.58, bottom=0.20,
                            wspace=0.15)
        # Place the collected legends in FIGURE coordinates: one box centered
        # above each panel, all TOPS aligned at the same height, with an
        # explicit margin above the panel titles.
        for lax, lh, ll, csp in legend_specs:
            bb = lax.get_position()
            if lax is ax_a:
                # The "Others" legend carries wide solver-name entries; a
                # centered box would overhang the figure and change the
                # page width relative to the no-legend configs.
                loc, anchor = "upper right", (bb.x1, 0.995)
            else:
                loc, anchor = "upper left", (bb.x0 - 0.025, 0.995)
            # The \textsc solver labels are wider than the old raw keys, so
            # the "Others" box (fontsize 14, not the rcParam 16) needs the
            # band's middle free: the family legends stack in ONE column.
            fig.legend(handles=lh, labels=ll,
                       ncol=2 if lax is ax_a else 1,
                       frameon=False, borderpad=0.5,
                       handletextpad=0.3, columnspacing=csp,
                       handlelength=1.3, fontsize=14,
                       loc=loc, bbox_to_anchor=anchor)
        out_pdf = Path(jpath).with_name(Path(jpath).stem + "_iteration_panels.pdf")
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure saved to {out_pdf}")

        # ---- stats table ------------------------------------------------
        emit(f"\n[{Path(jpath).stem}]  max iterations per batch size")
        emit(f"{'solver':>22} | " + " ".join(f"{b:>6}" for b in batch_sizes))
        for name in cmap:
            v = _iters_max(results[name])
            emit(f"{name:>22} | " + " ".join(
                f"{v[i]:>6.0f}" if i < v.size and np.isfinite(v[i]) else f"{'--':>6}"
                for i in range(len(batch_sizes))))

    out_log = (Path(paths[0]).parent / "iteration_panels.log")
    out_log.write_text("\n".join(log_lines) + "\n")
    print(f"\nwrote {out_log}")


if __name__ == "__main__":
    main()
