"""
Plot the polytope-projection BACKWARD benchmark JSON.

Produces four figures next to the JSON. Throughout, colour encodes the backend
(cuPIQP-dense blue, cuPIQP-sparse orange, qpax green); a backend's exact and
gradient-smoothing (``-smooth``) variants share the same colour and are told
apart by hatching (exact plain, smoothed hatched):

  1. ``{prefix}_fwd_bwd_time.pdf`` -- grouped bars of the total (end-to-end)
     time, one bar per (solver, B), linear y. For the cuPIQP solvers the bar is
     split by transparency: an opaque forward() segment with the translucent
     backward() segment stacked on top, so the total height is forward+backward
     and the backward share reads off the translucent cap. qpax is NOT split
     (its smoothing runs inside the custom-VJP forward rule, so the forward /
     backward split is not comparable to cuPIQP's); it is drawn as a single
     solid bar of the total time. moreau's backward segment is a FULL DATA
     backward (its API computes dP/dq/dA/db with no dq-only path; the
     benchmark keeps dq) -- more work than cuPIQP's grad_c-only adjoint, so
     the moreau backward share must not be read as a like-for-like grad_c
     comparison.
  2. ``{prefix}_grad_iter.pdf`` -- two panels sharing the batch-size x axis.
     Top: the grad_c relative Frobenius error vs the cuPIQP-dense reference
     sharing each solver's relaxation -- exact vs cupiqp-dense, smoothed vs
     cupiqp-dense-smooth (log scale). Bottom: the max IPM iteration count per
     (solver, B).
  3. ``{prefix}_backward_time.pdf`` -- grouped bars of the backward (gradient)
     time alone for the cuPIQP solvers only (dense / sparse, each exact and
     smoothed), log y. Isolates the cost of differentiation and the extra
     relaxed-KKT Newton work the ``-smooth`` variants do in backward(). qpax is
     excluded because its backward column is not the same decomposition.
  4. ``{prefix}_exact_grad_error.pdf`` -- cross-family correctness check of the
     EXACT gradient (log y): relative Frobenius error of qpax's grad_c against
     cuPIQP-dense and against cuPIQP-sparse, vs batch size. cuPIQP and qpax are
     independent implementations of the exact KKT differentiation, so their
     agreement validates both. Written only when the qpax exact data is present.

Usage:
    python plot_results.py results/benchmark_projection_backward.json
    python plot_results.py results/smoke.json --no-show
"""
import argparse
import json
from pathlib import Path

import numpy as np


# Exact/smoothed variants are paired per backend: dense (exact, smoothed),
# sparse (exact, smoothed), qpax (exact, smoothed), moreau (exact, smoothed).
# The grouped bars follow this order so each backend's pair sits together.
SOLVER_NAMES = ["cupiqp-dense", "cupiqp-dense-smooth",
                "cupiqp-sparse", "cupiqp-sparse-smooth",
                "qpax", "qpax-smooth",
                "moreau", "moreau-smooth"]

# Colour encodes the backend: a solver and its gradient-smoothing variant share
# ONE colour, and are told apart by hatching instead (see ``_solver_hatch``).
_PLOT_COLORS = {
    "cupiqp-dense":         "#1f77b4",   # tab:blue
    "cupiqp-dense-smooth":  "#1f77b4",
    "cupiqp-sparse":        "#ff7f0e",   # tab:orange
    "cupiqp-sparse-smooth": "#ff7f0e",
    "qpax":                 "#2ca02c",   # tab:green
    "qpax-smooth":          "#2ca02c",
    "moreau":               "#d62728",   # tab:red
    "moreau-smooth":        "#d62728",
}
_PLOT_MARKERS = {
    "cupiqp-dense":         "o",
    "cupiqp-dense-smooth":  "D",
    "cupiqp-sparse":        "P",
    "cupiqp-sparse-smooth": "X",
    "qpax":                 "s",
    "qpax-smooth":          "*",
    "moreau":               "v",
    "moreau-smooth":        "^",
}
_ALPHA = 1.0

# Hatch pattern for the smoothed variant; exact variants are drawn plain.
# _HATCH_SMOOTH = "//"
_HATCH_SMOOTH = "////"


def _is_smooth(name: str) -> bool:
    """True for the gradient-smoothing variant of a solver (``*-smooth``)."""
    return name.endswith("-smooth")


def _solver_hatch(name: str):
    """Hatch for the smoothed variant (``///``), None for the exact one."""
    return _HATCH_SMOOTH if _is_smooth(name) else None


_BACKEND_COLORS = {
    "cupiqp-dense":  "#1f77b4",   # blue
    "cupiqp-sparse": "#ff7f0e",   # orange
    "qpax":          "#2ca02c",   # green
    "moreau":        "#d62728",   # red
}
_BACKEND_MARKERS = {
    "cupiqp-dense":  "o",
    "cupiqp-sparse": "s",
    "qpax":          "^",
    "moreau":        "v",
}
_BACKEND_LABELS = {
    "cupiqp-dense":  "cuPIQP-dense",
    "cupiqp-sparse": "cuPIQP-sparse",
    "qpax":          "qpax",
    "moreau":        "moreau",
}


def _backend_of(name: str) -> str:
    """Backend a solver belongs to (drops the ``-smooth`` suffix)."""
    return name[:-len("-smooth")] if _is_smooth(name) else name


def _solver_color(name: str) -> str:
    return _BACKEND_COLORS.get(_backend_of(name), "k")


def _solver_marker(name: str) -> str:
    return _BACKEND_MARKERS.get(_backend_of(name), "o")


def _solver_linestyle(name: str) -> str:
    """Solid for exact, dashed for the smoothed variant."""
    return "--" if _is_smooth(name) else "-"


def _is_qpax(name: str) -> bool:
    """True for the qpax solvers (``qpax`` / ``qpax-smooth``).

    qpax performs its relaxed-KKT smoothing inside the custom-VJP *forward*
    rule, so the benchmark's "forward" column already contains backward-prep
    work and the forward/backward split is not comparable to cuPIQP's.
    """
    return name.startswith("qpax")


def _display_label(name: str) -> str:
    """Legend label: ``solver (smoothed)`` for ``*-smooth``, else ``solver (exact)``."""
    if _is_smooth(name):
        return f"{name[:-len('-smooth')]} (smoothed)"
    return f"{name} (exact)"


def _legend_rowmajor(handles, labels, ncol):
    """Reorder (handles, labels) so a column-major legend reads row-major.

    matplotlib fills a multi-column legend column-by-column. Pass the items in
    the order you want them to READ left-to-right, top-to-bottom and this maps
    them to the order matplotlib needs so the first ``ncol`` items land on the
    top row, the next on the second row, etc.
    """
    import numpy as _np
    n = len(handles)
    nrow = int(_np.ceil(n / ncol)) if n else 1
    order = []
    for c in range(ncol):
        for r in range(nrow):
            idx = r * ncol + c
            if idx < n:
                order.append(idx)
    return [handles[i] for i in order], [labels[i] for i in order]


def _active_solvers(results, key):
    ordered = list(SOLVER_NAMES) + [k for k in results if k not in SOLVER_NAMES]
    return [name for name in ordered
            if name in results
            and not np.all(np.isnan(np.array(results[name][key], dtype=float)))]


def plot_results(results, batch_sizes, params, out_dir: Path, prefix: str,
                 show: bool = True):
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
        "hatch.linewidth": 0.7,
    })

    out_dir.mkdir(parents=True, exist_ok=True)

    active = _active_solvers(results, "backward_median")
    n_solvers = max(len(active), 1)
    n_groups = len(batch_sizes)
    bar_width = 0.8 / n_solvers
    group_centers = np.arange(n_groups, dtype=np.float64)

    # ---- Figure 1: total-time grouped bars (cuPIQP forward/backward split) ----
    # One bar per (solver, B), linear y, total = forward + backward. For the
    # cuPIQP solvers the forward segment is opaque and the backward segment is
    # stacked translucently on top, so the total height is the end-to-end time
    # and the translucent cap is the backward share. qpax is drawn as a single
    # solid bar of its total time (its smoothing lives in the forward rule, so a
    # forward/backward split would not be comparable to cuPIQP's).
    import matplotlib.lines as mlines
    from matplotlib.patches import Patch
    from matplotlib.ticker import AutoMinorLocator

    fig_w = max(10.0, min(12.0, 1.0 * n_groups + 2.5))
    fig1, ax_t = plt.subplots(figsize=(fig_w, 5.0))

    _FS_LABEL, _FS_TICK, _FS_LEGEND = 18, 16, 13
    _ALPHA_FWD, _ALPHA_BWD = 1.0, 0.4
    _bar_edge = dict(edgecolor="white", linewidth=0.5)

    max_total = 0.0
    for i, name in enumerate(active):
        fwd = np.nan_to_num(np.array(results[name]["forward_median"], dtype=np.float64))
        bwd = np.nan_to_num(np.array(results[name]["backward_median"], dtype=np.float64))
        offset = (i - (n_solvers - 1) / 2.0) * bar_width
        x = group_centers + offset
        color = _PLOT_COLORS.get(name, "k")
        hatch = _solver_hatch(name)
        if _is_qpax(name):
            # Single solid bar: total (forward + backward) only.
            ax_t.bar(x, fwd + bwd, bar_width, color=color, alpha=_ALPHA_FWD,
                     hatch=hatch, **_bar_edge)
        else:
            # Opaque forward base + translucent backward cap (stacked to total).
            ax_t.bar(x, fwd, bar_width, color=color, alpha=_ALPHA_FWD,
                     hatch=hatch, **_bar_edge)
            ax_t.bar(x, bwd, bar_width, bottom=fwd, color=color,
                     alpha=_ALPHA_BWD, hatch=hatch, **_bar_edge)
        max_total = max(max_total, float(np.nanmax(fwd + bwd)) if (fwd + bwd).size else 0.0)

    ax_t.set_ylabel(r"Total time (ms)", fontsize=_FS_LABEL)
    ax_t.set_xlabel(r"Batch size $B$", fontsize=_FS_LABEL)
    ax_t.tick_params(labelsize=_FS_TICK)
    ax_t.set_xticks(group_centers)
    ax_t.set_xticklabels([str(B) for B in batch_sizes])
    # Denser y grid: labelled major lines plus finer minor lines between them.
    ax_t.yaxis.set_minor_locator(AutoMinorLocator(4))
    ax_t.grid(True, axis="y", which="major", alpha=0.45, linewidth=0.8)
    ax_t.grid(True, axis="y", which="minor", alpha=0.22, linewidth=0.6)
    ax_t.tick_params(axis="y", which="minor", length=3)
    ax_t.set_axisbelow(True)
    ax_t.spines["right"].set_visible(False)
    ax_t.spines["top"].set_visible(False)
    # Headroom for the two stacked legends sitting in the (empty) upper-left.
    ax_t.set_ylim(0.0, max_total * 1.65 if max_total > 0 else 1.0)

    # Three factored legend keys instead of one entry per combination: the
    # figure encodes three independent channels, so the legend has exactly three
    # parts -- solver (colour), gradient (hatch), timing (transparency).
    _present_backends = []
    for n in active:
        b = _backend_of(n)
        if b not in _present_backends:
            _present_backends.append(b)
    _solver_handles = [Patch(facecolor=_BACKEND_COLORS[b], edgecolor="white",
                             label=_BACKEND_LABELS[b]) for b in _present_backends]
    _grad_handles = [
        Patch(facecolor="0.5", edgecolor="white", label="exact"),
        Patch(facecolor="0.5", edgecolor="white", hatch=_HATCH_SMOOTH,
              label="smoothed"),
    ]
    _timing_handles = [
        Patch(facecolor="0.35", alpha=_ALPHA_FWD, edgecolor="white",
              label="forward"),
        Patch(facecolor="0.35", alpha=_ALPHA_BWD, edgecolor="white",
              label="backward"),
    ]
    _key_kw = dict(loc="upper left", ncol=1, frameon=False, fontsize=_FS_LEGEND,
                   handletextpad=0.5, handlelength=1.4,
                   labelspacing=0.3, borderaxespad=0.3)
    _leg_s = ax_t.legend(handles=_solver_handles,
                         bbox_to_anchor=(0.0, 1.0), **_key_kw)
    ax_t.add_artist(_leg_s)
    _leg_g = ax_t.legend(handles=_grad_handles,
                         bbox_to_anchor=(0.26, 1.0), **_key_kw)
    ax_t.add_artist(_leg_g)
    ax_t.legend(handles=_timing_handles,
                bbox_to_anchor=(0.46, 1.0), **_key_kw)

    out_pdf = out_dir / f"{prefix}_fwd_bwd_time.pdf"
    fig1.tight_layout()
    fig1.savefig(out_pdf, bbox_inches="tight")
    print(f"Figure saved to {out_pdf}")

    # ---- Figure 1b: gradient error + iteration count (separate figure) ----
    # Marker = backend, colour = backend; filled = exact, hollow = smoothed.
    _backends = []
    for name in active:
        b = _backend_of(name)
        if b not in _backends:
            _backends.append(b)
    fig_gi, (ax_err, ax_iter) = plt.subplots(
        2, 1, sharex=True, figsize=(fig_w, 6.2),
        gridspec_kw=dict(height_ratios=[1.0, 0.8]), constrained_layout=True)

    def _scatter_solver(ax, x, y, name, s=44):
        filled = not _is_smooth(name)
        ax.scatter(x, y, marker=_solver_marker(name), s=s, alpha=_ALPHA,
                   facecolors=(_solver_color(name) if filled else "none"),
                   edgecolors=_solver_color(name), linewidths=1.3)

    # grad error (relative Frobenius vs the matched-relaxation reference).
    for i, name in enumerate(active):
        err = np.array(results[name].get("grad_fro_rel", [np.nan] * n_groups),
                       dtype=np.float64)
        err_plot = np.where(err > 0, err, np.nan)   # reference (0) hidden on log
        offset = (i - (n_solvers - 1) / 2.0) * bar_width
        _scatter_solver(ax_err, group_centers + offset, err_plot, name)
    ax_err.set_yscale("log")
    ax_err.set_ylabel(r"grad rel.\ err")
    ax_err.grid(True, axis="both", which="major", alpha=0.4)
    ax_err.grid(True, axis="y", which="minor", alpha=0.2)
    ax_err.set_axisbelow(True)
    ax_err.spines["right"].set_visible(False)
    ax_err.spines["top"].set_visible(False)

    # iteration count (max IPM iters over the batch).
    for i, name in enumerate(active):
        it = np.array(results[name].get("n_iter_max", [np.nan] * n_groups),
                      dtype=np.float64)
        it_plot = np.where(it >= 0, it, np.nan)
        offset = (i - (n_solvers - 1) / 2.0) * bar_width
        _scatter_solver(ax_iter, group_centers + offset, it_plot, name)
    ax_iter.set_ylabel(r"iters")
    ax_iter.set_xlabel(r"Batch size")
    ax_iter.set_xticks(group_centers)
    ax_iter.set_xticklabels([str(B) for B in batch_sizes])
    ax_iter.grid(True, axis="both", which="major", alpha=0.4)
    ax_iter.set_axisbelow(True)
    ax_iter.spines["right"].set_visible(False)
    ax_iter.spines["top"].set_visible(False)
    _it_all = np.array([
        np.array(results[name].get("n_iter_max", [np.nan] * n_groups),
                 dtype=np.float64)
        for name in active], dtype=np.float64)
    if _it_all.size and np.isfinite(_it_all).any():
        _it_max = float(np.nanmax(np.where(_it_all >= 0, _it_all, np.nan)))
        ax_iter.set_ylim(0, _it_max * 1.15 if _it_max > 0 else 1.0)

    # Legends above: backend colours (left) + exact/smoothed fill key (right).
    _gi_backend = [mlines.Line2D([], [], color=_BACKEND_COLORS[b],
                                 marker=_BACKEND_MARKERS[b], linestyle="none",
                                 markersize=6, label=_BACKEND_LABELS[b])
                   for b in _backends]
    _gi_fill = [
        mlines.Line2D([], [], color="0.3", marker="o", linestyle="none",
                      markersize=6, label="exact"),
        mlines.Line2D([], [], color="0.3", marker="o", linestyle="none",
                      markerfacecolor="none", markersize=6, label="smoothed"),
    ]
    _leg_gi = ax_err.legend(handles=_gi_backend, loc="lower left",
                            bbox_to_anchor=(0.0, 1.01), ncol=len(_gi_backend),
                            frameon=False, fontsize=22, columnspacing=1.2,
                            handletextpad=0.4, borderaxespad=0.0)
    ax_err.add_artist(_leg_gi)
    ax_err.legend(handles=_gi_fill, loc="lower right", bbox_to_anchor=(1.0, 1.01),
                  ncol=2, frameon=False, fontsize=22, columnspacing=1.2,
                  handletextpad=0.4, borderaxespad=0.0)

    out_pdf_gi = out_dir / f"{prefix}_grad_iter.pdf"
    fig_gi.savefig(out_pdf_gi, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_gi}")

    # ---- Figure 2: cuPIQP backward-time grouped bars -------------------
    # The backward (gradient) pass alone, cuPIQP solvers only, one bar per
    # (solver, B): dense / sparse, each exact and smoothed, the exact/smoothed
    # pair side by side. This isolates the cost of differentiation and the extra
    # relaxed-KKT Newton work the smoothed variants do in backward(). qpax is
    # excluded because its backward column is not the same decomposition.
    cupiqp_active = [n for n in active if not _is_qpax(n)]
    n_c = max(len(cupiqp_active), 1)
    bar_width_c = 0.8 / n_c

    fig_bwd, ax_b = plt.subplots(figsize=(fig_w, 4.6))
    _bar_kw = dict(edgecolor="white", linewidth=0.6, alpha=_ALPHA)
    _err_kw = dict(capsize=2, lw=0.8, ecolor="#444444")
    for i, name in enumerate(cupiqp_active):
        bwd = np.array(results[name]["backward_median"], dtype=np.float64)
        bse = np.array(results[name]["backward_stderr"], dtype=np.float64)
        offset = (i - (n_c - 1) / 2.0) * bar_width_c
        ax_b.bar(group_centers + offset, bwd, bar_width_c,
                 yerr=np.where(np.isfinite(bse), np.abs(bse), 0.0),
                 color=_PLOT_COLORS.get(name, "k"), label=name,
                 hatch=_solver_hatch(name), error_kw=_err_kw, **_bar_kw)
    ax_b.set_yscale("log")
    ax_b.set_ylabel(r"Backward time (ms)")
    ax_b.set_xlabel(r"Batch size $B$")
    ax_b.set_xticks(group_centers)
    ax_b.set_xticklabels([str(B) for B in batch_sizes])
    ax_b.grid(True, axis="y", which="major", alpha=0.45, linewidth=0.8)
    ax_b.grid(True, axis="y", which="minor", alpha=0.22, linewidth=0.6)
    ax_b.tick_params(axis="y", which="minor", length=3)
    ax_b.set_axisbelow(True)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["top"].set_visible(False)
    # Log-axis headroom so the two legend keys clear the bars.
    _lo_b, _hi_b = ax_b.get_ylim()
    ax_b.set_ylim(_lo_b, _hi_b * 6.0)
    # Two factored keys (this figure is cuPIQP-only, backward-only): solver
    # (colour) and gradient (hatch). No timing key -- it is all backward.
    _cb_backends = []
    for n in cupiqp_active:
        b = _backend_of(n)
        if b not in _cb_backends:
            _cb_backends.append(b)
    _cb_solver_handles = [Patch(facecolor=_BACKEND_COLORS[b], edgecolor="white",
                                label=_BACKEND_LABELS[b]) for b in _cb_backends]
    _cb_grad_handles = [
        Patch(facecolor="0.5", edgecolor="white", label="exact"),
        Patch(facecolor="0.5", edgecolor="white", hatch=_HATCH_SMOOTH,
              label="smoothed"),
    ]
    _cb_key_kw = dict(loc="upper left", ncol=1, frameon=False, fontsize=12,
                      handletextpad=0.5, handlelength=1.4,
                      labelspacing=0.3, borderaxespad=0.3)
    _leg_cs = ax_b.legend(handles=_cb_solver_handles,
                          bbox_to_anchor=(0.0, 1.0), **_cb_key_kw)
    ax_b.add_artist(_leg_cs)
    ax_b.legend(handles=_cb_grad_handles,
                bbox_to_anchor=(0.30, 1.0), **_cb_key_kw)
    out_pdf_b = out_dir / f"{prefix}_backward_time.pdf"
    fig_bwd.savefig(out_pdf_b, bbox_inches="tight")
    print(f"Figure saved to {out_pdf_b}")

    # ---- Figure 3: exact-gradient cross-family error -------------------
    # cuPIQP and qpax are independent implementations of the exact KKT
    # differentiation, so comparing qpax's exact gradient to each cuPIQP exact
    # backend is a genuine correctness cross-check (unlike the dense-vs-sparse
    # gap, which is one implementation against itself). Two curves vs batch
    # size, log y: relative Frobenius error of qpax's grad_c against
    # cuPIQP-dense and against cuPIQP-sparse. Written only when the qpax exact
    # data is present in the JSON.
    _q = results.get("qpax", {})
    _cross = {
        "cupiqp-dense": np.array(_q.get("grad_vs_cupiqp_dense",
                                        [np.nan] * n_groups), dtype=np.float64),
        "cupiqp-sparse": np.array(_q.get("grad_vs_cupiqp_sparse",
                                         [np.nan] * n_groups), dtype=np.float64),
    }
    if any(np.isfinite(v).any() for v in _cross.values()):
        fig_x, ax_x = plt.subplots(figsize=(fig_w, 4.6))
        # The two cuPIQP backends produce essentially the same gradient, so the
        # two curves nearly coincide. Distinct linestyle + marker fill (dense:
        # solid, filled; sparse: dashed, hollow) keep both readable on overlap.
        _cross_style = {
            "cupiqp-dense":  dict(linestyle="-", fill=True, zorder=3),
            "cupiqp-sparse": dict(linestyle="--", fill=False, zorder=4),
        }
        for ref_name, err in _cross.items():
            err_plot = np.where(err > 0, err, np.nan)
            st = _cross_style[ref_name]
            color = _BACKEND_COLORS[ref_name]
            ax_x.plot(group_centers, err_plot, color=color,
                      marker=_BACKEND_MARKERS[ref_name], linestyle=st["linestyle"],
                      linewidth=1.8, markersize=9,
                      markerfacecolor=(color if st["fill"] else "white"),
                      markeredgecolor=color, markeredgewidth=1.3,
                      zorder=st["zorder"],
                      label=rf"qpax vs {_BACKEND_LABELS[ref_name]}")
        ax_x.set_yscale("log")
        ax_x.set_ylabel(r"Exact grad.\ rel.\ error")
        ax_x.set_xlabel(r"Batch size $B$")
        ax_x.set_xticks(group_centers)
        ax_x.set_xticklabels([str(B) for B in batch_sizes])
        ax_x.grid(True, axis="both", which="major", alpha=0.45, linewidth=0.8)
        ax_x.grid(True, axis="y", which="minor", alpha=0.22, linewidth=0.6)
        ax_x.tick_params(axis="y", which="minor", length=3)
        ax_x.set_axisbelow(True)
        ax_x.spines["right"].set_visible(False)
        ax_x.spines["top"].set_visible(False)
        ax_x.legend(loc="best", frameon=False, fontsize=_FS_LEGEND)
        out_pdf_x = out_dir / f"{prefix}_exact_grad_error.pdf"
        fig_x.tight_layout()
        fig_x.savefig(out_pdf_x, bbox_inches="tight")
        print(f"Figure saved to {out_pdf_x}")

    if show:
        plt.show()


def load_json(path: Path):
    payload = json.loads(path.read_text())
    return payload["results"], payload["batch_sizes"], payload["params"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_path", type=Path,
                   help="Path to a JSON written by benchmark_projection_backward.py.")
    p.add_argument("--no-show", action="store_true",
                   help="Skip plt.show() (useful for headless runs).")
    args = p.parse_args()

    results, batch_sizes, params = load_json(args.json_path)
    plot_results(results, batch_sizes, params,
                 out_dir=args.json_path.parent, prefix=args.json_path.stem,
                 show=not args.no_show)
