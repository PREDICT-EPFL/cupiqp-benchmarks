#!/usr/bin/env python
r"""Iteration-count distributions: native batching vs stacked block-diagonal QPs.

For a natively batched solver every QP follows its own interior-point
trajectory, so the batch's iteration count is only the *maximum* over its
members, ``N_native = max_j N_{j,B}``. A stacked (block-diagonal) formulation
shares one set of global step lengths / barrier / centering parameters and one
convergence status across all members, and can therefore need *more* iterations
than even the hardest QP in the corresponding native batch:

    N_stacked > max_j N_{j,B}.

This reads the benchmark result JSONs produced by ``benchmark_projection.py``
(which now stores, per batch size, the natively batched cuPIQP PER-QP iteration
counts in ``results["cupiqp-sparse"]["n_iter_per_qp"]`` alongside the aggregate
``n_iter_max`` of every solver). Native max and every stacked count therefore
come from the SAME problem pool at the SAME tolerance -- exactly what the
comparison requires.

For each problem configuration (a JSON, selected by its ``(n, n_inequalities)``)
and batch size ``B`` it draws:

  * a narrow box plot of the native ``cupiqp-sparse`` per-QP iteration counts
    (median + IQR; outlier fliers suppressed -- the max is drawn explicitly),
  * a black diamond at the native maximum ``max_j N_{j,B}``,
  * a filled circle at ``cupiqp-sparse-stacked`` -- the PRIMARY controlled
    comparison (same IP algorithm and sparse backend as the native run),
  * an open up-triangle at ``cuclarabel``        -- supplementary,
  * an open down-triangle at ``qoco-gpu``        -- supplementary,
  * an open diamond at ``moreau``          -- supplementary (natively
    batched like cuPIQP, so its count is the max over the batch's own
    trajectories, not a stacked coupling count),
  * an open thin diamond at ``moreau-stacked`` -- supplementary; the
    stacked counterpart of moreau, so together they give a second
    same-algorithm native-vs-stacked pair.

Output (per the paper's request):
  * ``iteration_distribution_native_vs_stacked.pdf``  (vector, for LaTeX)
  * ``iteration_statistics_native_vs_stacked.log``    (stats table + validation;
    also echoed to the console)

No PNG and no CSV are written by design.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Panels are DATA-DRIVEN: which (n, n_inequalities) configs appear -- and in
# what order -- comes from the JSONs found on disk, or from an explicit ordered
# list handed in via --configs (the benchmark sweep passes its own config list,
# so the figure always mirrors what was actually run). Nothing here is
# hard-coded. Panel letters are generated to match however many configs appear.
def _panel_letter(i: int) -> str:
    """Return the panel tag '(a)', '(b)', ... for panel index ``i``."""
    return f"({chr(ord('a') + i)})" if 0 <= i < 26 else f"({i + 1})"

# JSON solver keys.
NATIVE_KEY = "cupiqp-sparse"
STACKED_PRIMARY = "cupiqp-sparse-stacked"
STACKED_SECONDARY = ["cuclarabel", "qoco-gpu", "moreau-stacked"]
# Natively batched solvers drawn as supplementary max-over-batch lines (their
# counts are per-QP maxima like the native cuPIQP diamond, NOT stacked
# coupling counts).
BATCHED_SECONDARY = ["moreau"]

# Canonical solver order used to assign per-solver colors. This MUST mirror the
# SOLVER_NAMES list in plot_results.py / plot_results_lineplot.py (NOT the one
# in benchmark_projection.py -- the plotters deliberately reorder: batched GPU
# solvers first, CPU baselines next, and the block-diagonal "stacked" solvers
# LAST). Colors are matplotlib's default-cycle color at each solver's index
# among those actually present (non-all-NaN solve_median) in a config's JSON, so
# every solver here gets exactly the color it has in the solve-time / throughput
# figures. Absent entries (e.g. moreau, qoco-gpu) are simply skipped.
SOLVER_NAMES_CANON = ["cupiqp-dense", "cupiqp-sparse", "qpax", "moreau",
                      "piqp-dense", "piqp-sparse", "cupiqp-sparse-stacked",
                      "cuclarabel", "qoco-gpu", "moreau-stacked"]

# ----------------------------------------------------------------------
# Styling (paper conventions: usetex serif, restrained fonts / line widths).
# ----------------------------------------------------------------------
# Fallback colors, used only for a solver that is absent from a config's JSON
# (so it never entered the shared color map) -- e.g. the QOCO-GPU legend entry
# when QOCO did not run. Solvers present in the JSON take their solve-time /
# throughput color instead (see solver_color_map).
COL_BOX_EDGE = "#5b5b5b"
COL_CUPIQP_STK = "#c0392b"
COL_CUCLARABEL = "#7f8c8d"
COL_QOCO = "#9b8fb0"
COL_QPAX = "#5b8c5a"
COL_MOREAU = "#8c6d31"
COL_MOREAU_STK = "slategray"


def solver_color_map(d: dict) -> dict:
    """Map each solver in ``d`` to its solve-time / throughput plot color.

    Replicates the assignment in plot_results.py and plot_results_lineplot.py:
    order the solvers by ``SOLVER_NAMES_CANON`` (then any extras), keep only
    those with a non-all-NaN ``solve_median``, and hand each matplotlib's
    default-cycle color at its index. This guarantees the iteration figure and
    the solve-time / throughput figures share one color profile.
    """
    import matplotlib.pyplot as plt

    results = d.get("results", {})
    ordered = ([n for n in SOLVER_NAMES_CANON if n in results]
               + [k for k in results if k not in SOLVER_NAMES_CANON])
    active = []
    for name in ordered:
        sm = np.asarray(results[name].get("solve_median", [np.nan]), dtype=float)
        if not np.all(np.isnan(sm)):
            active.append(name)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {name: cycle[i % len(cycle)] for i, name in enumerate(active)}


def _lighten(color, amount=0.68):
    """Blend ``color`` toward white by ``amount`` (0 = unchanged, 1 = white)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(color)
    return (1 - amount) * np.array([r, g, b]) + amount * np.ones(3)


def _apply_style():
    import matplotlib.pyplot as plt

    use_tex = shutil.which("latex") is not None and shutil.which("dvipng") is not None
    plt.rcParams.update({
        "text.usetex": use_tex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.0,
        "grid.linewidth": 0.4,
    })
    return use_tex


# ----------------------------------------------------------------------
# Data loading (benchmark_projection.py JSON schema).
# ----------------------------------------------------------------------

def load_configs(json_paths: list[Path], wanted: list | None = None) -> dict:
    """Return ``{(n, l): (parsed_json, path)}`` in panel order.

    Every ``(n, n_inequalities)`` configuration present in ``json_paths`` becomes
    a panel -- the figure is driven by what was actually run, not a hard-coded
    set. Pass ``wanted`` (an ordered list of ``(n, l)`` tuples, e.g. the shapes
    swept by the benchmark bash) to restrict to and order by exactly those
    configs; otherwise all configs found are used, ordered ascending by (n, l).
    When more than one JSON matches a ``(n, l)`` the most recently modified one
    wins (so a fresh run supersedes an old file).
    """
    found: dict[tuple[int, int], tuple[float, Path, dict]] = {}
    for p in json_paths:
        try:
            with open(p) as f:
                d = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        params = d.get("params", {})
        n = params.get("n")
        l = params.get("n_inequalities", params.get("n_facets"))
        if n is None or l is None:
            continue
        key = (int(n), int(l))
        if wanted is not None and key not in wanted:
            continue
        mtime = p.stat().st_mtime
        if key not in found or mtime > found[key][0]:
            found[key] = (mtime, p, d)
    # Panel order: the explicit `wanted` order if given, else ascending (n, l).
    order = ([k for k in wanted if k in found] if wanted is not None
             else sorted(found))
    return {k: (found[k][2], found[k][1]) for k in order}


def _series_list(d: dict, solver: str, field: str):
    r = d.get("results", {}).get(solver)
    return None if r is None else r.get(field)


def native_iters_at(d: dict, bi: int, max_iter: int):
    """Native per-QP iteration counts at batch index ``bi``.

    Returns ``(converged_iters, n_total, n_excluded, hit_max)``. Solves that
    reached ``max_iter`` without converging are EXCLUDED from the distribution
    (they are not ordinary convergence iteration counts). ``None`` when the
    native per-QP array is absent (e.g. an older JSON, or a failed batch).
    """
    per_qp = _series_list(d, NATIVE_KEY, "n_iter_per_qp")
    if per_qp is None or bi >= len(per_qp) or per_qp[bi] is None:
        return None, 0, 0, False
    it = np.asarray(per_qp[bi], dtype=int)
    n_total = int(it.shape[0])
    converged = it < max_iter          # reaching max_iter == did not converge
    valid = it[converged]
    n_excl = n_total - int(valid.shape[0])
    hit_max = bool(n_excl > 0)
    return valid, n_total, n_excl, hit_max


def stacked_at(d: dict, solver: str, bi: int):
    """Aggregate iteration count for a stacked solver at batch index ``bi``."""
    lst = _series_list(d, solver, "n_iter_max")
    if lst is None or bi >= len(lst):
        return None
    v = lst[bi]
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return None if v < 0 else v


def total_at(d: dict, solver: str, bi: int):
    lst = _series_list(d, solver, "total")
    if lst is None or bi >= len(lst):
        return None
    return int(lst[bi])


# ----------------------------------------------------------------------
# Statistics + validation.
# ----------------------------------------------------------------------

def build_report(configs: dict) -> tuple[str, dict, list]:
    lines, warnings = [], []

    def emit(s=""):
        lines.append(s)

    emit("=" * 104)
    emit("Iteration statistics: native cuPIQP batch vs stacked formulations")
    emit("=" * 104)

    # Comparability preamble.
    settings = {}
    for (n, l), (d, path) in configs.items():
        p = d.get("params", {})
        settings[(n, l)] = (p.get("tol"), p.get("tol_rel"), p.get("max_iter"))
    uniq = set(settings.values())
    if len(uniq) == 1 and configs:
        t, tr, mi = next(iter(uniq))
        emit(f"All configs solved at tol_abs={t}, tol_rel={tr}, max_iter={mi}.")
    elif configs:
        warnings.append(f"Configs solved at DIFFERENT tol/max_iter: {settings}. "
                        f"Iteration counts are not directly comparable.")
    emit("NOTE: cuPIQP-native and cuPIQP-stacked share the SAME interior-point "
         "algorithm and sparse backend -> the primary, controlled comparison.")
    emit("NOTE: cuClarabel and QOCO-GPU use DIFFERENT algorithms/backends; their "
         "iteration counts are SUPPLEMENTARY and not one-to-one comparable.")
    emit("NOTE: qpax runs a FIXED iteration budget (= max_iter) with no adaptive "
         "termination, so its 'iter' is the cap, not a convergence count.")
    emit("NOTE: moreau is natively batched (adaptive termination); its "
         "'iter' is the max over the batch's own per-QP trajectories, so it is "
         "comparable to nat_max, not to the stacked counts.")
    emit("")

    header = (f"{'n':>4} {'l':>4} {'B':>6} | {'nat_med':>7} {'nat_p25':>7} "
              f"{'nat_p75':>7} {'nat_p95':>7} {'nat_max':>7} | {'cupiqp_stk':>10} "
              f"{'dN':>5} {'dN%':>7} | {'cuclar':>7} {'qoco':>6} {'mor_stk':>7} "
              f"{'moreau':>7} {'qpax':>6} | {'n_valid':>7}")

    stats: dict = {}
    for ci, key in enumerate(configs):
        n, l = key
        d, path = configs[key]
        params = d.get("params", {})
        max_iter = int(params.get("max_iter", 10 ** 9))
        batch_sizes = list(d.get("batch_sizes", []))
        emit("-" * 104)
        emit(f"Configuration {_panel_letter(ci)}  n={n}, l={l}   "
             f"(kappa={params.get('condition_number','?')}, "
             f"redundancy={params.get('redundancy_frac','?')})   [{path.name}]")
        emit(header)
        stats[key] = {"batch_sizes": batch_sizes, "rows": {}}

        for bi, B in enumerate(batch_sizes):
            valid, n_total, n_excl, hit_max = native_iters_at(d, bi, max_iter)
            if valid is None or valid.size == 0:
                if valid is None:
                    warnings.append(f"[n={n},l={l}] B={B}: native per-QP "
                                    f"iteration counts absent "
                                    f"(re-run benchmark_projection.py to store them).")
                continue

            # Validation 1: native box has exactly the batch's evaluated QPs.
            if n_total != B and n_total % B != 0:
                warnings.append(f"[n={n},l={l}] B={B}: native pool {n_total} is not "
                                f"a whole number of size-{B} batches.")
            if n_excl:
                warnings.append(f"[n={n},l={l}] B={B}: excluded {n_excl}/{n_total} "
                                f"native solves that hit max_iter without converging.")

            med = float(np.median(valid))
            p25, p75, p95 = (float(np.percentile(valid, q)) for q in (25, 75, 95))
            nmax = int(valid.max())

            cup = stacked_at(d, STACKED_PRIMARY, bi)
            cuc = stacked_at(d, "cuclarabel", bi)
            qoc = stacked_at(d, "qoco-gpu", bi)
            mor = stacked_at(d, "moreau", bi)  # native max-over-batch
            mstk = stacked_at(d, "moreau-stacked", bi)
            qpx = stacked_at(d, "qpax", bi)   # native, but fixed-budget (= max_iter)

            # Validation 2: native max and cuPIQP-stacked span the same pool.
            nat_tot = total_at(d, NATIVE_KEY, bi)
            cup_tot = total_at(d, STACKED_PRIMARY, bi)
            if cup is not None and nat_tot is not None and cup_tot is not None \
                    and nat_tot != cup_tot:
                warnings.append(f"[n={n},l={l}] B={B}: native pool {nat_tot} != "
                                f"cuPIQP-stacked pool {cup_tot}.")

            if cup is not None:
                dN = cup - nmax
                dN_rel = 100.0 * dN / nmax if nmax else float("nan")
                dN_s, dNr_s = f"{dN:+d}", f"{dN_rel:+.0f}%"
                if dN <= 0:
                    warnings.append(f"[n={n},l={l}] B={B}: cuPIQP-stacked ({cup}) did "
                                    f"NOT exceed native max ({nmax}).")
            else:
                dN = dN_rel = None
                dN_s = dNr_s = "--"
                warnings.append(f"[n={n},l={l}] cuPIQP-stacked missing at B={B}.")

            stats[key]["rows"][B] = dict(
                nat_med=med, nat_p25=p25, nat_p75=p75, nat_p95=p95, nat_max=nmax,
                cupiqp_stk=cup, dN=dN, dN_rel=dN_rel, cuclarabel=cuc, qoco=qoc,
                moreau_stk=mstk, moreau=mor, qpax=qpx, n_valid=int(valid.shape[0]))
            emit(f"{n:>4} {l:>4} {B:>6} | {med:>7.1f} {p25:>7.1f} {p75:>7.1f} "
                 f"{p95:>7.1f} {nmax:>7d} | "
                 f"{('%d'%cup) if cup is not None else '--':>10} {dN_s:>5} {dNr_s:>7} "
                 f"| {('%d'%cuc) if cuc is not None else '--':>7} "
                 f"{('%d'%qoc) if qoc is not None else '--':>6} "
                 f"{('%d'%mstk) if mstk is not None else '--':>7} "
                 f"{('%d'%mor) if mor is not None else '--':>7} "
                 f"{('%d'%qpx) if qpx is not None else '--':>6} | {valid.shape[0]:>7d}")

    # Missing / failed solver report.
    emit("")
    emit("=" * 104)
    emit("Data-quality / comparability report")
    emit("=" * 104)
    for key in configs:
        n, l = key
        d, _ = configs[key]
        batch_sizes = list(d.get("batch_sizes", []))
        for solver in [STACKED_PRIMARY] + STACKED_SECONDARY + BATCHED_SECONDARY + ["qpax"]:
            lst = _series_list(d, solver, "n_iter_max")
            if lst is None:
                warnings.append(f"[n={n},l={l}] {solver}: not present in this run.")
                continue
            missing = [batch_sizes[i] for i in range(len(batch_sizes))
                       if i >= len(lst) or int(lst[i]) < 0]
            if missing:
                warnings.append(f"[n={n},l={l}] {solver}: no valid result at "
                                f"B={missing} (missing / failed / did not solve).")

    if warnings:
        emit(f"{len(warnings)} warning(s):")
        for w in warnings:
            emit(f"  ! {w}")
    else:
        emit("No warnings: native boxes have the expected counts, native max and "
             "stacked share the pool, tolerances match.")
    emit("=" * 104)

    return "\n".join(lines), stats, warnings


# ----------------------------------------------------------------------
# Figure.
# ----------------------------------------------------------------------

def _blabel(b):
    return str(b)   # full batch-size number, no 1024 -> 1k abbreviation


def _draw_violins(ax, box_data, box_x, face_color, edge_color):
    """Native per-QP distribution as narrow violins with an inner IQR + median.

    Extrema are suppressed (the maximum is drawn explicitly as a diamond); the
    body is clipped to the data range, a thick stub marks the interquartile
    range, and a white dot marks the median -- so a violin reads the same way as
    the matching box plot but also shows the full shape of the distribution.
    ``edge_color`` is the native solver's color; ``face_color`` a light tint of
    it, so the violin matches the native series color used elsewhere.
    """
    import numpy as _np

    parts = ax.violinplot(box_data, positions=box_x, widths=0.7,
                          showextrema=False, showmedians=False)
    for body in parts["bodies"]:
        body.set_facecolor(face_color)
        body.set_edgecolor(edge_color)
        body.set_linewidth(0.7)
        body.set_alpha(1.0)
        body.set_zorder(1)
    for data, x in zip(box_data, box_x):
        q1, med, q3 = _np.percentile(data, [25, 50, 75])
        ax.vlines(x, q1, q3, color=edge_color, linewidth=3.0, zorder=2)
        ax.plot(x, med, marker="o", markersize=2.6, color="white",
                markeredgecolor=edge_color, markeredgewidth=0.5, zorder=3)


def make_figure(configs: dict, stats: dict, out_pdf: Path, use_tex: bool,
                style: str = "box"):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator, NullLocator

    panel_keys = [k for k in configs if stats.get(k, {}).get("rows")]
    if not panel_keys:
        raise SystemExit("no plottable configs (native per-QP iteration counts "
                         "not found -- re-run benchmark_projection.py first).")
    n_panels = len(panel_keys)

    # Shared categorical x-axis = union of the panels' batch sizes.
    all_B = sorted({b for k in panel_keys for b in stats[k]["batch_sizes"]})
    xpos = {b: i for i, b in enumerate(all_B)}

    # ---- draw one panel's data (boxes/violins + markers + annotation) --------
    def draw_panel(ax, key, annotate):
        rows = stats[key]["rows"]
        d, _ = configs[key]
        cmap = solver_color_map(d)          # colors match solve-time / throughput
        native_color = cmap.get(NATIVE_KEY, COL_BOX_EDGE)
        stk_color = cmap.get(STACKED_PRIMARY, COL_CUPIQP_STK)
        cuc_color = cmap.get("cuclarabel", COL_CUCLARABEL)
        qoco_color = cmap.get("qoco-gpu", COL_QOCO)
        moreau_color = cmap.get("moreau", COL_MOREAU)
        moreau_stk_color = cmap.get("moreau-stacked", COL_MOREAU_STK)
        qpax_color = cmap.get("qpax", COL_QPAX)
        native_face = _lighten(native_color)
        max_iter = int(d.get("params", {}).get("max_iter", 10 ** 9))

        # native per-QP distribution (box or violin), in the native color.
        box_data, box_x = [], []
        for bi, B in enumerate(stats[key]["batch_sizes"]):
            valid, *_ = native_iters_at(d, bi, max_iter)
            if valid is not None and valid.size:
                box_data.append(valid)
                box_x.append(xpos[B])
        if box_data and style == "violin":
            _draw_violins(ax, box_data, box_x, native_face, native_color)
        elif box_data:
            ax.boxplot(
                box_data, positions=box_x, widths=0.55, showfliers=False,
                patch_artist=True, zorder=1,
                medianprops=dict(color=native_color, linewidth=1.1),
                boxprops=dict(facecolor=native_face, edgecolor=native_color,
                              linewidth=0.7),
                whiskerprops=dict(color=native_color, linewidth=0.7),
                capprops=dict(color=native_color, linewidth=0.7),
            )

        # native maximum: filled diamonds in the native color (no edge).
        nx = [xpos[B] for B in rows]
        ny = [rows[B]["nat_max"] for B in rows]
        ax.plot(nx, ny, linestyle="none", marker="D", markersize=4.5,
                color=native_color, markeredgecolor=native_color, markeredgewidth=0,
                zorder=6)

        def _series(field):
            xs, ys = [], []
            for B in stats[key]["batch_sizes"]:
                if B in rows and rows[B][field] is not None:
                    xs.append(xpos[B]); ys.append(rows[B][field])
            return xs, ys

        xs, ys = _series("cuclarabel")            # open triangle
        if xs:
            ax.plot(xs, ys, linestyle="-", linewidth=0.8, marker="^", markersize=4.5,
                    markerfacecolor="none", markeredgewidth=0.9,
                    color=cuc_color, zorder=3)
        xs, ys = _series("qoco")                  # open downward triangle
        if xs:
            ax.plot(xs, ys, linestyle="-", linewidth=0.8, marker="v", markersize=4.5,
                    markerfacecolor="none", markeredgewidth=0.9,
                    color=qoco_color, zorder=3)
        xs, ys = _series("moreau_stk")            # open thin diamond (stacked)
        if xs:
            ax.plot(xs, ys, linestyle="-", linewidth=0.8, marker="d", markersize=4.5,
                    markerfacecolor="none", markeredgewidth=0.9,
                    color=moreau_stk_color, zorder=3)
        xs, ys = _series("moreau")                # open diamond (native max)
        if xs:
            ax.plot(xs, ys, linestyle="-", linewidth=0.8, marker="D", markersize=4.0,
                    markerfacecolor="none", markeredgewidth=0.9,
                    color=moreau_color, zorder=3)
        xs, ys = _series("qpax")                  # solid square, dashed line
        if xs:
            ax.plot(xs, ys, linestyle="--", linewidth=0.8, marker="s", markersize=4.0,
                    color=qpax_color, zorder=3)
        xs, ys = _series("cupiqp_stk")            # open circle (same weight as others)
        if xs:
            ax.plot(xs, ys, linestyle="-", linewidth=0.8, marker="o", markersize=4.5,
                    markerfacecolor="none", markeredgewidth=0.9,
                    color=stk_color, zorder=5)

        # relative coupling penalty at the largest batch size only.
        if annotate and rows:
            B_ann = max(rows)
            row = rows[B_ann]
            if row["cupiqp_stk"] is not None and row["dN"] is not None and row["dN"] > 0:
                i = xpos[B_ann]
                y_lo, y_hi = row["nat_max"], row["cupiqp_stk"]
                xb = i + 0.30
                ax.annotate("", xy=(xb, y_hi), xytext=(xb, y_lo),
                            arrowprops=dict(arrowstyle="<->", linewidth=0.8,
                                            color=stk_color, shrinkA=0, shrinkB=0))
                lbl = (rf"${row['dN_rel']:+.0f}\%$" if use_tex
                       else f"{row['dN_rel']:+.0f}%")
                ax.annotate(lbl, xy=(xb, 0.5 * (y_lo + y_hi)),
                            xytext=(-3, 0), textcoords="offset points",
                            va="center", ha="right", fontsize=7.5, color=stk_color)

    # ---- global, ALIGNED y-limits (shared across the three panels) -----------
    # "main" values are everything except qpax; qpax runs a fixed budget and
    # sits far above, so it goes in a separate top band above an axis break.
    main_vals, high_vals = [], []
    for key in panel_keys:
        d, _ = configs[key]
        rows = stats[key]["rows"]
        max_iter = int(d.get("params", {}).get("max_iter", 10 ** 9))
        for bi, _B in enumerate(stats[key]["batch_sizes"]):
            valid, *_ = native_iters_at(d, bi, max_iter)
            if valid is not None and valid.size:
                main_vals += [float(valid.min()), float(valid.max())]
        for _B, row in rows.items():
            for f in ("nat_max", "cupiqp_stk", "cuclarabel", "qoco"):
                if row.get(f) is not None:
                    main_vals.append(float(row[f]))
            # moreau terminates adaptively, so it normally belongs to the main
            # cluster -- but where it rides the iteration cap it sits with qpax
            # in the top band, not stretched into the main band.
            for f in ("moreau", "moreau_stk"):
                if row.get(f) is not None:
                    (high_vals if row[f] >= max_iter
                     else main_vals).append(float(row[f]))
            if row.get("qpax") is not None:
                high_vals.append(float(row["qpax"]))

    gmain_lo = float(np.floor(min(main_vals))) - 1.0
    gmain_hi = float(np.ceil(max(main_vals))) + 1.0
    # Break only when qpax (or any capped series) sits clearly above the rest.
    broken = bool(high_vals) and (min(high_vals) - max(main_vals) > 5.0)
    if broken:
        top_lo = float(np.floor(min(high_vals))) - 2.0
        top_hi = float(np.ceil(max(high_vals))) + 2.0
    else:
        if high_vals:
            gmain_hi = float(np.ceil(max(main_vals + high_vals))) + 1.0

    fig_w = 1.75 * n_panels + 0.7

    def _panel_caption(ci, key):
        n, l = key
        return (rf"{_panel_letter(ci)}\ \ $n={n},\ \ell={l}$" if use_tex
                else f"{_panel_letter(ci)}  n={n}, l={l}")

    def _style_bottom(ax, ci, key):
        ax.set_xticks(range(len(all_B)))
        ax.set_xticklabels([_blabel(b) for b in all_B], rotation=45, ha="right",
                           rotation_mode="anchor")
        ax.set_xlim(-0.6, len(all_B) - 1 + 0.6)
        ax.set_ylim(gmain_lo, gmain_hi)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.grid(axis="y", which="major", linestyle="-", linewidth=0.4,
                color="0.85", zorder=0)
        ax.grid(axis="y", which="minor", linestyle="-", linewidth=0.3,
                color="0.92", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", which="both", length=3)
        ax.tick_params(axis="y", which="minor", length=2)
        # No surrounding box: drop the top and right spines.
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # x-axis label plus the panel caption "(a) n=.., l=.." underneath it.
        # linespacing widens the gap between the "Batch size B" line and caption.
        ax.set_xlabel(r"Batch size $B$" + "\n" + _panel_caption(ci, key),
                      linespacing=2.2)

    # ---- deterministic layout / legend placement -----------------------------
    # The gap between the plot band and the legend is specified DIRECTLY in
    # inches (GAP_IN) and does not depend on the legend's rendered height: we
    # place the plots into an explicit top-bounded band, then anchor the legend
    # by its BOTTOM edge at plot_top + GAP_IN and let it grow upward. Earlier
    # versions anchored the legend at the figure top and grew it downward, so
    # the visible gap was (1 - legend_height - top_frac) -- it drifted with the
    # legend size and kept landing too tight. bbox_inches="tight" only trims the
    # outer margin, so the GAP_IN offset is preserved in the saved file.
    fig_h = 3.38 if broken else 3.08
    GAP_IN = 0.22            # plot-top -> legend-bottom, in inches (the gap)
    BOTTOM_IN = 0.70         # room for rotated x-ticks + 2-line caption
    LEG_BAND_IN = 0.75       # legend height reserved at the top (~3 rows)
    plot_bottom = BOTTOM_IN / fig_h
    plot_top = 1.0 - (GAP_IN + LEG_BAND_IN) / fig_h
    leg_y = plot_top + GAP_IN / fig_h
    MARGIN_L, MARGIN_R = 0.085, 0.985

    if broken:
        # Two rows per column: a short top band for the capped qpax line and a
        # tall bottom band for the main cluster, separated by an axis break.
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(2, n_panels, height_ratios=[1, 5],
                              hspace=0.10, wspace=0.34,
                              left=MARGIN_L, right=MARGIN_R,
                              top=plot_top, bottom=plot_bottom)
        for ci_local, key in enumerate(panel_keys):
            ci = ci_local                            # panel position -> letter
            axt = fig.add_subplot(gs[0, ci_local])
            axb = fig.add_subplot(gs[1, ci_local])
            draw_panel(axb, key, annotate=True)     # main cluster
            draw_panel(axt, key, annotate=False)     # capped series (qpax, and
                                                     # moreau where it rides the
                                                     # cap) land in this range
            _style_bottom(axb, ci, key)
            if ci_local == 0:
                axb.set_ylabel("Iter. count")       # next to the axis (small gap)
            axt.set_xlim(-0.6, len(all_B) - 1 + 0.6)
            axt.set_ylim(top_lo, top_hi)
            axt.set_xticks(range(len(all_B)))
            axt.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            axt.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=2))
            axt.yaxis.set_minor_locator(NullLocator())
            axt.grid(axis="y", which="major", linestyle="-", linewidth=0.4,
                     color="0.85", zorder=0)
            axt.set_axisbelow(True)
            axt.tick_params(axis="y", which="both", length=3)
            # No box: drop the top and right spines of the upper (qpax) band.
            axt.spines["top"].set_visible(False)
            axt.spines["right"].set_visible(False)
            # Axis break: hide facing spines, draw diagonal tick marks.
            axb.spines["top"].set_visible(False)
            axt.spines["bottom"].set_visible(False)
            brk = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=6,
                       linestyle="none", color="k", mec="k", mew=0.8, clip_on=False)
            axt.plot([0, 1], [0, 0], transform=axt.transAxes, **brk)
            axb.plot([0, 1], [1, 1], transform=axb.transAxes, **brk)
    else:
        fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h))
        fig.subplots_adjust(left=MARGIN_L, right=MARGIN_R,
                            top=plot_top, bottom=plot_bottom, wspace=0.30)
        if n_panels == 1:
            axes = [axes]
        for ci, (ax, key) in enumerate(zip(axes, panel_keys)):
            draw_panel(ax, key, annotate=True)
            _style_bottom(ax, ci, key)
        axes[0].set_ylabel("Iter. count")

    # Legend colors: taken from a representative config's color map so they
    # match the per-panel solver colors (and the solve-time / throughput plots).
    rep = solver_color_map(configs[panel_keys[0]][0])
    nat_c = rep.get(NATIVE_KEY, COL_BOX_EDGE)
    stk_c = rep.get(STACKED_PRIMARY, COL_CUPIQP_STK)
    cuc_c = rep.get("cuclarabel", COL_CUCLARABEL)
    qoco_c = rep.get("qoco-gpu", COL_QOCO)
    moreau_c = rep.get("moreau", COL_MOREAU)
    moreau_stk_c = rep.get("moreau-stacked", COL_MOREAU_STK)
    qpax_c = rep.get("qpax", COL_QPAX)
    legend_handles = [
        Patch(facecolor=_lighten(nat_c), edgecolor=nat_c, linewidth=0.7,
              label=r"cuPIQP-sparse (distribution)"),
        Line2D([0], [0], linestyle="none", marker="D", markersize=4.5,
               color=nat_c, markeredgecolor=nat_c, markeredgewidth=0,
               label=r"cuPIQP-sparse (max)"),
        Line2D([0], [0], linestyle="-", linewidth=0.8, marker="o", markersize=4.5,
               markerfacecolor="none", markeredgewidth=0.9, color=stk_c,
               label=r"cuPIQP-sparse (stacked)"),
        Line2D([0], [0], linestyle="-", linewidth=0.8, marker="^", markersize=4.5,
               markerfacecolor="none", markeredgewidth=0.9, color=cuc_c,
               label=r"cuClarabel (stacked)"),
        Line2D([0], [0], linestyle="-", linewidth=0.8, marker="v", markersize=4.5,
               markerfacecolor="none", markeredgewidth=0.9, color=qoco_c,
               label=r"QOCO-GPU (stacked)"),
        Line2D([0], [0], linestyle="-", linewidth=0.8, marker="D", markersize=4.0,
               markerfacecolor="none", markeredgewidth=0.9, color=moreau_c,
               label=r"Moreau (batched)"),
        Line2D([0], [0], linestyle="-", linewidth=0.8, marker="d", markersize=4.5,
               markerfacecolor="none", markeredgewidth=0.9, color=moreau_stk_c,
               label=r"Moreau (stacked)"),
        Line2D([0], [0], linestyle="--", linewidth=0.8, marker="s", markersize=4.0,
               color=qpax_c, label=r"qpax"),
    ]
    # Anchor the legend by its BOTTOM edge at plot_top + GAP_IN (see the layout
    # note above): loc="lower center" makes bbox_to_anchor mark the legend's
    # bottom, so it grows upward and the plot->legend gap is exactly GAP_IN.
    fig.legend(handles=legend_handles, loc="lower center", ncol=3,
               frameon=False, columnspacing=1.1, handletextpad=0.5,
               fontsize=7, bbox_to_anchor=(0.5, leg_y))
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"wrote {out_pdf}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*",
                    help="benchmark result JSON files and/or directories to scan "
                         "(default: results/ill_cond)")
    ap.add_argument("--out-pdf",
                    default=str(HERE / "iteration_distribution_native_vs_stacked.pdf"),
                    help="output PDF; with --style both (or violin) a '_box' / "
                         "'_violin' suffix is inserted before '.pdf'.")
    ap.add_argument("--out-log",
                    default=str(HERE / "iteration_statistics_native_vs_stacked.log"))
    ap.add_argument("--style", choices=["box", "violin", "both"], default="box",
                    help="native-distribution style: box plot (default), violin "
                         "plot, or both (one PDF each; multi-style names get a "
                         "'_box' / '_violin' suffix).")
    ap.add_argument("--configs", nargs="*", default=None, metavar="n,l",
                    help="ordered list of 'n,l' (== n,n_inequalities) configs to "
                         "draw as panels, e.g. --configs 20,60 40,120 80,240. The "
                         "benchmark sweep passes its own config list here so the "
                         "figure mirrors what was run. Omit to draw every config "
                         "found on disk (sorted by n, l).")
    args = ap.parse_args()

    wanted = None
    if args.configs:
        wanted = []
        for tok in args.configs:
            parts = tok.replace("x", ",").replace(":", ",").split(",")
            if len(parts) != 2:
                raise SystemExit(f"--configs entry '{tok}' is not 'n,l'.")
            wanted.append((int(parts[0]), int(parts[1])))

    inputs = args.results or [str(HERE / "results" / "ill_cond")]
    json_paths = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            json_paths += [Path(q) for q in glob.glob(str(p / "*.json"))]
        elif p.is_file():
            json_paths.append(p)
    if not json_paths:
        raise SystemExit(f"no JSON files found under: {inputs}")

    configs = load_configs(json_paths, wanted=wanted)
    if not configs:
        where = (f"requested configs {wanted}" if wanted is not None
                 else "any config")
        raise SystemExit(f"no JSONs matched {where} in: {inputs}")

    use_tex = _apply_style()
    report, stats, _ = build_report(configs)
    print(report)
    Path(args.out_log).write_text(report + "\n")
    print(f"\nwrote {args.out_log}")

    styles = ["box", "violin"] if args.style == "both" else [args.style]
    base = Path(args.out_pdf)
    for style in styles:
        # With a single style keep the given name; with several, disambiguate
        # by inserting the style before the suffix.
        out = (base if len(styles) == 1
               else base.with_name(f"{base.stem}_{style}{base.suffix}"))
        try:
            make_figure(configs, stats, out, use_tex, style=style)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 -- retry once without usetex on LaTeX error
            if use_tex:
                print(f"WARNING: usetex render failed ({type(e).__name__}: {e}); "
                      f"retrying with mathtext.", file=sys.stderr)
                import matplotlib.pyplot as plt
                plt.rcParams["text.usetex"] = False
                make_figure(configs, stats, out, use_tex=False, style=style)
            else:
                raise


if __name__ == "__main__":
    main()
