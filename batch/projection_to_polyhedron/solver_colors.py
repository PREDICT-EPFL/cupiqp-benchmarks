"""Shared solver color profile for every figure of this benchmark.

``solver_color_map`` is the single authority mapping solver names to plot
colors. The timing plotters (plot_results_barplot.py, plot_results_lineplot.py)
replicate the same assignment inline; the panel figures import it from here,
so a solver has ONE color across all figures of the benchmark.
"""
from __future__ import annotations

import re

import numpy as np

# Reader-facing legend/title text per solver, with the solver NAME set in
# LaTeX small caps (\textsc) and only the variant suffix / formulation tag
# left in regular type. Rendered verbatim when text.usetex is active; call
# solver_label(name, tex=False) for a plain-text fallback with the markup
# stripped (used by the panel figures when no latex binary is available).
SOLVER_LABELS = {
    "cupiqp-dense":          r"\textsc{cuPIQP}-dense",
    "cupiqp-sparse":         r"\textsc{cuPIQP}-sparse",
    "qpax":                  r"\textsc{QPAX}",
    "moreau":                r"\textsc{Moreau}",
    "moreau-cudss":          r"\textsc{Moreau}-cuDSS",
    "moreau-qdldl":          r"\textsc{Moreau}-QDLDL",
    "piqp-dense":            r"\textsc{PIQP}-dense",
    "piqp-sparse":           r"\textsc{PIQP}-sparse",
    "cupiqp-sparse-stacked": r"\textsc{cuPIQP}-sparse (stacked)",
    "cuclarabel":            r"\textsc{cuClarabel} (stacked)",
    "qoco-gpu":              r"\textsc{QOCO-GPU} (stacked)",
    "moreau-stacked":        r"\textsc{Moreau}-cuDSS (stacked)",
}


def solver_label(name: str, tex: bool = True) -> str:
    """Display label of solver ``name``: the \\textsc-styled text when ``tex``
    is true, otherwise the same text with the LaTeX markup stripped. Unknown
    solver names fall back to the internal key itself."""
    lbl = SOLVER_LABELS.get(name, name)
    if not tex:
        lbl = re.sub(r"\\textsc\{([^}]*)\}", r"\1", lbl)
    return lbl

# Canonical solver order used to assign per-solver colors. This MUST mirror the
# SOLVER_NAMES list in plot_results_barplot.py / plot_results_lineplot.py (NOT the one
# in benchmark_projection.py -- the plotters deliberately reorder: batched GPU
# solvers first, CPU baselines next, and the block-diagonal "stacked" solvers
# LAST). Colors are matplotlib's default-cycle color at each solver's index
# among those actually present (non-all-NaN solve_median) in a config's JSON, so
# every solver here gets exactly the color it has in the solve-time / throughput
# figures. Absent entries (e.g. moreau, qoco-gpu) are simply skipped.
SOLVER_NAMES_CANON = ["cupiqp-dense", "cupiqp-sparse", "qpax",
                      "moreau", "moreau-cudss", "moreau-qdldl",
                      "piqp-dense", "piqp-sparse", "cupiqp-sparse-stacked",
                      "cuclarabel", "qoco-gpu", "moreau-stacked"]


def solver_color_map(d: dict) -> dict:
    """Map each solver in ``d`` to its solve-time / throughput plot color.

    Replicates the assignment in plot_results_barplot.py and plot_results_lineplot.py:
    order the solvers by ``SOLVER_NAMES_CANON`` (then any extras), keep only
    those with a non-all-NaN ``solve_median``, and hand each matplotlib's
    default-cycle color at its index. This guarantees every figure of the
    benchmark shares one color profile.
    """
    import matplotlib.pyplot as plt

    results = d.get("results", {})
    # Hidden in every figure (qoco-gpu ~ cuclarabel; piqp-dense adds nothing
    # over piqp-sparse): excluded here too so the color assignment matches
    # the timing plots exactly.
    hidden = {"qoco-gpu", "piqp-dense"}
    ordered = ([n for n in SOLVER_NAMES_CANON if n in results]
               + [k for k in results if k not in SOLVER_NAMES_CANON])
    ordered = [n for n in ordered if n not in hidden]
    active = []
    for name in ordered:
        sm = np.asarray(results[name].get("solve_median", [np.nan]), dtype=float)
        if not np.all(np.isnan(sm)):
            active.append(name)
    # matplotlib's default cycle has 10 colors; with more active solvers the
    # 11th would wrap around and collide with the first (cupiqp-dense blue).
    # Extend with visually distinct extras instead of wrapping.
    cycle = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    cycle += ["#8c6d31", "#393b79", "#637939", "#843c39"]
    colors = {name: cycle[i % len(cycle)] for i, name in enumerate(active)}
    # Semantic color groups (consistent across every figure):
    #   highlights-> the cuPIQP family: sparse red, dense tab-blue -- two
    #                distinct colors, same marker, told apart by hue
    #   greens    -> non-cuPIQP GPU solvers (qpax bright, moreau-cudss
    #                dark), drawn DOTTED so they never read as cuPIQP
    #   blues     -> single-core CPU solvers (moreau-qdldl muted gray-blue
    #                so it recedes, piqp-sparse light steel)
    #   grays     -> stacked reference formulations (dark -> light)
    colors.update({k: v for k, v in {
        "cupiqp-dense":   "#1f77b4",
        "cupiqp-sparse":  "#e31a1c",
        "qpax":           "#4daf4a",
        "moreau-cudss":   "#1b7837",
        "moreau-qdldl":   "#7d99b8",
        "piqp-sparse":    "#6baed6",
    }.items() if k in colors})
    # Stacked-formulation solvers: shades of gray so they recede visually --
    # they are reference formulations, not the headline comparison. Distinct
    # shades (dark -> light) plus per-solver markers keep them tellable apart.
    colors.update({k: v for k, v in {
        "cupiqp-sparse-stacked": "#3b3b3b",
        "cuclarabel":            "#6e6e6e",
        "qoco-gpu":              "#9c9c9c",
        "moreau-stacked":        "#a8a8a8",
    }.items() if k in colors})
    return colors
