"""Plot Chain-Mass OCP benchmark results from a JSON produced by
``benchmark_chain_mass.py``.

The JSON is a flat list of cell dicts with keys:
  M, N, dim, solver_name, device, finite, mean_ms, std_ms, ...

Usage:
    python plot_results.py
    python plot_results.py --in results/benchmark_chain_mass.json \
                           --out results/benchmark_chain_mass.pdf
"""

import argparse
import json
import os
import shutil

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(current_dir, 'results')


# Per-solver visual style: (color, marker, linewidth).
# cuPIQP variants are emphasised (thicker line, saturated colour); every
# other solver gets its own distinct (colour, marker) pair so a sweep
# across all eight defaults still produces a readable plot. Unknown
# solvers fall through to ``_DEFAULT_STYLE`` (grey 'x').
_SOLVER_STYLE = {
    # cuPIQP family — heroes. Thicker line, filled marker.
    'cupiqp-sparse':     ('#d62728', 'D', 1.5),    # red,    diamond
    'cupiqp-dense':      ('#1f77b4', 'd', 1.5),    # blue,   thin diamond
    'cupiqp-multistage': ('#9467bd', '*', 1.5),    # purple, star
    # CPU references — cool / muted hues.
    'osqp':              ('#7f7f7f', 'o', 1.1),    # gray,   circle
    'piqp-sparse':       ('#2ca02c', 's', 1.1),    # green,  square
    'clarabel':          ('#8c564b', 'p', 1.1),    # brown,  pentagon
    'hpipm':             ('#e377c2', 'h', 1.1),    # pink,   hexagon
    'qpalm':             ('#17a2b8', '8', 1.1),    # teal,   octagon
    'cyqlone':           ('#5b3e96', '*', 1.1),    # indigo, star
    # Other GPU solvers — warm / saturated.
    'cuclarabel':        ('#ff7f0e', 'v', 1.1),    # orange, down-triangle
    'cuopt':             ('#17becf', '^', 1.1),    # teal,   up-triangle
    'qoco-gpu':          ('#bcbd22', '<', 1.1),    # olive,  left-triangle
    # ML / batched solvers occasionally folded into a chain-mass sweep.
    'moreau-torch':      ('#aec7e8', 'P', 1.1),    # pale blue, plus
    'moreau-jax':        ('#c5b0d5', 'X', 1.1),    # pale purple, X
    'qpax':              ('#c49c94', '>', 1.1),    # mauve,  right-triangle
    'qpth':              ('#f7b6d2', 'H', 1.1),    # pink,   rot. hexagon
}

_DEFAULT_STYLE = ('#999999', 'x', 1.0)

# Legend display order: cuPIQP first (the focus), then CPU references,
# then other GPU, then ML libs. Solvers not listed here are appended in
# alphabetic order so unknowns don't disappear.
_LEGEND_ORDER = [
    'cupiqp-multistage', 'cupiqp-sparse', 'cupiqp-dense',
    'piqp-sparse', 'clarabel', 'hpipm', 'qpalm', 'cyqlone', 'osqp',
    'cuclarabel', 'cuopt', 'qoco-gpu',
    'moreau-torch', 'moreau-jax', 'qpax', 'qpth',
]


def _style_for(name: str):
    return _SOLVER_STYLE.get(name, _DEFAULT_STYLE)


def _legend_rank(name: str) -> int:
    """Position in the legend (lower = drawn earlier / higher in list)."""
    try:
        return _LEGEND_ORDER.index(name)
    except ValueError:
        return len(_LEGEND_ORDER)  # unknowns at the bottom


def latexify(font_size: int = 11):
    """Set matplotlib rcParams to a paper-quality serif / LaTeX look.

    Uses real LaTeX (``text.usetex=True``) when a ``pdflatex`` install
    is on PATH — otherwise falls back to matplotlib's built-in mathtext
    with Computer Modern fonts (visually close, no LaTeX dep).
    """
    import matplotlib as mpl

    has_latex = shutil.which('pdflatex') is not None
    mpl.rcParams.update({
        'text.usetex':         has_latex,
        'font.family':         'serif',
        'font.serif':          ['Computer Modern Roman'],
        'font.size':            font_size,
        'axes.labelsize':       font_size,
        'axes.titlesize':       font_size + 1,
        'xtick.labelsize':      font_size - 1,
        'ytick.labelsize':      font_size - 1,
        'legend.fontsize':      font_size - 2,
        'legend.frameon':       True,
        'legend.framealpha':    0.9,
        'lines.linewidth':      1.2,
        'lines.markersize':     5,
        'axes.linewidth':       0.7,
        'xtick.major.width':    0.7,
        'ytick.major.width':    0.7,
        'pdf.fonttype':         42,    # embed TrueType (Type-3 free)
        'ps.fonttype':          42,
    })
    if has_latex:
        mpl.rcParams['text.latex.preamble'] = (
            r'\usepackage{amsmath}\usepackage{amssymb}'
        )


def plot_results(results, output_path):
    """Solve time vs. horizon $N$, one line per $(M,\\text{solver})$."""
    import matplotlib.pyplot as plt

    latexify()

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Group: (M, solver) -> sorted-by-N arrays.
    series = {}
    for r in results:
        if not r.get('finite', False):
            continue
        key = (r['M'], r['solver_name'])
        series.setdefault(
            key,
            {'N': [], 'mean': [], 'std': [], 'device': r.get('device', '?')},
        )
        series[key]['N'].append(r['N'])
        series[key]['mean'].append(r['mean_ms'])
        series[key]['std'].append(r['std_ms'])

    # Linestyle is driven by device: CPU dashed, GPU solid. If a sweep
    # spans multiple values of M, the second dash style stripes within
    # each device family so series remain distinguishable.
    Ms = sorted({r['M'] for r in results})
    cpu_styles = ['--', (0, (3, 1, 1, 1)), (0, (5, 2))]   # dash, dash-dot-dot, long-dash
    gpu_styles = ['-',  (0, (4, 1, 1, 1, 1, 1)), (0, (6, 2))]

    def _linestyle_for(device: str, M):
        i = Ms.index(M) if M in Ms else 0
        styles = cpu_styles if device == 'cpu' else gpu_styles
        return styles[i % len(styles)]

    # Iterate so that reference solvers draw first and cuPIQP draws last
    # — this puts cuPIQP markers on top in a crowded log-log plot.
    def _draw_key(item):
        (M, name), _ = item
        # Negate the legend rank so high-priority solvers draw later
        # (z-order grows in iteration order).
        return (_legend_rank(name), M) if name in _LEGEND_ORDER else (-1, M)

    plotted_handles = {}   # name -> Line2D (one per solver for legend)
    for (M, name), data in sorted(series.items(), key=_draw_key,
                                  reverse=True):
        ls = _linestyle_for(data['device'], M)
        color, marker, base_lw = _style_for(name)

        order  = np.argsort(data['N'])
        N_vals = np.array(data['N'])[order]
        means  = np.array(data['mean'])[order]
        stds   = np.array(data['std'])[order]

        # Only repeat the M qualifier in the legend when more than one M
        # is plotted — otherwise show the solver name alone.
        label = name if len(Ms) == 1 else f'{name}, $M={M}$'

        # Hollow markers for CPU solvers — gives a second visual axis on
        # top of the dashed linestyle. GPU solvers stay filled.
        is_cpu = (data['device'] == 'cpu')
        mfc = 'white' if is_cpu else color
        mew = 1.2 if is_cpu else 0.8

        (line,) = ax.plot(
            N_vals, means,
            linestyle=ls, marker=marker, color=color,
            markersize=6, markeredgewidth=mew,
            markerfacecolor=mfc, markeredgecolor=color,
            linewidth=base_lw,
            label=label,
        )
        # std band only when the std is meaningful (n_runs > 1).
        if np.any(stds > 0):
            ax.fill_between(N_vals, means - stds, means + stds,
                            color=color, alpha=0.12, linewidth=0)
        # Track one handle per (M, name) so we can re-order the legend.
        plotted_handles[(M, name)] = line

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$N$ (horizon length)')
    ax.set_ylabel(r'Solve time (ms)')
    ax.set_title(r'Chain-Mass OCP Benchmark')

    # Sort legend by (legend_rank, M) so cuPIQP entries sit at the top.
    sorted_keys = sorted(
        plotted_handles.keys(),
        key=lambda key: (_legend_rank(key[1]), key[0]),
    )
    ax.legend([plotted_handles[k] for k in sorted_keys],
              [plotted_handles[k].get_label() for k in sorted_keys],
              loc='best', ncol=1)
    ax.grid(True, which='both', alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Plot saved to {output_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Plot Chain-Mass OCP benchmark results.')
    parser.add_argument(
        '--in', dest='input_json', type=str,
        default=os.path.join(results_dir, 'benchmark_chain_mass.json'),
        help='Path to the JSON produced by benchmark_chain_mass.py.')
    parser.add_argument(
        '--out', dest='output_pdf', type=str, default=None,
        help='Output PDF path. By default this is derived from --in '
             'by swapping ``.json`` for ``.pdf`` (so the M / N range '
             'encoded in the JSON filename carries through to the PDF).')
    parser.add_argument(
        '--solvers', nargs='+', default=None,
        help='Optional whitelist of solver names to include.')
    parser.add_argument(
        '--exclude_solvers', nargs='+', default=None,
        help='Optional blacklist of solver names to exclude.')
    args = parser.parse_args()

    with open(args.input_json) as f:
        results = json.load(f)

    if args.solvers is not None:
        wanted = set(args.solvers)
        results = [r for r in results if r['solver_name'] in wanted]
        print(f"Filtered to solvers {sorted(wanted)}: {len(results)} rows.")
    if args.exclude_solvers is not None:
        bad = set(args.exclude_solvers)
        results = [r for r in results if r['solver_name'] not in bad]
        print(f"Excluded solvers {sorted(bad)}: {len(results)} rows kept.")

    # Derive the default output path from --in: swap .json for .pdf and
    # append any solver-filter suffix so the produced filename still
    # advertises the slice we're plotting.
    if args.output_pdf is None:
        root, _ = os.path.splitext(args.input_json)
        extra = ''
        if args.exclude_solvers:
            extra += '_no_' + '_'.join(sorted(args.exclude_solvers))
        if args.solvers:
            extra += '_only_' + '_'.join(sorted(args.solvers))
        args.output_pdf = root + extra + '.pdf'

    os.makedirs(os.path.dirname(args.output_pdf), exist_ok=True)
    plot_results(results, args.output_pdf)


if __name__ == '__main__':
    main()
