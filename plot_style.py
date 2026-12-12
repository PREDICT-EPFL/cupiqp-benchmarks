"""Shared publication style of the benchmark figures.

One place for the figure sizes, fonts, solver colours / markers and axis
formatting, so that every figure of the paper looks the same:

* sizes follow the IEEE column widths (``SINGLE_COL`` = 3.5 in, ``DOUBLE_COL`` =
  7.16 in) and the text is at least 7 pt at final size, so figures are placed
  at their natural size without rescaling;
* serif text in the STIX face (Times-like, shipped with matplotlib; set
  ``PLOT_USETEX=1`` to typeset with LaTeX instead), TrueType fonts embedded in
  the PDF (Type 42), so the file is accepted by IEEE PDF eXpress / arXiv; figures are saved as PDF only;
* a colour-blind safe palette (Okabe-Ito) where every solver also has its own
  marker, so the figures stay readable in grayscale;
* log axes with plain-number tick labels.

    from plot_style import apply_style, SOLVER_STYLE, SINGLE_COL, DOUBLE_COL
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

SINGLE_COL = 3.5      # inches
DOUBLE_COL = 7.16

# label, colour (Okabe-Ito), marker, markersize scale
SOLVER_STYLE = {
    "cupiqp-dense":    dict(label="cuPIQP-dense",  color="#0072B2", marker="o", ms=3.6),
    "cupiqp-sparse":   dict(label="cuPIQP-sparse", color="#009E73", marker="s", ms=3.4),
    "moreau":          dict(label="Moreau",        color="#E69F00", marker="^", ms=4.0),
    "moreau-auto":     dict(label="Moreau-auto",   color="#D55E00", marker="p", ms=4.0),
    "qpax":            dict(label="QPAX",          color="#999999", marker="D", ms=3.4),
    "piqp-omp-sparse": dict(label="PIQP-sparse",   color="#CC79A7", marker="v", ms=4.0),
    "cupiqp-multistage": dict(label="cuPIQP-multistage", color="#D55E00", marker="D", ms=3.2),
    "hpipm":           dict(label="HPIPM (1 core)", color="#222222", marker="P", ms=4.2),
    "hpipm-c1":        dict(label="HPIPM (1 core)", color="#8a8a8a", marker="x", ms=3.8),
    "hpipm-omp8":      dict(label="HPIPM (8 E-cores)", color="#555555", marker="*", ms=5.2),
    "hpipm-omp8p":     dict(label="HPIPM (8 cores)", color="#222222", marker="P", ms=4.2),
}
CUPIQP = ("cupiqp-dense", "cupiqp-sparse")
SOLVER_ORDER = list(SOLVER_STYLE)


def solver_label(solver: str, info: str = "") -> str:
    """Legend label (``info``, e.g. the number of CPU cores, belongs in the caption)."""
    return SOLVER_STYLE[solver]["label"]


def apply_style():
    """Set the matplotlib defaults of the paper figures."""
    usetex = os.environ.get("PLOT_USETEX", "0") == "1"
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral"] if usetex else ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "text.usetex": usetex,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "legend.columnspacing": 1.4,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.color": "0.86",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.25,
        "lines.markeredgewidth": 0.5,
        "lines.markeredgecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,           # embed TrueType fonts (accepted by IEEE PDF eXpress / arXiv)
        "ps.fonttype": 42,
    })


def _plain_number(v, _pos=None):
    """0.1, 1, 10, 100, 1000 (no powers of ten)."""
    if v >= 1000:
        return f"{v:,.0f}".replace(",", "\\,") if mpl.rcParams["text.usetex"] else f"{v:,.0f}"
    return f"{v:g}"


def format_time_axis(ax, minor=True):
    """Log y axis with plain-number labels (1, 2, 5 of every decade) and 2..9 as minor ticks."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=20))
    ax.yaxis.set_major_formatter(FuncFormatter(_plain_number))
    if minor:
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=20))
        ax.yaxis.set_minor_formatter(NullFormatter())


def format_batch_axis(ax, sizes, label_every=1):
    """Log2 x axis with a tick at every batch size; every ``label_every``-th one is labelled with a plain integer."""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_minor_locator(NullLocator())
    shown = {int(v) for v in sizes[::label_every]}
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}" if int(round(v)) in shown else ""))
    lo, hi = min(sizes), max(sizes)
    ax.set_xlim(lo / 1.18, hi * 1.18)


def panel_label(ax, text, loc=(0.0, 1.02)):
    """'(a)' style label above the top-left corner of an axes."""
    ax.text(loc[0], loc[1], text, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold")


def save(fig, path, formats=("pdf",)):
    """Save ``fig`` as vector PDF at ``path`` (extension replaced by every format in ``formats``); returns the files."""
    base = os.path.splitext(path)[0]
    os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    written = []
    for fmt in formats:
        out = f"{base}.{fmt}"
        fig.savefig(out, format=fmt)
        written.append(out)
    plt.close(fig)
    return written
