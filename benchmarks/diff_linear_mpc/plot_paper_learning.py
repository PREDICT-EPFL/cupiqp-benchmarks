"""Two paper figures from the training logs of the three solvers, in the shared style of the paper (``plot_style.py``).

    python plot_paper_learning.py --config development --out ../../paper/version_ral/figures

* ``learning_curves.pdf`` (two columns wide): (a) training loss versus Adam step and (b) versus wall-clock training time for cuPIQP (dense), Moreau and QPAX. Every solver trains on the same
  batches with the same initial weights, loss and optimizer; the loss is the mean over the rollout batch, so it fluctuates from step to step with the batch. The end of every run is marked.
* ``time_breakdown_table.tex`` (the body of the paper table, not a figure): mean time of one Adam step split into the QP solves of the forward rollout, the QP backward passes, and everything
  else (QP data assembly, plant steps, loss, optimizer), for every solver with its compact per-step state (cuPIQP: refactorize, Moreau: autograd graph cache, QPAX: residual cache), from the
  ``--profile`` training runs ``outputs/<config>_<solver>`` (the same runs that give the training times of the figure).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from plot_style import DOUBLE_COL, SINGLE_COL, SOLVER_STYLE, apply_style, panel_label, save  # noqa: E402

SOLVERS = ("cupiqp", "cupiqp-multistage", "cupiqp-sparse", "moreau", "qpax")
STYLE_KEY = {"cupiqp": "cupiqp-dense", "cupiqp-multistage": "cupiqp-multistage", "cupiqp-sparse": "cupiqp-sparse", "moreau": "moreau", "qpax": "qpax"}
NAMES = {"cupiqp": "cuPIQP-dense", "cupiqp-multistage": "cuPIQP-multistage", "cupiqp-sparse": "cuPIQP-sparse", "moreau": "Moreau", "qpax": "QPAX"}
FORMULATION = {"cupiqp": "condensed", "cupiqp-multistage": "uncondensed", "cupiqp-sparse": "uncondensed", "moreau": "uncondensed", "qpax": "condensed"}
# curves: every solver with the same width and translucency (that of the former cuPIQP-sparse style) and solid lines; the z-order keeps the coinciding
# curves of panel (a) visible in a fixed stacking order
CURVE = {s: dict(lw=3.2, alpha=0.5, zorder=z, ls="-") for s, z in (("cupiqp", 2), ("cupiqp-sparse", 3), ("cupiqp-multistage", 4), ("moreau", 5), ("qpax", 6))}


def learning_curves(config, out):
    logs = {s: json.load(open(f"outputs/{config}_{s}/log.json")) for s in SOLVERS}
    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.15), gridspec_kw=dict(wspace=0.22))
    for s in SOLVERS:
        st = SOLVER_STYLE[STYLE_KEY[s]]
        its = logs[s]["iterations"]
        loss = np.array([i["loss"] for i in its])
        t = np.array([i["train_seconds"] for i in its])
        step = np.arange(1, len(its) + 1)
        for a, x in ((ax[0], step), (ax[1], t)):
            a.plot(x, loss, color=st["color"], label=NAMES[s], **CURVE[s])
        ax[1].plot(t[-1], loss[-1], marker=st["marker"], markersize=st["ms"] + 1.6, color=st["color"], markeredgecolor="white", markeredgewidth=0.6, zorder=6, linestyle="none")
        # end-of-run time under its marker; the two close ones (multistage, sparse) are aligned away from each other so that every label stays at its own marker
        dx, ha = {"cupiqp-multistage": (4, "right"), "cupiqp-sparse": (-4, "left")}.get(s, (0, "center"))
        ax[1].annotate(f"{t[-1]:.0f} s", (t[-1], loss[-1]), xytext=(dx, -7), textcoords="offset points", ha=ha, va="top", fontsize=7, color=st["color"] if s != "qpax" else "0.35")
    # the time axis follows the slowest solver, so that every run is shown to its end (the B=64 runs end at 207 s, the B=256 runs at 717 s)
    t_max = max(logs[s]["iterations"][-1]["train_seconds"] for s in SOLVERS)
    ax[0].set(xlabel="Adam step", ylabel="Training loss", xlim=(0, 61))
    ax[1].set(xlabel="Training wall-clock time [s]", xlim=(0, 1.09 * t_max))
    ax[0].xaxis.set_major_locator(MultipleLocator(10))
    ax[1].xaxis.set_major_locator(MultipleLocator(50 if t_max < 300 else 100 if t_max < 600 else 200))
    for a in ax:
        a.set_ylim(0.0040, 0.0215)
        a.yaxis.set_major_locator(MultipleLocator(0.005))
        a.yaxis.set_minor_locator(MultipleLocator(0.001))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax[1].tick_params(labelleft=False)
    ax[0].text(0.97, 0.93, "all solvers coincide", transform=ax[0].transAxes, ha="right", va="top", fontsize=7, style="italic", color="0.25")
    handles, labels = ax[1].get_legend_handles_labels()
    ax[1].legend(handles, labels, loc="upper right", ncol=1, fontsize=7.5, handlelength=2.4)
    panel_label(ax[0], "(a)")
    panel_label(ax[1], "(b)")
    save(fig, os.path.join(out, "learning_curves.pdf"))


def breakdown_table(config, out):
    rows = {}
    for s in SOLVERS:
        log = json.load(open(f"outputs/{config}_{s}/log.json"))                        # the --profile training run itself: its 60 steps give both this table and the training times of the figure
        its = log["iterations"]
        m = lambda k: float(np.mean([i[k] for i in its]))
        qf, qb, total = m("qp_forward_seconds"), m("qp_backward_seconds"), m("seconds")
        peak = log["peak_device_mib"]
        rows[s] = dict(qp_forward=qf, qp_backward=qb, other=total - qf - qb, total=total, peak_mib=peak)
    cell = lambda v, tot: f"{v:.2f} ({100 * v / tot:.0f}\\%)"
    lines = [(f"{NAMES[s]} & {FORMULATION[s]} & {cell(r['qp_forward'], r['total'])} & {cell(r['qp_backward'], r['total'])} & {cell(r['other'], r['total'])} & {r['total']:.2f} & "
              f"{r['peak_mib'] / 1024:.1f} \\\\").replace("cuPIQP", "\\cupiqp{}") for s, r in rows.items()]
    with open(os.path.join(out, "time_breakdown_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    json.dump(rows, open(f"outputs/time_breakdown_{config}.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="development")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    learning_curves(a.config, a.out)
    breakdown_table(a.config, a.out)
    print("wrote figure and table to", a.out)
