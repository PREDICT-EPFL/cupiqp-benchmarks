"""Figures and tables of a pipeline run: reads ``outputs/<config>_<solver>/`` of every solver and writes PDF figures and ``summary.csv`` into ``outputs/<config>_figures/``.

    python plotting.py --config development
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from configs import WEIGHT_GROUPS as _GROUPS  # noqa: E402

WEIGHT_GROUPS = list(_GROUPS)

COLORS = {"cupiqp": "#0072B2", "cupiqp-sparse": "#009E73", "cupiqp-multistage": "#D55E00", "moreau": "#E69F00", "qpax": "#999999"}
LABELS = {"cupiqp": "cuPIQP-dense", "cupiqp-sparse": "cuPIQP-sparse", "cupiqp-multistage": "cuPIQP-multistage", "moreau": "Moreau", "qpax": "QPAX"}


def load(config, solvers, root="outputs"):
    runs = {}
    for s in solvers:
        d = os.path.join(root, f"{config}_{s}")
        if os.path.exists(os.path.join(d, "log.json")):
            run = dict(log=json.load(open(os.path.join(d, "log.json"))), dir=d)
            if os.path.exists(os.path.join(d, "eval_heldout.json")):
                run["eval_heldout_json"] = json.load(open(os.path.join(d, "eval_heldout.json")))
                run["eval_heldout_npz"] = np.load(os.path.join(d, "eval_heldout.npz"))
            runs[s] = run
    return runs


def _save(fig, out, name):
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_all(config, solvers, root="outputs"):
    runs = load(config, solvers, root)
    out = os.path.join(root, f"{config}_figures")
    os.makedirs(out, exist_ok=True)
    # loss and validation position error versus wall-clock training time
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for s, r in runs.items():
        its = r["log"]["iterations"]
        ax[0].plot([i["train_seconds"] for i in its], [i["loss"] for i in its], color=COLORS[s], label=LABELS[s])
        v = r["log"]["validation"]
        ax[1].plot([x["train_seconds"] for x in v], [1e3 * x["pos_rms"] for x in v], "o-", color=COLORS[s], label=LABELS[s])
    ax[0].set(xlabel="training wall time [s]", ylabel="training loss"); ax[1].set(xlabel="training wall time [s]", ylabel="validation position RMS [mm]")
    ax[0].legend(); ax[0].grid(alpha=.3); ax[1].grid(alpha=.3)
    _save(fig, out, "loss_and_validation_vs_time")
    # weights versus wall-clock time
    fig, axs = plt.subplots(2, 4, figsize=(13, 5), sharex=True)
    for g, a in enumerate(axs.flat):
        for s, r in runs.items():
            its = r["log"]["iterations"]
            a.plot([i["train_seconds"] for i in its], [i["weights"][g] for i in its], color=COLORS[s], label=LABELS[s])
        a.set_title(WEIGHT_GROUPS[g] if g < len(WEIGHT_GROUPS) else str(g), fontsize=9); a.grid(alpha=.3)
    for a in axs[1]:
        a.set_xlabel("training wall time [s]")
    axs[0, 0].legend(fontsize=7)
    _save(fig, out, "weights_vs_time")
    # time per optimizer step and peak memory
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    ss = list(runs)
    ax[0].bar([LABELS[s] for s in ss], [runs[s]["log"]["seconds_per_step"] for s in ss], color=[COLORS[s] for s in ss]); ax[0].set_ylabel("time per Adam step [s]")
    ax[1].bar([LABELS[s] for s in ss], [runs[s]["log"]["peak_device_mib"] for s in ss], color=[COLORS[s] for s in ss]); ax[1].set_ylabel("peak device memory [MiB]")
    _save(fig, out, "step_time_and_memory")
    # held-out metrics, constraint statistics
    ev = {s: r["eval_heldout_json"]["results"] for s, r in runs.items() if "eval_heldout_json" in r}
    if ev:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        for s, e in ev.items():
            for lab, ls in (("initial", "--"), ("trained", "-")):
                pe = e[lab]["pos_error_vs_time"]
                ax[0].plot(pe["t"], 1e3 * np.array(pe["mean"]), ls, color=COLORS[s], label=f"{LABELS[s]} {lab}", alpha=1 if lab == "trained" else .5)
        ax[0].set(xlabel="time [s]", ylabel="held-out mean position error [mm]"); ax[0].legend(fontsize=6); ax[0].grid(alpha=.3)
        keys = ["active_hard", "active_first_stage", "active_horizon", "slack_active", "qp_failure_rate"]
        w = 0.8 / len(ev)
        for j, (s, e) in enumerate(ev.items()):
            ax[1].bar(np.arange(len(keys)) + j * w, [100 * e["trained"][k] for k in keys], w, color=COLORS[s], label=LABELS[s])
        ax[1].set_xticks(np.arange(len(keys)) + 0.4 - w / 2); ax[1].set_xticklabels(keys, rotation=20, fontsize=7); ax[1].set_ylabel("% of control steps (trained weights)"); ax[1].legend(fontsize=7)
        _save(fig, out, "heldout_error_and_constraints")
    # 3D trajectory of the first solver that has one
    for s, r in runs.items():
        if "eval_heldout_npz" in r:
            d = r["eval_heldout_npz"]
            fig = plt.figure(figsize=(11, 4.5))
            for k, lab in enumerate(("initial", "trained")):
                a = fig.add_subplot(1, 2, k + 1, projection="3d")
                ref = d[f"{lab}_ref"][:, 0]; x = d[f"{lab}_x"][:, 0]
                a.plot(ref[:, 0], ref[:, 1], ref[:, 2], "k--", label="reference"); a.plot(x[:, 0], x[:, 1], x[:, 2], color=COLORS[s], label=f"{lab} weights")
                a.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", title=f"{LABELS[s]}, {lab}", zlim=(0.8, 1.2)); a.set_box_aspect((2, 1, 0.8)); a.legend(fontsize=7)
            _save(fig, out, "trajectory_3d")
            break
    # table
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["solver", "seconds_per_step", "total_train_seconds", "peak_device_mib", "final_loss", "validation_pos_rms_mm_final", "heldout_pos_rms_mm_initial", "heldout_pos_rms_mm_trained",
                     "qp_unconverged_problems", "no_gradient_steps"] + [f"w_{g}" for g in WEIGHT_GROUPS])
        for s, r in runs.items():
            L = r["log"]
            e = ev.get(s)
            wr.writerow([s, L["seconds_per_step"], L["total_train_seconds"], L["peak_device_mib"], L["iterations"][-1]["loss"], 1e3 * L["validation"][-1]["pos_rms"],
                         1e3 * e["initial"]["pos_rms"] if e else "", 1e3 * e["trained"]["pos_rms"] if e else "", L["adapter_stats"]["unconverged_problems"], L["adapter_stats"]["no_gradient_steps"]] + L["final_weights"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="development")
    ap.add_argument("--solvers", nargs="+", default=["cupiqp", "moreau", "qpax"])
    a = ap.parse_args()
    print("wrote", plot_all(a.config, a.solvers))
