"""Time of one Adam step of the closed-loop training and its split into QP forward, QP backward and the rest, for several batch sizes (``train.py --profile`` in its own process per case).

    python benchmark_adam_step.py --solvers cupiqp-multistage --batch-sizes 64 256 1024 --steps 20 [--config paper]

One Adam step = rollout of ``rollout_steps`` MPC steps with one differentiable batched QP solve each (forward), backward pass through the whole rollout (one QP backward per step) and the Adam update.
Everything is GPU-synchronized at the boundaries of the measured regions (what ``--profile`` does; its overhead is below 1.5%, see ``profile_overhead.py``); the warm-up (kernel compilation,
graph capture) is excluded. "QP forward" is the time inside the batched QP solves of the forward pass, "QP backward" the time inside the QP backward passes (checkpoint refactorization + adjoint); "other" is
everything else of the step: the rest of the forward rollout (dynamics, reference, loss, QP data), the autograd of the rest of the backward pass and the optimizer.
Writes ``outputs/adam_step_<config>.json`` and ``.md``.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="paper", choices=["debug", "development", "development_b256", "paper"])
    ap.add_argument("--solvers", nargs="+", default=["cupiqp-multistage"])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--rollout-steps", type=int, default=None)
    ap.add_argument("--freeze-weights", action="store_true", help="identical QPs at every step: initial weights, one fixed batch (see train.py)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or a.config
    rows = []
    for solver in a.solvers:
        for B in a.batch_sizes:
            out = f"outputs/adam_step_{tag}_{solver}_B{B}"
            cmd = [sys.executable, "train.py", "--config", a.config, "--solver", solver, "--batch-size", str(B), "--iterations", str(a.steps), "--val-every", "1000", "--profile", "--out", out]
            if a.freeze_weights:
                cmd += ["--freeze-weights"]
            if a.rollout_steps:
                cmd += ["--rollout-steps", str(a.rollout_steps)]
            r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3"))
            if r.returncode != 0:
                err = [ln for ln in (r.stderr + r.stdout).strip().splitlines() if "Error" in ln or "error" in ln][-1:]
                rows.append(dict(solver=solver, B=B, failed=True, error=err[0][:200] if err else (r.stderr[-300:] if r.stderr else "")))
                print(f"{solver:18s} B={B:5d}  FAILED: {rows[-1]['error']}", flush=True)
                continue
            log = json.load(open(os.path.join(out, "log.json")))
            its = log["iterations"]
            col = lambda k: np.array([i[k] for i in its])
            step, qf, qb = col("seconds"), col("qp_forward_seconds"), col("qp_backward_seconds")
            fwd_other = col("forward_seconds") - qf
            bwd_other = col("backward_seconds") - qb
            opt = col("optimizer_seconds")
            tot = step                                                             # the profiled step: forward + backward + optimizer
            row = dict(solver=solver, B=B, failed=False, steps=len(its), rollout_steps=json.load(open(os.path.join(out, "config.json")))["train"]["rollout_steps"],
                       step_mean=float(step.mean()), step_std=float(step.std()), step_min=float(step.min()), step_max=float(step.max()), step_median=float(np.median(step)),
                       qp_forward=float(qf.mean()), qp_backward=float(qb.mean()), forward_other=float(fwd_other.mean()), backward_other=float(bwd_other.mean()), optimizer=float(opt.mean()),
                       other=float((fwd_other + bwd_other + opt).mean()), peak_device_mib=log["peak_device_mib"], baseline_device_mib=log["baseline_device_mib"],
                       unconverged_problems=int(log["adapter_stats"].get("unconverged_problems", 0)), no_gradient_steps=int(log["adapter_stats"].get("no_gradient_steps", 0)),
                       solves=int(log["adapter_stats"].get("solves", 0)), loss_first=float(col("loss")[0]), loss_last=float(col("loss")[-1]), per_step=step.tolist())
            rows.append(row)
            f = lambda v: f"{v:7.3f} s ({100 * v / row['step_mean']:4.1f}%)"
            print(f"{solver:18s} B={B:5d}  step {row['step_mean']:7.3f} +- {row['step_std']:.3f} s | QP forward {f(row['qp_forward'])} | QP backward {f(row['qp_backward'])} | other {f(row['other'])} "
                  f"| peak {row['peak_device_mib']:.0f} MiB | unconverged {row['unconverged_problems']}/{row['solves'] * B if row['solves'] else 0}", flush=True)
    json.dump(dict(config=a.config, steps=a.steps, rows=rows), open(f"outputs/adam_step_{tag}.json", "w"), indent=1)
    with open(f"outputs/adam_step_{tag}.md", "w") as fh:
        fh.write("| solver | B | rollout steps | Adam step [s] (mean +- std) | QP forward [s] (%) | QP backward [s] (%) | other [s] (%) | peak memory [MiB] |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            if r["failed"]:
                fh.write(f"| {r['solver']} | {r['B']} | failed: {r['error']} | | | | | |\n")
            else:
                p = lambda v: f"{v:.3f} ({100 * v / r['step_mean']:.0f}%)"
                fh.write(f"| {r['solver']} | {r['B']} | {r['rollout_steps']} | {r['step_mean']:.3f} +- {r['step_std']:.3f} | {p(r['qp_forward'])} | {p(r['qp_backward'])} | {p(r['other'])} | {r['peak_device_mib']:.0f} |\n")
    print("saved", f"outputs/adam_step_{tag}.json / .md")


if __name__ == "__main__":
    main()
