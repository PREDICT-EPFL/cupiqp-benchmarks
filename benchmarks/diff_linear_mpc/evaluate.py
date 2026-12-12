"""Closed-loop evaluation of MPC weights on a fixed sample set: tracking, effort, constraint and solver statistics.

    python evaluate.py --run outputs/<run>            # held-out evaluation of the final weights of a training run

Metrics (per batch member and control step, then aggregated): RMS and maximum position error, RMS velocity error, RMS roll/pitch error, control effort ``mean |u|^2`` and control-rate norm
``mean |u_k - u_{k-1}|`` (normalized thrust deviations), hard-limit violation (largest excess of ``u`` over its limits), soft-state violation (largest excess of the physical limits and mean slack
sum), fractions of steps with an active constraint (motor bound; state constraint at the first planned step and anywhere in the horizon), the QP failure rate (problems the solver itself reports
as not converged, all counted, none dropped) and iteration statistics.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from configs import Config, make_config
from reference import sample_batch
from rollout import make_setup, run_rollout
from solver_adapters import build_adapter, solver_tolerances


def metrics_from_rollout(setup, info):
    cfg, mpc = setup.cfg, setup.mpc
    x, ref, u = info["x"], info["ref"], info["u"]
    dt = cfg.timing.dt_mpc
    pos_err = (x[1:, :, 0:3] - ref[1:, :, 0:3]).norm(dim=2)                         # (T, B)
    vel_err = (x[1:, :, 3:6] - ref[1:, :, 3:6]).norm(dim=2)
    att_err = (x[1:, :, 6:8] - ref[1:, :, 6:8]).norm(dim=2)
    c = cfg.constraints
    viol = dict(tilt=(x[1:, :, 6:8].abs() - c.tilt).clamp(min=0).amax(2), rate=(x[1:, :, 9:11].abs() - c.rate).clamp(min=0).amax(2),
                altitude=((x[1:, :, 2] - ref[1:, :, 2]).abs() - c.altitude).clamp(min=0))
    u_prev = torch.cat([torch.zeros_like(u[:1]), u[:-1]])
    hard_violation = torch.maximum((u - mpc.umax).clamp(min=0), (-1.0 - u).clamp(min=0)).max().item()
    out = dict(
        pos_rms=pos_err.pow(2).mean().sqrt().item(), pos_max=pos_err.max().item(), vel_rms=vel_err.pow(2).mean().sqrt().item(), att_rms=att_err.pow(2).mean().sqrt().item(),
        effort=(u ** 2).sum(2).mean().item(), control_rate=(u - u_prev).norm(dim=2).mean().item(),
        hard_violation_max=hard_violation, soft_violation_max={k: v.max().item() for k, v in viol.items()},
        soft_violation_mean={k: v.mean().item() for k, v in viol.items()}, slack_sum_mean=info["slack_sum"].mean().item(),
        active_hard=info["active_hard"].float().mean().item(), active_first_stage=info["active_first"].float().mean().item(), active_horizon=info["active_soft"].float().mean().item(),
        slack_active=info["slack_active"].float().mean().item(), qp_failure_rate=info["unconverged"].float().mean().item(),
        loss_terms={k: v for k, v in info.items() if isinstance(v, float)})
    if info.get("iterations") is not None:
        it = info["iterations"]
        out["iterations"] = dict(mean=it.mean().item(), p95=float(np.quantile(it.cpu().numpy(), 0.95)), max=it.max().item())
    out["pos_error_vs_time"] = dict(t=(dt * torch.arange(1, pos_err.shape[0] + 1)).tolist(), mean=pos_err.mean(1).tolist(), p95=np.quantile(pos_err.cpu().numpy(), 0.95, axis=1).tolist())
    return out


def evaluate_weights(setup, adapter, w, tau, x0, steps):
    with torch.no_grad():
        loss, info = run_rollout(setup, adapter, w, tau, x0, steps, record=True)
    m = metrics_from_rollout(setup, info)
    m["loss"] = loss.item()
    return m, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="output directory of a training run (reads config.json and log.json)")
    ap.add_argument("--solver", default=None, help="solver used for the evaluation (default: the one of the run)")
    ap.add_argument("--split", default="heldout", choices=["train", "validation", "heldout", "timing"])
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="MPC steps of the evaluation rollout (default: three periods)")
    a = ap.parse_args()
    log = json.load(open(os.path.join(a.run, "log.json")))
    cfg = Config_from_json(os.path.join(a.run, "config.json"))
    setup = make_setup(cfg)
    B = a.batch_size or cfg.train.batch_size
    steps = a.steps or int(round(3 * cfg.reference.period / cfg.timing.dt_mpc))
    adapter = build_adapter(a.solver or log["solver"], setup, B, **solver_tolerances(cfg, a.solver or log["solver"]))
    tau, x0, _ = sample_batch(cfg, B, cfg.seeds[a.split])
    out, traj = {}, {}
    for label, w in (("initial", log["initial_weights"]), ("trained", log["final_weights"])):
        m, info = evaluate_weights(setup, adapter, torch.tensor(w, device="cuda", dtype=torch.float64), tau, x0, steps)
        out[label] = m
        traj[f"{label}_x"], traj[f"{label}_ref"], traj[f"{label}_u"] = (info[k].cpu().numpy() for k in ("x", "ref", "u"))
        print(f"{label:8s}: pos RMS {m['pos_rms'] * 1e3:7.2f} mm, max {m['pos_max'] * 1e3:7.1f} mm, vel RMS {m['vel_rms']:.4f}, att RMS {m['att_rms']:.4f} rad, effort {m['effort']:.4f}, "
              f"active first-stage {100 * m['active_first_stage']:.1f}%, QP failures {100 * m['qp_failure_rate']:.3f}%")
    np.savez_compressed(os.path.join(a.run, f"eval_{a.split}.npz"), **traj)
    json.dump(dict(split=a.split, batch_size=B, steps=steps, solver=a.solver or log["solver"], results=out), open(os.path.join(a.run, f"eval_{a.split}.json"), "w"), indent=1)


def Config_from_json(path):
    d = json.load(open(path))
    cfg = make_config("paper")
    for sec, vals in d.items():
        if sec == "name":
            cfg.name = vals
        elif sec == "seeds":
            cfg.seeds = vals
        else:
            obj = getattr(cfg, sec)
            for k, v in vals.items():
                setattr(obj, k, tuple(v) if isinstance(v, list) else v)
    return cfg


if __name__ == "__main__":
    main()
