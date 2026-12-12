"""Train the learned MPC cost weights through the closed-loop rollout and the batched QP solves.

    python train.py --config debug --solver cupiqp                      # a few seconds
    python train.py --config paper --solver cupiqp --out outputs/paper_cupiqp

One Adam step differentiates through the complete closed-loop rollout (every MPC step, one batched QP solve, nothing detached between steps) of a fresh training batch (phases and initial
perturbations on the fixed figure-eight, seed ``seeds.train + iteration``, identical for every solver), averaged over batch and time. All solvers see the same initial weights, batches, outer
loss and optimizer hyperparameters. Per optimizer step the wall time (GPU synchronized before and after), loss, weights, QP failure counts and the device memory in use are logged;
validation metrics on the fixed validation set are logged every ``--val-every`` steps (excluded from the training time).

With ``--profile`` the step is additionally split (GPU synchronized at every boundary) into forward rollout, backward and optimizer update, and the time spent inside the QP solves of the forward
pass and inside the QP backward passes (re-solve plus adjoint) is accumulated. These extra synchronizations are the only difference to a normal run; ``profile_overhead.py`` measures their cost.
"""
import argparse
import json
import os
import time
import types

import torch

from configs import make_config
from evaluate import evaluate_weights
from reference import sample_batch
from rollout import MpcWeights, make_setup, run_rollout
from solver_adapters import SOLVERS, build_adapter, solver_tolerances
from utils import PeakMemory, Timer


def _now():
    torch.cuda.synchronize()
    return time.perf_counter()


def train(cfg, solver, out_dir, iterations=None, val_every=10, val_batch=64, verbose=True, resume_weights=None, profile=False, backward_mode="cached", freeze_weights=False):
    iterations = iterations or cfg.train.iterations
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, "config.json"))
    setup = make_setup(cfg)
    B, steps = cfg.train.batch_size, cfg.train.rollout_steps
    # backward_mode "cached": the compact state per rollout step of every solver (cuPIQP dense, sparse and multistage: refactorize, i.e. the adjoint in Torch from the final primal-dual point; Moreau: autograd
    # graph; QPAX: residuals); "recompute": re-solve every QP in the backward pass; "full_solver_cache": cuPIQP only, one complete solver per step (diagnostic)
    library = solver in ("cupiqp-sparse", "cupiqp-multistage")
    if backward_mode == "recompute":
        kw = {}
    elif solver == "cupiqp":
        kw = dict(backward_mode="full_solver_cache" if backward_mode == "full_solver_cache" else "refactorize", slots=steps)
    elif library:
        kw = dict(backward_mode="full_solver_cache" if backward_mode == "full_solver_cache" else "refactorize", slots=steps)
    elif backward_mode == "full_solver_cache":
        raise ValueError("full_solver_cache is a cuPIQP diagnostic mode")
    else:
        kw = dict(slots=steps)
    adapter = build_adapter(solver, setup, B, **solver_tolerances(cfg, solver), **kw)
    adapter_val = adapter if val_batch == B else build_adapter(solver, setup, val_batch, **solver_tolerances(cfg, solver))
    wts = MpcWeights(cfg)
    opt = torch.optim.Adam(wts.parameters(), lr=0.0 if freeze_weights else cfg.train.lr)
    val_tau, val_x0, _ = sample_batch(cfg, val_batch, cfg.seeds["validation"])
    val_steps = int(round(cfg.reference.period / cfg.timing.dt_mpc))
    log = dict(solver=solver, config=cfg.name, backward_mode=adapter.backward_mode, initial_weights=wts().tolist(), iterations=[], validation=[])
    # warm-up (kernel compilation, graph capture, allocation): one forward and backward pass on a throw-away batch, excluded from every timing; the weights are not touched
    t_setup = time.perf_counter()
    tau, x0, _ = sample_batch(cfg, B, cfg.seeds["timing"])
    run_rollout(setup, adapter, wts(), tau, x0, steps)[0].backward()
    wts.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    adapter.stats.update(solves=0, unconverged_problems=0, no_gradient_steps=0, qp_forward_seconds=0.0, qp_backward_seconds=0.0, qp_backward_assembly_seconds=0.0, qp_backward_factor_seconds=0.0)
    adapter.profile = profile
    log["setup_seconds"] = time.perf_counter() - t_setup
    t_train = 0.0
    with PeakMemory() as mem:
        for it in range(iterations):
            tau, x0, _ = sample_batch(cfg, B, cfg.seeds["train"] + (0 if freeze_weights else it))
            qf0, qb0 = adapter.stats["qp_forward_seconds"], adapter.stats["qp_backward_seconds"]
            qa0, qc0 = adapter.stats["qp_backward_assembly_seconds"], adapter.stats["qp_backward_factor_seconds"]
            if profile:                       # forward / backward / optimizer split: two more synchronizations per step, see the module docstring
                t0 = _now()
                loss, info = run_rollout(setup, adapter, wts(), tau, x0, steps)
                t1 = _now()
                opt.zero_grad()
                loss.backward()
                t2 = _now()
                opt.step()
                t3 = _now()
                t = types.SimpleNamespace(seconds=t3 - t0)
                split = dict(forward_seconds=t1 - t0, backward_seconds=t2 - t1, optimizer_seconds=t3 - t2, qp_forward_seconds=adapter.stats["qp_forward_seconds"] - qf0,
                             qp_backward_seconds=adapter.stats["qp_backward_seconds"] - qb0,
                             qp_backward_assembly_seconds=adapter.stats["qp_backward_assembly_seconds"] - qa0, qp_backward_factor_seconds=adapter.stats["qp_backward_factor_seconds"] - qc0)
            else:
                with Timer() as t:
                    loss, info = run_rollout(setup, adapter, wts(), tau, x0, steps)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                split = {}
            t_train += t.seconds
            row = dict(iteration=it, loss=loss.item(), seconds=t.seconds, train_seconds=t_train, **split, weights=wts().tolist(), **{f"term_{k}": v for k, v in info.items()},
                       unconverged_problems=adapter.stats["unconverged_problems"], no_gradient_steps=adapter.stats["no_gradient_steps"])
            if (it + 1) % val_every == 0 or it == 0 or it == iterations - 1:
                m, _ = evaluate_weights(setup, adapter_val, wts().detach(), val_tau, val_x0, val_steps)
                row["validation"] = dict(iteration=it + 1, train_seconds=t_train, pos_rms=m["pos_rms"], pos_max=m["pos_max"], loss=m["loss"])
                log["validation"].append(row["validation"])
            log["iterations"].append(row)
            if verbose and (it % max(1, iterations // 20) == 0 or it == iterations - 1):
                v = row.get("validation")
                print(f"[{solver}] it {it + 1:4d}/{iterations} loss {loss.item():.5f}  {t.seconds:6.2f} s/step" + (f"  | validation pos RMS {v['pos_rms'] * 1e3:.2f} mm" if v else ""), flush=True)
    log.update(final_weights=wts().tolist(), total_train_seconds=t_train, seconds_per_step=t_train / iterations, peak_device_mib=mem.peak, baseline_device_mib=mem.baseline,
               peak_above_baseline_mib=mem.peak_above_baseline, torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20, adapter_stats=adapter.stats)
    with open(os.path.join(out_dir, "log.json"), "w") as f:
        json.dump(log, f)
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="debug", choices=["debug", "development", "development_b256", "paper"])
    ap.add_argument("--solver", default="cupiqp", choices=list(SOLVERS))
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None, help="override the batch size of the configuration")
    ap.add_argument("--rollout-steps", type=int, default=None, help="override the number of MPC steps of a training rollout")
    ap.add_argument("--out", default=None)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-batch", type=int, default=64)
    ap.add_argument("--backward-mode", default="cached", choices=["cached", "recompute", "full_solver_cache"], help="cached: compact state per rollout step (default), recompute: re-solve in backward, full_solver_cache: cuPIQP diagnostic")
    ap.add_argument("--freeze-weights", action="store_true", help="timing runs on identical QPs: Adam with learning rate 0 and the same batch at every step (the initial weights are never changed)")
    ap.add_argument("--profile", action="store_true", help="log the forward / backward / optimizer time split and the time inside QP solves (adds synchronizations)")
    a = ap.parse_args()
    cfg = make_config(a.config)
    if a.batch_size:
        cfg.train.batch_size = a.batch_size
    if a.rollout_steps:
        cfg.train.rollout_steps = a.rollout_steps
    out = a.out or os.path.join("outputs", f"{a.config}_{a.solver}")
    log = train(cfg, a.solver, out, a.iterations, a.val_every, a.val_batch, profile=a.profile, backward_mode=a.backward_mode, freeze_weights=a.freeze_weights)
    print(f"done: {log['total_train_seconds']:.1f} s of training ({log['seconds_per_step']:.2f} s per step), peak device memory {log['peak_device_mib']:.0f} MiB; weights {[round(v, 3) for v in log['final_weights']]}")


if __name__ == "__main__":
    main()
