"""Forward QP solve time of HPIPM (CPU, 8 OpenMP threads) on the QPs of the differentiable quadrotor MPC, next to cuPIQP-multistage on the same QPs.

    python benchmark_hpipm_forward.py --batch-sizes 64 256 1024 [--modes balance speed] [--cpus 0-7]

A forward rollout of one training batch (initial weights, paper configuration: 80 MPC steps of the figure-eight) is flown with cuPIQP-multistage while the QP data of every step
(``P_diag``, ``c``, ``b``, ``h`` of ``ocp.py``) and its solution are recorded. Every recorded batch of QPs is then solved by HPIPM and again by cuPIQP-multistage. The sum over the 80 steps is the
"QP forward" time of one Adam step (the quantity of ``benchmark_adam_step.py``): the same QPs, the same tolerance (1e-8) and iteration limit (100).

The uncondensed OCP-QP is passed to HPIPM exactly: stages k = 0..N of the variables ``(x_k, [u_k, sigma_k])`` (nx = 12, nu = 7), a final dummy stage N + 1 with ``x_{N+1} = 0`` (HPIPM has no input at
the last stage, but sigma_N exists), the ten soft rows per stage as general constraints ``C_k x_k + D_k [u_k, sigma_k] <= h_k`` (state part ``C`` and masks for the absent lower side; the rows of stage 0 and the
dummy stage are the trivial rows ``0 <= 1``), motor limits on ``u`` and ``sigma >= 0`` as input bounds (mask for the absent upper side of sigma). ``hpipm_batched`` supports this (state part ``C`` of the
general constraints, also at the last stage, and masks); build it with ``solver_interface/cpu_solvers/build_cpu_solvers.sh``.

Reported per batch size: the pure HPIPM solve time (the OpenMP solve call), the time of the whole CPU-solver path of a rollout step (device-to-host copy of the QP data, host assembly, solve, host-to-device copy of
the solutions), the number of QPs HPIPM reports as solved, the iterations, and the agreement with cuPIQP (first action and objective).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import numpy as np
import torch

from configs import make_config
from reference import sample_batch
from rollout import MpcWeights, make_setup, run_rollout
from solver_adapters import build_adapter, solver_tolerances

NX, NU, NS, NR = 12, 4, 3, 10
BIG = 1.0e8                                       # value of a dropped (masked) bound: irrelevant, but finite


def record_rollout(cfg, setup, B, steps):
    """Fly one forward rollout with cuPIQP-multistage; returns the adapter and the recorded steps (QP data and solution of every step, on the device)."""
    adapter = build_adapter("cupiqp-multistage", setup, B, **solver_tolerances(cfg, "cupiqp-multistage"))
    rec = []
    solve = adapter.solve

    def recording_solve(P, c, b, h, slot=None):
        z = solve(P, c, b, h, slot)
        rec.append(dict(P=P.clone(), c=c.clone(), b=b.clone(), h=h.clone(), z=z.clone(), converged=adapter.last_converged.clone(), iters=adapter.last_iterations.clone()))
        return z
    adapter.solve = recording_solve
    wts = MpcWeights(cfg)
    tau, x0, _ = sample_batch(cfg, B, cfg.seeds["train"])
    with torch.no_grad():
        run_rollout(setup, adapter, wts(), tau, x0, steps)
    adapter.solve = solve
    return adapter, rec


def time_cupiqp(adapter, rec, repeats):
    """Seconds for the batched solves of all recorded steps (GPU synchronized around every solve)."""
    best = 1e9
    for _ in range(repeats):
        t = 0.0
        for s in rec:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            adapter.solve(s["P"], s["c"], s["b"], s["h"])
            torch.cuda.synchronize()
            t += time.perf_counter() - t0
        best = min(best, t)
    return best


class HpipmQp:
    """The benchmark OCP-QP as the batched HPIPM problem (see the module docstring); the shared data are built once, the per-step data by ``step_data``."""

    def __init__(self, setup, cfg, P0, mode, cpus, tol, max_iter):
        from solver_interface.cpu_solvers.hpipm_batched import OcpBatchedSolver
        o = setup.ocp
        self.N, self.Nh = o.N, o.N + 1                                  # HPIPM horizon: stages 0..N plus the dummy stage N + 1
        Nh, d = self.Nh, o.d
        f = lambda t: t.detach().cpu().numpy().astype(np.float64)
        Pd, A, Bm = f(P0), f(o.A), f(o.B)
        Gd, xl, xu = f(o.G_diag), f(o.x_l), f(o.x_u)
        nu = NU + NS
        self.A = np.zeros((Nh, NX, NX)); self.A[:o.N] = A                # the last transition x_{N+1} = 0
        self.Bm = np.zeros((Nh, NX, nu)); self.Bm[:o.N, :, :NU] = Bm
        self.Q = np.zeros((Nh + 1, NX, NX)); self.R = np.zeros((Nh, nu, nu))
        self.Q[:o.S] = Pd[:, :NX, :NX]; self.R[:o.S] = Pd[:, NX:, NX:]
        self.C = np.zeros((Nh + 1, NR, NX)); self.C[:o.S] = Gd[:, :, :NX]
        self.D = np.zeros((Nh, NR, nu)); self.D[:o.S] = Gd[:, :, NX:]
        self.lbu = np.zeros((Nh, nu)); self.ubu = np.zeros((Nh, nu))
        self.lbu[:o.S] = xl[:, NX:]; self.ubu[:o.S] = np.where(np.isfinite(xu[:, NX:]), xu[:, NX:], BIG)
        self.lbu_mask = np.ones((Nh, nu)); self.ubu_mask = np.ones((Nh, nu)); self.ubu_mask[:, NU:] = 0.0      # sigma has no upper bound
        self.lg = np.full((Nh + 1, NR), -BIG); self.lg_mask = np.zeros((Nh + 1, NR)); self.ug_mask = np.ones((Nh + 1, NR))
        self.solver = OcpBatchedSolver(cpus=cpus, tol=tol, max_iter=max_iter, mode=mode, dynamic_schedule=True)
        self.started = False
        self.n = Nh * (NX + nu) + NX
        self.S_, self.d = o.S, d

    def step_data(self, c, b, h):
        """Per-step arrays from numpy ``c`` (B, S, d), ``b`` (B, S + 1, 12) and ``h`` (B, S, 10)."""
        B, S, nu, Nh = c.shape[0], self.S_, NU + NS, self.Nh
        q = np.zeros((B, Nh + 1, NX)); q[:, :S] = c[:, :, :NX]
        r = np.zeros((B, Nh, nu)); r[:, :S] = c[:, :, NX:]
        ug = np.ones((B, Nh + 1, NR)); ug[:, :S] = h
        return dict(x0=np.ascontiguousarray(b[:, 0]), q=q, r=r, ug=ug)

    def solve(self, data):
        fields = dict(A=self.A, Bm=self.Bm, Q=self.Q, R=self.R, q=data["q"], r=data["r"], C=self.C, D=self.D, lg=self.lg, ug=data["ug"], lbu=self.lbu, ubu=self.ubu,
                      lbu_mask=self.lbu_mask, ubu_mask=self.ubu_mask, lg_mask=self.lg_mask, ug_mask=self.ug_mask)
        if not self.started:
            self.solver.setup(N=self.Nh, nx=NX, nu=NU + NS, ng=NR, x0=data["x0"], **fields)
            self.started = True
        else:
            self.solver.set_data(data["x0"], **fields)
        t0 = time.perf_counter()
        res = self.solver.solve()
        return res, time.perf_counter() - t0

    def to_z(self, x):
        """The OCP solution (B, S, d) of the flat HPIPM solution (B, n): stages 0..N of (x, u, sigma)."""
        return x[:, :self.S_ * self.d].reshape(x.shape[0], self.S_, self.d)


def objective(P, c, z):
    return 0.5 * torch.einsum("bsi,sij,bsj->b", z, P, z) + (c * z).sum((1, 2))


def run_hpipm(setup, cfg, rec, mode, cpus, repeats):
    qp = HpipmQp(setup, cfg, rec[0]["P"], mode, cpus, cfg.solver.tol, cfg.solver.max_iter)
    host = [dict(c=s["c"].cpu().numpy(), b=s["b"].cpu().numpy(), h=s["h"].cpu().numpy()) for s in rec]
    datas = [qp.step_data(**hs) for hs in host]
    qp.solve(datas[0])                                                                       # setup and first solve (not timed)
    solve_time = 1e9
    for _ in range(repeats):
        t = 0.0
        stat, its, sols = [], [], []
        for dta in datas:
            res, dt = qp.solve(dta)
            t += dt
            stat.append(res.status.copy()); its.append(res.iter.copy()); sols.append(res.x.copy())
        solve_time = min(solve_time, t)
    # the whole CPU-solver path of a rollout step: device -> host copy of the QP data, assembly, solve, host -> device copy of the solutions
    path_time = 1e9
    for _ in range(repeats):
        t = 0.0
        for s in rec:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dta = qp.step_data(s["c"].cpu().numpy(), s["b"].cpu().numpy(), s["h"].cpu().numpy())
            res, _ = qp.solve(dta)
            z = torch.from_numpy(qp.to_z(res.x)).cuda()
            torch.cuda.synchronize()
            t += time.perf_counter() - t0
        path_time = min(path_time, t)
    stat, its = np.stack(stat), np.stack(its)
    # agreement with cuPIQP on the problems both report as solved
    du, dobj, nz = [], [], 0
    for s, x, st in zip(rec, sols, stat):
        z_h = torch.from_numpy(qp.to_z(x)).cuda()
        ok = torch.from_numpy(st == 0).cuda() & s["converged"]
        nz += int(ok.sum())
        if ok.any():
            du.append((z_h[ok][:, 0, NX:NX + NU] - s["z"][ok][:, 0, NX:NX + NU]).abs().max().item())
            o_h, o_c = objective(s["P"], s["c"], z_h)[ok], objective(s["P"], s["c"], s["z"])[ok]
            dobj.append(((o_h - o_c).abs() / o_c.abs().clamp_min(1.0)).max().item())
    return dict(mode=mode, solve_seconds=solve_time, path_seconds=path_time, solved=int((stat == 0).sum()), total=int(stat.size), iterations_mean=float(its.mean()), iterations_max=int(its.max()),
                status_counts={int(k): int((stat == k).sum()) for k in np.unique(stat)}, max_u0_diff=max(du) if du else None, max_rel_objective_diff=max(dobj) if dobj else None, compared=nz)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="paper", choices=["debug", "development", "development_b256", "paper"])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--modes", nargs="+", default=["balance", "speed"])
    ap.add_argument("--cpus", default="0-7", help="cores of the OpenMP threads, e.g. 0-7")
    ap.add_argument("--rollout-steps", type=int, default=None, help="MPC steps of the rollout (default: the configuration)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="outputs/hpipm_forward.json")
    a = ap.parse_args()
    lo, _, hi = a.cpus.partition("-")
    cpus = list(range(int(lo), int(hi or lo) + 1))
    rows = []
    for B in a.batch_sizes:
        cfg = make_config(a.config)
        cfg.train.batch_size = B
        if a.rollout_steps:
            cfg.train.rollout_steps = a.rollout_steps
        setup = make_setup(cfg)
        steps = cfg.train.rollout_steps
        adapter, rec = record_rollout(cfg, setup, B, steps)
        t_cu = time_cupiqp(adapter, rec, a.repeats)
        row = dict(B=B, rollout_steps=steps, cupiqp_multistage_seconds=t_cu, cupiqp_unconverged=int(sum(int((~s["converged"]).sum()) for s in rec)), cupiqp_iterations_mean=float(np.mean([s["iters"].double().mean().item() for s in rec])), hpipm={})
        print(f"B={B:5d}  cuPIQP-multistage forward solves of {steps} steps: {t_cu:.3f} s  (unconverged {row['cupiqp_unconverged']}, mean iterations {row['cupiqp_iterations_mean']:.1f})", flush=True)
        for mode in a.modes:
            r = run_hpipm(setup, cfg, rec, mode, cpus, a.repeats)
            row["hpipm"][mode] = r
            print(f"          HPIPM {mode:8s} solve {r['solve_seconds']:.3f} s | with transfers {r['path_seconds']:.3f} s | solved {r['solved']}/{r['total']} | iterations mean {r['iterations_mean']:.1f} max {r['iterations_max']} "
                  f"| vs cuPIQP: max |du0| {r['max_u0_diff']:.1e}, max rel objective {r['max_rel_objective_diff']:.1e}", flush=True)
        rows.append(row)
        del rec, adapter
        torch.cuda.empty_cache()
    json.dump(dict(config=a.config, cpus=cpus, tol=make_config(a.config).solver.tol, max_iter=make_config(a.config).solver.max_iter, rows=rows), open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
