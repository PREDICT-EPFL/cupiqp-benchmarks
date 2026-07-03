"""
Run the batched chain-of-mass OCP-QP benchmark and save JSON.

This compares cuPIQP's structure-exploiting OCP solver (``cupiqp-ocp``) against
the generic sparse GPU solver (``cupiqp-sparse``) on a batch of chain-of-mass
optimal-control QPs that share dynamics/cost/bounds and differ only in their
initial state. HPIPM (CPU, run serially) is included as a trusted correctness
reference; the GPU solvers' primal solutions are compared against it (absolute
and relative), and no KKT residual check is run.

The outer loop is batch size; the inner loop is solver. All batch sizes are
prefixes of the largest one, so cross-B comparisons share the same problem
family. This script only runs the benchmark and writes JSON; run
``plot_results.py`` on the JSON to produce the figures.
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import gc
import json
import sys
import traceback
from pathlib import Path

_repo_root = str(Path(__file__).resolve().parent.parent.parent)
_batch_dir = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _repo_root)
sys.path.insert(0, _batch_dir)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import nvtx

from batched_solver_interface import CupiqpSparseBatchedSolver
from typedef import SparseBatchedQPDataHost, UniformBatchedCsrMatrixHost
from chain_mass_batched_problem import generate_batched_chain_mass, OcpBatchSpec
from ocp_batched_solver import CupiqpOcpBatchedSolver
from hpipm_batched_solver import HpipmOcpBatchedSolver
from piqp_batched_solver import PiqpMultistageBatchedSolver
from validation import primal_diff_vs_ref


# Solvers that need the per-stage OCP spec passed to their constructor.
_OCP_SOLVERS = {
    "cupiqp-ocp": CupiqpOcpBatchedSolver,
    "hpipm": HpipmOcpBatchedSolver,
}
# Solvers that consume the flat sparse QP data directly (no OCP spec).
_FLAT_SOLVERS = {
    "cupiqp-sparse": CupiqpSparseBatchedSolver,
    "piqp-multistage": PiqpMultistageBatchedSolver,
}
SOLVER_NAMES = ["cupiqp-ocp", "cupiqp-sparse", "piqp-multistage", "hpipm"]


def _slice_batch(data: SparseBatchedQPDataHost, spec: OcpBatchSpec, B: int):
    """Take the leading ``B`` problems of a batch (same shared sparsity)."""
    if B > spec.B:
        raise ValueError(f"B={B} exceeds generated batch {spec.B}.")
    data_B = SparseBatchedQPDataHost(
        P=UniformBatchedCsrMatrixHost(pattern=data.P.pattern, values=data.P.values[:B]),
        c=data.c[:B],
        A=UniformBatchedCsrMatrixHost(pattern=data.A.pattern, values=data.A.values[:B]),
        b=data.b[:B],
        G=None, h_l=None, h_u=None,
        x_l=data.x_l[:B], x_u=data.x_u[:B],
    )
    spec_B = OcpBatchSpec(
        N=spec.N, nx=spec.nx, nu=spec.nu,
        Ad=spec.Ad, Bd=spec.Bd, Q=spec.Q, R=spec.R, QN=spec.QN,
        nx_max=spec.nx_max, nu_max=spec.nu_max,
        x0=spec.x0[:B],
    )
    return data_B, spec_B


def _make_solver(name: str, spec: OcpBatchSpec, tol: float, max_iter: int):
    if name in _OCP_SOLVERS:
        return _OCP_SOLVERS[name](spec, tol_abs=tol, max_iter=max_iter)
    if name in _FLAT_SOLVERS:
        return _FLAT_SOLVERS[name](tol_abs=tol, max_iter=max_iter)
    raise KeyError(f"Unknown solver {name!r}; valid: {SOLVER_NAMES}")


def _run_one(name, data_B, spec_B, B, tol, max_iter, n_repeats):
    """Run one solver on one batch size; return a raw record dict."""
    try:
        solver = _make_solver(name, spec_B, tol, max_iter)
        with nvtx.annotate(f"{name}::B={B}::full", color="gray"):
            r = solver.benchmark(data_B, n_repeats, kkt_tol=None)
        rec = {
            "ok": True,
            "setup_time_ms": float(r.setup_time_ms),
            "solve_time_ms": float(r.solve_time_ms),
            "solve_times_all": [float(t) for t in r.solve_times_all],
            "n_optimal": int(r.n_optimal),
            "n_terminated": int(r.n_terminated),
            "total": int(r.total),
            "n_iter_max": int(r.n_iter_max),
            "x": r.x,                      # kept in memory only; stripped before JSON
        }
        iter_str = f"{r.n_iter_max:>3d}" if r.n_iter_max >= 0 else f"{'-':>3s}"
        print(f"  [{name:<14s}] B={B}: setup={r.setup_time_ms:8.1f}ms "
              f"solve={r.solve_time_ms:8.2f}ms iter={iter_str} "
              f"optimal={r.n_optimal:>5d}/{r.total:<5d}", flush=True)
        return rec
    except Exception as e:
        print(f"  [{name:<14s}] B={B} skipped: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def run_benchmark(M, N, batch_sizes, tol, max_iter, n_repeats, seed, solvers):
    if solvers is None:
        solvers = list(SOLVER_NAMES)
    B_max = max(batch_sizes)

    nx, nu = 2 * M, M - 1
    print(f"Chain-of-mass batched OCP-QP: M={M} (nx={nx}, nu={nu}), N={N}, "
          f"B_max={B_max}, seed={seed}")
    print(f"  per-stage state dim nx={nx}, input dim nu={nu}, "
          f"flat dim D={N * (nx + nu) + nx}")
    print(f"  tol={tol}, max_iter={max_iter}, n_repeats={n_repeats}")
    print(f"  solvers: {solvers}\n")

    data_max, spec_max = generate_batched_chain_mass(M, N, B_max, seed)

    per_solver_raw = {name: {} for name in solvers}
    for B in batch_sizes:
        print(f"{'#' * 60}\n#  Batch size B = {B}\n{'#' * 60}")
        data_B, spec_B = _slice_batch(data_max, spec_max, B)
        # Run HPIPM first when present, so it is the reference for the others.
        ordered = ([s for s in solvers if s == "hpipm"]
                   + [s for s in solvers if s != "hpipm"])
        ref_x = None
        for name in ordered:
            with nvtx.annotate(f"sweep::B={B}", color="gray"):
                rec = _run_one(name, data_B, spec_B, B, tol, max_iter, n_repeats)
            per_solver_raw[name][str(B)] = rec
            if name == "hpipm" and rec.get("ok"):
                ref_x = rec["x"]
            # Compute primal agreement vs the HPIPM reference (if available).
            if rec.get("ok") and ref_x is not None and name != "hpipm":
                abs_d, rel_d = primal_diff_vs_ref(rec["x"], ref_x)
                rec["max_primal_abs_diff_vs_hpipm"] = abs_d
                rec["max_primal_rel_diff_vs_hpipm"] = rel_d
                print(f"      vs hpipm: abs={abs_d:.2e}, rel={rel_d:.2e}",
                      flush=True)
        # Free the in-memory solution arrays for this batch size (the JSON keeps
        # only scalar metrics, computed above).
        ref_x = None
        for name in ordered:
            per_solver_raw[name].get(str(B), {}).pop("x", None)
        gc.collect()

    # Aggregate into the JSON schema (drop the in-memory solution arrays).
    results = {}
    for name in solvers:
        agg = dict(solve_median=[], solve_stderr=[], setup_ms=[],
                   throughput=[], throughput_stderr=[],
                   n_optimal=[], n_terminated=[], total=[], n_iter_max=[],
                   max_primal_abs_diff_vs_hpipm=[],
                   max_primal_rel_diff_vs_hpipm=[])
        for B in batch_sizes:
            rec = per_solver_raw[name].get(str(B))
            if rec is None or not rec.get("ok", False):
                for k in ("solve_median", "solve_stderr", "setup_ms",
                          "throughput", "throughput_stderr"):
                    agg[k].append(float("nan"))
                agg["n_optimal"].append(0)
                agg["n_terminated"].append(0)
                agg["total"].append(B)
                agg["n_iter_max"].append(-1)
                agg["max_primal_abs_diff_vs_hpipm"].append(float("nan"))
                agg["max_primal_rel_diff_vs_hpipm"].append(float("nan"))
                continue
            times = np.array(rec["solve_times_all"])
            throughputs = B / (times / 1000.0)
            agg["solve_median"].append(float(np.median(times)))
            agg["solve_stderr"].append(float(np.std(times) / np.sqrt(len(times))))
            agg["setup_ms"].append(float(rec["setup_time_ms"]))
            agg["throughput"].append(float(np.median(throughputs)))
            agg["throughput_stderr"].append(
                float(np.std(throughputs) / np.sqrt(len(throughputs))))
            agg["n_optimal"].append(rec["n_optimal"])
            agg["n_terminated"].append(rec["n_terminated"])
            agg["total"].append(rec["total"])
            agg["n_iter_max"].append(int(rec.get("n_iter_max", -1)))
            agg["max_primal_abs_diff_vs_hpipm"].append(
                float(rec.get("max_primal_abs_diff_vs_hpipm", float("nan"))))
            agg["max_primal_rel_diff_vs_hpipm"].append(
                float(rec.get("max_primal_rel_diff_vs_hpipm", float("nan"))))
        results[name] = agg

    params = dict(M=int(M), N=int(N), nx=int(nx), nu=int(nu),
                  dim=int(N * (nx + nu) + nx), B_max=int(B_max), seed=int(seed),
                  tol=float(tol), max_iter=int(max_iter), n_repeats=int(n_repeats))
    return results, batch_sizes, params


def save_json(results, batch_sizes, params, path: Path):
    payload = {"params": params, "batch_sizes": list(batch_sizes), "results": results}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    default_json = here / "results" / "benchmark_chain_mass.json"

    p = argparse.ArgumentParser(
        description="Run the batched chain-of-mass OCP-QP benchmark and save JSON.")
    p.add_argument("--save", type=Path, default=default_json,
                   help=f"Save results to this JSON file (default: {default_json}).")
    p.add_argument("--num-masses", dest="num_masses", type=int, default=3,
                   help="Number of masses M (state dim nx=2M, input dim nu=M-1).")
    p.add_argument("--horizon", type=int, default=20, help="OCP horizon N.")
    p.add_argument("--batch-sizes", dest="batch_sizes", type=int, nargs="+",
                   default=[64, 128, 256, 512, 1024, 2048])
    p.add_argument("--solvers", nargs="+", default=None,
                   help=f"Subset of solvers to run (default: {SOLVER_NAMES}).")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--max-iter", dest="max_iter", type=int, default=300)
    p.add_argument("--n-repeats", dest="n_repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    results, batch_sizes, params = run_benchmark(
        M=args.num_masses, N=args.horizon, batch_sizes=args.batch_sizes,
        tol=args.tol, max_iter=args.max_iter, n_repeats=args.n_repeats,
        seed=args.seed, solvers=args.solvers,
    )
    save_json(results, batch_sizes, params, args.save)
    print(f"To plot: python plot_results.py {args.save}")
