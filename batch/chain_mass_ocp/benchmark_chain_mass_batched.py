"""
Run the batched chain-of-mass OCP-QP benchmark and save JSON.

This compares cuPIQP's structure-exploiting OCP solver (``cupiqp-ocp``) against
the generic sparse GPU solver (``cupiqp-sparse``) on a batch of chain-of-mass
optimal-control QPs that share dynamics/terminal-cost/bounds and are perturbed
per element in their stage cost weights ``Q, R`` and their initial state.
HPIPM (CPU, run serially) is included as a trusted correctness
reference; the GPU solvers' primal solutions are compared against it (absolute
and relative), and no KKT residual check is run.

The batch is not generated here: it is loaded from a ``.npz`` dataset produced by
``generate_chain_mass_dataset.py`` (pass ``--data-file``), which is the canonical
source of the problem family and carries M, N, the seed, and the perturbation
settings. The outer loop is batch size; the inner loop is solver. All batch sizes
are prefixes of the dataset's ``B_max``, so cross-B comparisons share the same
problem family. This script only runs the benchmark and writes JSON; run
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
from chain_mass_batched_problem import (
    OcpBatchSpec, load_chain_mass_dataset, build_batched_chain_mass_data)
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
SOLVER_NAMES = ["cupiqp-sparse", "cupiqp-ocp", "piqp-multistage", "hpipm"]


def _make_solver(name: str, spec: OcpBatchSpec, tol: float, max_iter: int):
    if name in _OCP_SOLVERS:
        return _OCP_SOLVERS[name](spec, tol_abs=tol, max_iter=max_iter)
    if name in _FLAT_SOLVERS:
        return _FLAT_SOLVERS[name](tol_abs=tol, max_iter=max_iter)
    raise KeyError(f"Unknown solver {name!r}; valid: {SOLVER_NAMES}")


def _gpu_memory_info():
    """Snapshot GPU free/used memory, or None if CuPy/CUDA is unavailable.

    Used only for diagnostics (spotting near-OOM runs and checking that cleanup
    actually released memory). Never affects timing.
    """
    try:
        import cupy as cp
        free, total = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        return {
            "cuda_free_bytes": int(free),
            "cuda_total_bytes": int(total),
            "cupy_pool_used_bytes": int(pool.used_bytes()),
            "cupy_pool_total_bytes": int(pool.total_bytes()),
        }
    except Exception:
        return None


def _cleanup_after_solver():
    """Best-effort GPU cleanup after one solver run.

    Releases the memory that the CuPy and Torch allocator pools are willing to
    give back, so the next solver in the sweep starts from a clean state and a
    failure (including OOM) does not poison later runs. This does not destroy the
    CUDA context. It runs outside the timed window, so it never affects setup or
    solve timings.
    """
    gc.collect()
    try:
        import cupy as cp
        cp.cuda.Device(0).synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_one(name, data_B, spec_B, B, tol, max_iter, n_repeats):
    """Run one solver on one batch size; return a raw record dict.

    GPU cleanup runs in a finally block so a failure (including OOM) still frees
    the allocator pools and does not penalize later solvers in the sweep.
    """
    mem_before = _gpu_memory_info()
    solver = None
    rec = None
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
    except Exception as e:
        print(f"  [{name:<14s}] B={B} skipped: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        rec = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        solver = None
        mem_after = _gpu_memory_info()
        _cleanup_after_solver()
        mem_after_cleanup = _gpu_memory_info()
        rec["mem_before"] = mem_before
        rec["mem_after"] = mem_after
        rec["mem_after_cleanup"] = mem_after_cleanup
    return rec


def _free_mb(mem):
    """Free GPU memory in MiB from a snapshot, or NaN if unavailable."""
    if mem is None:
        return float("nan")
    return mem["cuda_free_bytes"] / (1024.0 ** 2)


def run_benchmark(data_file, batch_sizes, tol, max_iter, n_repeats, solvers,
                  reverse_order=False):
    if solvers is None:
        solvers = list(SOLVER_NAMES)
    B_max = max(batch_sizes)

    ds = load_chain_mass_dataset(Path(data_file))
    meta = ds["meta"]
    M, N = int(meta["M"]), int(meta["N"])
    nx, nu = int(meta["nx"]), int(meta["nu"])
    seed = int(meta.get("seed", -1))
    weight_perturb = float(meta.get("weight_perturb", 0.0))
    x0_bound_lo = float(meta.get("x0_bound_lo", 0.5))
    x0_bound_hi = float(meta.get("x0_bound_hi", 1.5))

    print(f"Chain-of-mass batched OCP-QP: M={M} (nx={nx}, nu={nu}), N={N}, "
          f"dataset B_max={int(meta.get('B_max', -1))}, sweep B_max={B_max}, seed={seed}")
    print(f"  per-stage state dim nx={nx}, input dim nu={nu}, "
          f"flat dim D={N * (nx + nu) + nx}")
    print(f"  tol={tol}, max_iter={max_iter}, n_repeats={n_repeats}")
    print(f"  weight_perturb={weight_perturb} (relative), "
          f"x0 bound range=[{x0_bound_lo}, {x0_bound_hi}]")
    print(f"  dataset file = {data_file}")
    print(f"  solvers: {solvers}\n")

    # Run HPIPM first when present, so it is the reference for the others. The
    # remaining solvers keep their given order, or reversed for an
    # order-sensitivity diagnostic (a fair benchmark should not depend on it).
    others = [s for s in solvers if s != "hpipm"]
    if reverse_order:
        others = list(reversed(others))
    ordered = [s for s in solvers if s == "hpipm"] + others
    print(f"  solver run order: {ordered}"
          f"{' (reversed)' if reverse_order else ''}\n")

    per_solver_raw = {name: {} for name in solvers}
    for B in batch_sizes:
        print(f"{'#' * 60}\n#  Batch size B = {B}\n{'#' * 60}")
        data_B, spec_B = build_batched_chain_mass_data(ds, B)
        ref_x = None
        for name in ordered:
            with nvtx.annotate(f"sweep::B={B}", color="gray"):
                rec = _run_one(name, data_B, spec_B, B, tol, max_iter, n_repeats)
            per_solver_raw[name][str(B)] = rec
            fb, fac = _free_mb(rec.get("mem_before")), _free_mb(rec.get("mem_after_cleanup"))
            if np.isfinite(fb) and np.isfinite(fac):
                print(f"      gpu free: {fb:8.0f}MiB -> {fac:8.0f}MiB after cleanup",
                      flush=True)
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
                   max_primal_rel_diff_vs_hpipm=[],
                   cuda_free_before_mb=[], cuda_free_after_mb=[],
                   cuda_free_after_cleanup_mb=[])
        for B in batch_sizes:
            rec = per_solver_raw[name].get(str(B))
            # Memory diagnostics are recorded even for failed runs (an OOM shows
            # up as low free memory). plot_results.py ignores these fields.
            if rec is not None:
                agg["cuda_free_before_mb"].append(_free_mb(rec.get("mem_before")))
                agg["cuda_free_after_mb"].append(_free_mb(rec.get("mem_after")))
                agg["cuda_free_after_cleanup_mb"].append(
                    _free_mb(rec.get("mem_after_cleanup")))
            else:
                agg["cuda_free_before_mb"].append(float("nan"))
                agg["cuda_free_after_mb"].append(float("nan"))
                agg["cuda_free_after_cleanup_mb"].append(float("nan"))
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
                  tol=float(tol), max_iter=int(max_iter), n_repeats=int(n_repeats),
                  weight_perturb=float(weight_perturb),
                  x0_bound_lo=float(x0_bound_lo), x0_bound_hi=float(x0_bound_hi),
                  reverse_solver_order=bool(reverse_order))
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
        description="Run the batched chain-of-mass OCP-QP benchmark from a saved "
                    "dataset and save JSON. Generate datasets with "
                    "generate_chain_mass_dataset.py; plot with plot_results.py.")
    p.add_argument("--data-file", dest="data_file", type=Path, required=True,
                   help="Dataset .npz produced by generate_chain_mass_dataset.py "
                        "(carries M, N, seed, and the perturbation settings).")
    p.add_argument("--save", type=Path, default=default_json,
                   help=f"Save results to this JSON file (default: {default_json}).")
    p.add_argument("--batch-sizes", dest="batch_sizes", type=int, nargs="+",
                   default=[64, 128, 256, 512, 1024, 2048])
    p.add_argument("--solvers", nargs="+", default=None,
                   help=f"Subset of solvers to run (default: {SOLVER_NAMES}).")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--max-iter", dest="max_iter", type=int, default=300)
    p.add_argument("--n-repeats", dest="n_repeats", type=int, default=10)
    p.add_argument("--reverse-solver-order", dest="reverse_order",
                   action="store_true",
                   help="Reverse the (non-HPIPM) solver run order. Diagnostic: "
                        "results should not depend on which GPU solver runs first.")
    args = p.parse_args()

    results, batch_sizes, params = run_benchmark(
        data_file=args.data_file, batch_sizes=args.batch_sizes,
        tol=args.tol, max_iter=args.max_iter, n_repeats=args.n_repeats,
        solvers=args.solvers, reverse_order=args.reverse_order,
    )
    save_json(results, batch_sizes, params, args.save)
    print(f"To plot: python plot_results.py {args.save}")
