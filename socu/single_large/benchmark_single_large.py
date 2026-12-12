"""
Single-instance (batch size 1) socu-vs-cuDSS benchmark on LARGE block-tridiagonal
systems.

This is the single-problem counterpart of the batched benchmark one directory up.
Instead of sweeping the batch size at a fixed problem shape, it fixes the batch
size to 1 and grows the problem itself, in two independent sweeps:

  1. Fixed horizon N, growing per-stage dimension n  (default N=1024, n in {10,20,30}).
  2. Fixed per-stage dimension n, growing horizon N   (default n=20,   N in 10..1000).

Each system is a symmetric positive-definite block-tridiagonal matrix with N
diagonal blocks of size n x n (dimension N*n), exactly as in the batched
benchmark. socu factorizes the block structure directly with Warp tile kernels;
cuDSS treats the matrix as a generic scalar sparse SPD matrix (lower view),
driven through nvmath-python's DirectSolver.

The problem generation, solver setup, and the timed factor / triangular-solve
runners are reused verbatim from the batched benchmark module. The ONLY thing
that differs here is the correctness reference: a dense (N*n) x (N*n) reference
matrix would be tens of gigabytes at these sizes (e.g. ~7.5 GB at N=1024,
n=30), so we assemble a SPARSE reference (scipy CSR) whose matvec is cheap. It
is handed to the reused runners for the first-batch-member residual check.

Timing methodology is identical to the batched benchmark: pure factorization
and pure triangular-solve time are measured separately, with the buffer restore
performed BEFORE each timed call and excluded from the measurement.

This script only runs the benchmark and writes JSON. Run plot_results.py on the
resulting JSON to produce the figures.
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import cupy as cp
import scipy.sparse as sp
import warp as wp

# Reuse the batched benchmark's public machinery. The benchmark module lives one
# directory up (cupiqp-benchmarks/socu). Adding that directory to sys.path lets
# us import it; it does NOT shadow the installed `socu` library, because that
# directory contains no `socu` subpackage.
_SOCU_BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SOCU_BENCH_DIR not in sys.path:
    sys.path.insert(0, _SOCU_BENCH_DIR)
import benchmark_socu_vs_cudss as bench


SOLVER_NAMES = ["socu", "cudss"]

_WP_DTYPE = {"f64": wp.float64, "f32": wp.float32}
_NP_DTYPE = {"f64": np.float64, "f32": np.float32}
_CP_DTYPE = {"f64": cp.float64, "f32": cp.float32}


def _blue(s: str) -> str:
    return f"\033[94m{s}\033[0m"


# --------------------------------------------------------------------------- #
# Sparse correctness reference
# --------------------------------------------------------------------------- #
def assemble_sparse(D, E, b):
    """Sparse reference matrix (scipy CSR) and rhs for the FIRST batch member.

    Assembles the full symmetric block-tridiagonal matrix directly from the
    diagonal blocks D and subdiagonal blocks E, without ever forming a dense
    (N*n) x (N*n) array (which would be tens of GB at the single-instance sizes
    swept here). The reused run_socu / run_cudss compute a cheap sparse matvec
    residual on the first batch member from this reference.
    """
    N, n = D.shape[1], D.shape[2]
    D0 = D[0].astype(np.float64)
    E0 = E[0].astype(np.float64)

    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ii = ii.ravel()
    jj = jj.ravel()

    rows, cols, vals = [], [], []
    for i in range(N):
        base = i * n
        # diagonal block D_i
        rows.append(base + ii)
        cols.append(base + jj)
        vals.append(D0[i].ravel())
        if i < N - 1:
            # subdiagonal block E_i at (block-row i+1, block-col i)
            rows.append((i + 1) * n + ii)
            cols.append(i * n + jj)
            vals.append(E0[i].ravel())
            # its transpose at (block-row i, block-col i+1)
            rows.append(i * n + ii)
            cols.append((i + 1) * n + jj)
            vals.append(E0[i].T.ravel())

    r = np.concatenate(rows)
    c = np.concatenate(cols)
    v = np.concatenate(vals)
    A = sp.csr_matrix((v, (r, c)), shape=(N * n, N * n))
    return A, b[0].reshape(-1).astype(np.float64)


# --------------------------------------------------------------------------- #
# Sweep driver
# --------------------------------------------------------------------------- #
def run_sweep(mode, fixed, values, dtype="f64", seed=10,
              n_inner=10, n_outer=5, solvers=None):
    """Run a single-instance sweep.

    mode = "vary_n": fixed horizon N (= ``fixed``), swept block sizes n (= values).
    mode = "vary_N": fixed block size n (= ``fixed``), swept horizons N (= values).
    """
    if solvers is None:
        solvers = list(SOLVER_NAMES)
    wp_dtype = _WP_DTYPE[dtype]
    np_dtype = _NP_DTYPE[dtype]
    cp_dtype = _CP_DTYPE[dtype]

    results = {name: {"factor_ms": [], "solve_ms": [], "total_ms": [],
                      "residual": []}
               for name in solvers}
    configs = []

    for v in values:
        N, n = (fixed, v) if mode == "vary_n" else (v, fixed)
        configs.append({"N": N, "n": n})
        print(_blue(f"[{mode}] N={N}, n={n}, dim={N * n}, dtype={dtype} ..."))

        D, E, b = bench.generate_problems(N, n, 1, seed, np_dtype)
        A_ref, b_ref = assemble_sparse(D, E, b)

        line = f"  N={N:5d} n={n:3d} (dim={N * n:6d}): "
        for name in solvers:
            try:
                if name == "socu":
                    tf, ts, res = bench.run_socu(
                        D, E, b, A_ref, b_ref, wp_dtype, n_inner, n_outer)
                elif name == "cudss":
                    tf, ts, res = bench.run_cudss(
                        D, E, b, A_ref, b_ref, cp_dtype, n_inner, n_outer)
                else:
                    raise ValueError(f"unknown solver {name}")
                tt = tf + ts
                results[name]["factor_ms"].append(tf)
                results[name]["solve_ms"].append(ts)
                results[name]["total_ms"].append(tt)
                results[name]["residual"].append(res)
                line += (f"{name}: fac={tf:8.3f} sol={ts:8.3f} "
                         f"tot={tt:8.3f}ms (res={res:.1e})  ")
            except Exception as e:
                for k in ("factor_ms", "solve_ms", "total_ms", "residual"):
                    results[name][k].append(float("nan"))
                line += f"{name}=FAILED({type(e).__name__})  "
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        print(line)

    return results, configs


def save_json(results, configs, mode, fixed, values, params, path: Path):
    payload = {
        "mode": mode,
        "x_key": ("n" if mode == "vary_n" else "N"),
        "x_values": list(values),
        "fixed": ({"N": fixed} if mode == "vary_n" else {"n": fixed}),
        "configs": configs,
        "params": params,
        "solvers": list(results.keys()),
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(_blue(f"Saved results to {path}"))


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["vary_n", "vary_N"], required=True,
                   help="vary_n: fix N, sweep n. vary_N: fix n, sweep N.")
    p.add_argument("--fixed", type=int, required=True,
                   help="fixed dimension: N when --mode vary_n, n when --mode vary_N")
    p.add_argument("--values", type=int, nargs="+", required=True,
                   help="swept values: n values for vary_n, N values for vary_N")
    p.add_argument("--dtype", choices=["f64", "f32"], default="f64")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--n-inner", type=int, default=10,
                   help="timed calls per measurement")
    p.add_argument("--n-outer", type=int, default=5,
                   help="number of measurement loops (median is reported)")
    p.add_argument("--solvers", nargs="+", default=list(SOLVER_NAMES),
                   choices=SOLVER_NAMES)
    p.add_argument("--save", type=Path, default=None)
    args = p.parse_args()

    wp.init()

    results, configs = run_sweep(
        mode=args.mode, fixed=args.fixed, values=args.values, dtype=args.dtype,
        seed=args.seed, n_inner=args.n_inner, n_outer=args.n_outer,
        solvers=args.solvers,
    )

    params = {
        "dtype": args.dtype, "seed": args.seed,
        "n_inner": args.n_inner, "n_outer": args.n_outer,
        "mode": args.mode, "fixed": args.fixed,
    }
    if args.save is not None:
        save_json(results, configs, args.mode, args.fixed, args.values,
                  params, args.save)


if __name__ == "__main__":
    main()
