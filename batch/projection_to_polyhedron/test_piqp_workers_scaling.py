"""Compare piqp-sparse wall time across worker counts on the sparse projection QP.

Generates one batched polytope-projection QP in the sparse-native format the
benchmark now uses (shared CSR pattern, P = I, c = -q, G x <= h, no box), then
runs the multiprocess ``PiqpSparseCpuBatchedSolver`` at each requested worker
count, reporting the median solve time, speedup vs. the first count, the
(untimed) setup cost, and the solver-reported optimal count.

This is spawn-safe: the ``if __name__ == "__main__"`` guard is required because
the parallel solver launches worker processes with the 'spawn' start method.

Examples
--------
    python test_piqp_workers_scaling.py
    python test_piqp_workers_scaling.py --workers 1 2 4 8 16 --batch-size 2048 --n 20
    python test_piqp_workers_scaling.py --condition-number 1e8 --redundancy-frac 0.5
"""
import argparse
import os
import sys
from pathlib import Path

_repo_root = str(Path(__file__).resolve().parent.parent.parent)
_batched_dir = str(Path(__file__).resolve().parent.parent)  # batch/
sys.path.insert(0, _repo_root)
sys.path.insert(0, _batched_dir)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import scipy.sparse as sp

from batched_solver_interface import PiqpSparseCpuBatchedSolver
from typedef import SparseBatchedQPDataHost, UniformBatchedCsrMatrixHost
from generate_projection_dataset import generate_sparse_projection


def _build_sparse_data(ds: dict, B: int) -> SparseBatchedQPDataHost:
    """Build a ``SparseBatchedQPDataHost`` from an in-memory generated dataset."""
    P_pattern = sp.csr_matrix(
        (np.zeros(ds["P_indices"].shape[0]), ds["P_indices"], ds["P_indptr"]),
        shape=tuple(int(v) for v in ds["P_shape"]))
    G_pattern = sp.csr_matrix(
        (np.zeros(ds["G_indices"].shape[0]), ds["G_indices"], ds["G_indptr"]),
        shape=tuple(int(v) for v in ds["G_shape"]))
    return SparseBatchedQPDataHost(
        P=UniformBatchedCsrMatrixHost(P_pattern, ds["P_values"][:B]),
        c=ds["c"][:B],
        G=UniformBatchedCsrMatrixHost(G_pattern, ds["G_values"][:B]),
        h_u=ds["h_u"][:B],
        h_l=None, A=None, b=None, x_l=None, x_u=None,
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8],
                   help="Worker counts to sweep (default: 1 2 4 8).")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=2048)
    p.add_argument("--n", type=int, default=40, help="problem dimension")
    p.add_argument("--n-inequalities", dest="n_inequalities", type=int, default=None,
                   help="half-spaces per polytope (default 5*n)")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--tol", type=float, default=1e-6, help="PIQP eps_abs")
    p.add_argument("--max-iter", dest="max_iter", type=int, default=200)
    p.add_argument("--n-repeats", dest="n_repeats", type=int, default=5,
                   help="timed solves per worker count (median reported)")
    p.add_argument("--density", type=float, default=0.2,
                   help="fraction of nonzeros in the shared G pattern")
    p.add_argument("--condition-number", dest="condition_number", type=float, default=1.0)
    p.add_argument("--redundancy-frac", dest="redundancy_frac", type=float, default=0.0)
    args = p.parse_args()

    n = args.n
    n_ineq = args.n_inequalities if args.n_inequalities is not None else 5 * n
    B = args.batch_size
    ncpu = os.cpu_count() or 1

    # Generate the sparse projection QP (P = I, c = -q, G x <= h, no box).
    ds = generate_sparse_projection(
        n=n, n_inequalities=n_ineq, B_max=B, seed=args.seed,
        density=args.density, condition_number=args.condition_number,
        redundancy_frac=args.redundancy_frac, tol=args.tol)
    data = _build_sparse_data(ds, B)

    print(f"sparse projection QP: B={B}, n={n}, n_inequalities={n_ineq}, "
          f"seed={args.seed}")
    print(f"  density={args.density:g} (structural {float(ds['structural_density']):.4g}), "
          f"condition_number={args.condition_number:g}, "
          f"redundancy_frac={args.redundancy_frac:g}")
    print(f"  cpu_count={ncpu}, tol={args.tol:g}, max_iter={args.max_iter}, "
          f"n_repeats={args.n_repeats}")
    print(f"  (effective workers = min(requested, B={B}, cpu={ncpu}))\n")

    header = (f"{'req':>4s} {'eff':>4s} {'solve_ms':>10s} {'std_ms':>8s} "
              f"{'speedup':>8s} {'setup_ms':>9s} {'n_opt':>10s}")
    print(header)
    print("-" * len(header))

    base = None
    for w in args.workers:
        eff = max(1, min(w, B, ncpu))
        solver = PiqpSparseCpuBatchedSolver(
            tol_abs=args.tol, max_iter=args.max_iter, num_workers=w)
        # kkt_tol=None: the generic KKT check densifies the sparse G; the
        # per-worker solve time and the solver's own optimal count are enough here.
        r = solver.benchmark(data, n_repeats=args.n_repeats, kkt_tol=None)
        if base is None:
            base = r.solve_time_ms
        speedup = base / r.solve_time_ms if r.solve_time_ms > 0 else float("nan")
        print(f"{w:>4d} {eff:>4d} {r.solve_time_ms:10.2f} {r.solve_time_std:8.2f} "
              f"{speedup:7.2f}x {r.setup_time_ms:9.1f} {r.n_optimal:>5d}/{r.total:<d}",
              flush=True)


if __name__ == "__main__":
    main()
