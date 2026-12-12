"""
Microbenchmark cuDSS uniform batching vs one block-diagonal stacked sparse solve
on chain-mass-OCP-sized KKT systems.

This is not a full QP benchmark. It isolates the sparse direct linear solve
backend on representative symmetric indefinite KKT matrices built from the flat
chain-mass OCP QP:

    K = [ P + rho I    A.T ]
        [ A          -delta I ]

For this chain-mass benchmark all batch members share P and A; only the RHS is
varied. Two cuDSS paths are compared:

  - ubatch: one lower-triangular CSR pattern with B value/RHS buffers,
            cuDSS UBATCH_SIZE = B
  - stack:  one large block diagonal lower-triangular CSR matrix with B copies
            of K

Timing excludes CPU matrix construction and host-to-device transfer. It reports
cuDSS plan, factorization, and solve times separately.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import scipy.sparse as sp

from nvmath.bindings import cudss as cudss_bindings
from nvmath.sparse.advanced import (
    DirectSolver,
    # DirectSolverAlgType,
    DirectSolverMatrixType,
    DirectSolverMatrixViewType,
    DirectSolverOptions,
    ExecutionCUDA,
)

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
_BATCH_DIR = _REPO_ROOT / "batch"
# The chain-mass problem generator lives under batch/chain_mass_ocp/.
_CHAIN_MASS_DIR = _BATCH_DIR / "chain_mass_ocp"
for _p in (_REPO_ROOT, _BATCH_DIR, _CHAIN_MASS_DIR, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chain_mass_batched_problem import generate_batched_chain_mass  # noqa: E402


def _find_cudss_mt_lib():
    for cuda_version in range(13, 10, -1):
        spec = importlib.util.find_spec(f"nvidia.cu{cuda_version}")
        if spec is None:
            continue
        search_paths = spec.submodule_search_locations
        if search_paths:
            for base in search_paths:
                lib = os.path.join(base, "lib", "libcudss_mtlayer_gomp.so.0")
                if os.path.isfile(lib):
                    return lib
    return None


def _sync():
    cp.cuda.get_current_stream().synchronize()


def _time_ms(fn, repeat: int):
    times = []
    for _ in range(repeat):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), [float(t) for t in times]


def build_chain_mass_kkt(M: int, N: int, rho: float, delta: float) -> sp.csr_matrix:
    """Build one representative regularized equality-KKT matrix."""
    data, _ = generate_batched_chain_mass(M=M, N=N, B=1, seed=0)
    P = data.P.to_scipy_csc(0).tocsr().astype(np.float64)
    A = data.A.to_scipy_csc(0).tocsr().astype(np.float64)
    n = P.shape[0]
    m = A.shape[0]
    K = sp.bmat(
        [
            [P + rho * sp.eye(n, format="csr"), A.T],
            [A, -delta * sp.eye(m, format="csr")],
        ],
        format="csr",
    )
    K.sum_duplicates()
    K.eliminate_zeros()
    return K


def lower_triangle(K: sp.csr_matrix) -> sp.csr_matrix:
    """cuDSS symmetric mode consumes one triangular view."""
    L = sp.tril(K, format="csr")
    L.sum_duplicates()
    L.eliminate_zeros()
    return L


class CudssSymmetricUbatch:
    def __init__(self, K_lower: sp.csr_matrix, B: int, seed: int = 0):
        self.B = int(B)
        self.dim = int(K_lower.shape[0])
        rng = np.random.default_rng(seed)

        indptr = cp.asarray(K_lower.indptr.astype(np.int32, copy=False))
        indices = cp.asarray(K_lower.indices.astype(np.int32, copy=False))
        values = cp.asarray(np.tile(K_lower.data.astype(np.float64), (B, 1)))
        rhs = cp.asarray(rng.standard_normal((B, self.dim)).astype(np.float64))
        sol = cp.empty_like(rhs)

        template = csp.csr_matrix((values[0], indices, indptr), shape=K_lower.shape)
        opts = DirectSolverOptions(
            sparse_system_type=DirectSolverMatrixType.SYMMETRIC,
            sparse_system_view=DirectSolverMatrixViewType.LOWER,
            multithreading_lib=_find_cudss_mt_lib(),
        )
        self._solver = DirectSolver(
            a=template,
            b=rhs[0],
            options=opts,
            execution=ExecutionCUDA(),
            stream=cp.cuda.get_current_stream().ptr,
        )
        if B > 1:
            ubatch = np.array([B], dtype=np.int32)
            cudss_bindings.config_set(
                self._solver.config_ptr,
                cudss_bindings.ConfigParam.UBATCH_SIZE,
                ubatch.ctypes.data,
                ubatch.dtype.itemsize,
            )
        # self._solver.plan_config.reordering_algorithm = DirectSolverAlgType.ALG_DEFAULT
        self._solver.solution_config.ir_num_steps = 0

        self._indptr = indptr
        self._indices = indices
        self._values = values
        self._rhs = rhs
        self._sol = sol

        self._handle = self._solver.handle
        self._config = self._solver.config_ptr
        self._data_ptr = self._solver.data_ptr
        self._a = self._solver.a_ptr
        self._x = self._solver.x_ptr
        self._b = self._solver.b_ptr

        cudss_bindings.matrix_set_csr_pointers(
            self._a, indptr.data.ptr, 0, indices.data.ptr, values.data.ptr
        )
        cudss_bindings.matrix_set_values(self._b, rhs.data.ptr)
        cudss_bindings.matrix_set_values(self._x, sol.data.ptr)

    def plan(self):
        self._solver.plan(stream=cp.cuda.get_current_stream().ptr)

    def factor(self):
        cudss_bindings.set_stream(self._handle, cp.cuda.get_current_stream().ptr)
        cudss_bindings.execute(
            self._handle,
            cudss_bindings.Phase.FACTORIZATION,
            self._config,
            self._data_ptr,
            self._a,
            self._x,
            self._b,
        )

    def solve(self):
        cudss_bindings.set_stream(self._handle, cp.cuda.get_current_stream().ptr)
        cudss_bindings.execute(
            self._handle,
            cudss_bindings.Phase.SOLVE,
            self._config,
            self._data_ptr,
            self._a,
            self._x,
            self._b,
        )

    def free(self):
        if self._solver is not None:
            self._solver.free()
            self._solver = None


class CudssSymmetricStacked:
    def __init__(self, K_lower: sp.csr_matrix, B: int, seed: int = 0):
        self.B = int(B)
        self.dim = int(K_lower.shape[0]) * self.B
        rng = np.random.default_rng(seed)

        K_big = sp.block_diag([K_lower] * B, format="csr")
        K_big.sum_duplicates()
        K_big.eliminate_zeros()
        rhs = cp.asarray(rng.standard_normal(self.dim).astype(np.float64))
        sol = cp.empty_like(rhs)
        A_gpu = csp.csr_matrix(K_big)

        opts = DirectSolverOptions(
            sparse_system_type=DirectSolverMatrixType.SYMMETRIC,
            sparse_system_view=DirectSolverMatrixViewType.LOWER,
            multithreading_lib=_find_cudss_mt_lib(),
        )
        self._solver = DirectSolver(
            a=A_gpu,
            b=rhs,
            options=opts,
            execution=ExecutionCUDA(),
            stream=cp.cuda.get_current_stream().ptr,
        )
        # self._solver.plan_config.reordering_algorithm = DirectSolverAlgType.ALG_DEFAULT
        self._solver.solution_config.ir_num_steps = 0
        self._rhs = rhs
        self._sol = sol
        self._a_gpu = A_gpu

        self._handle = self._solver.handle
        self._config = self._solver.config_ptr
        self._data_ptr = self._solver.data_ptr
        self._a = self._solver.a_ptr
        self._x = self._solver.x_ptr
        self._b = self._solver.b_ptr
        cudss_bindings.matrix_set_values(self._x, sol.data.ptr)

    def plan(self):
        self._solver.plan(stream=cp.cuda.get_current_stream().ptr)

    def factor(self):
        cudss_bindings.set_stream(self._handle, cp.cuda.get_current_stream().ptr)
        cudss_bindings.execute(
            self._handle,
            cudss_bindings.Phase.FACTORIZATION,
            self._config,
            self._data_ptr,
            self._a,
            self._x,
            self._b,
        )

    def solve(self):
        cudss_bindings.set_stream(self._handle, cp.cuda.get_current_stream().ptr)
        cudss_bindings.execute(
            self._handle,
            cudss_bindings.Phase.SOLVE,
            self._config,
            self._data_ptr,
            self._a,
            self._x,
            self._b,
        )

    def free(self):
        if self._solver is not None:
            self._solver.free()
            self._solver = None


def _cleanup():
    gc.collect()
    try:
        cp.cuda.get_current_stream().synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def run_one(K: sp.csr_matrix, B: int, mode: str, repeat: int):
    cls = CudssSymmetricUbatch if mode == "ubatch" else CudssSymmetricStacked
    solver = cls(K, B)
    try:
        plan_ms, plan_all = _time_ms(solver.plan, 1)
        factor_ms, factor_all = _time_ms(solver.factor, repeat)
        solver.factor()
        _sync()
        solve_ms, solve_all = _time_ms(solver.solve, repeat)
        return {
            "ok": True,
            "plan_ms": plan_ms,
            "factor_ms": factor_ms,
            "solve_ms": solve_ms,
            "plan_all_ms": plan_all,
            "factor_all_ms": factor_all,
            "solve_all_ms": solve_all,
        }
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            solver.free()
        finally:
            _cleanup()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--configs", nargs="+", default=["3,20", "5,40", "10,80"],
                   help="Problem configs as M,N entries.")
    p.add_argument("--batch-sizes", nargs="+", type=int,
                   default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--modes", nargs="+", default=["ubatch", "stack"],
                   choices=["ubatch", "stack"])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--rho", type=float, default=1e-6)
    p.add_argument("--delta", type=float, default=1e-6)
    p.add_argument("--save", type=Path,
                   default=_HERE / "results" / "cudss_batch_vs_stack.json")
    args = p.parse_args()

    payload = {
        "params": {
            "configs": args.configs,
            "batch_sizes": args.batch_sizes,
            "repeat": args.repeat,
            "rho": args.rho,
            "delta": args.delta,
            "matrix": "lower triangle of symmetric [P+rhoI A.T; A -deltaI]",
        },
        "results": {},
    }

    for cfg in args.configs:
        M, N = (int(x) for x in cfg.split(","))
        K_full = build_chain_mass_kkt(M, N, args.rho, args.delta)
        K = lower_triangle(K_full)
        key = f"M{M}_N{N}"
        payload["results"][key] = {
            "single_dim": int(K.shape[0]),
            "single_nnz": int(K.nnz),
            "single_full_nnz": int(K_full.nnz),
            "modes": {mode: {} for mode in args.modes},
        }
        print(f"\nConfig {key}: single_dim={K.shape[0]}, single_nnz={K.nnz}", flush=True)
        for B in args.batch_sizes:
            print(f"  B={B}", flush=True)
            for mode in args.modes:
                rec = run_one(K, B, mode, args.repeat)
                payload["results"][key]["modes"][mode][str(B)] = rec
                if rec["ok"]:
                    print(
                        f"    {mode:<6s} plan={rec['plan_ms']:8.2f} ms "
                        f"factor={rec['factor_ms']:8.2f} ms "
                        f"solve={rec['solve_ms']:8.2f} ms",
                        flush=True,
                    )
                else:
                    print(f"    {mode:<6s} failed: {rec['error']}", flush=True)
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(payload, indent=2))
        print(f"  partial results saved to {args.save}", flush=True)

    print(f"\nSaved {args.save}")


if __name__ == "__main__":
    main()
