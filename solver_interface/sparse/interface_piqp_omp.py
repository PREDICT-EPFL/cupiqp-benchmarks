"""PIQP sparse interface (CPU, C++ with OpenMP).

Wraps ``piqp_batched.SparseBatchedSolver`` (see ``solver_interface/cpu_solvers/piqp_batched``): one
persistent ``piqp::SparseSolver`` per OpenMP thread and a single parallel loop
over the problems of the batch in shared memory. ``P``, ``A`` and ``G`` are
passed as shared-pattern CSR (the union over the batch of the nonzero
positions; only the upper triangle of ``P``) with per-problem values.

The timed ``solve()`` is the wall time of ``num_threads`` cores working in
parallel. With ``cpus`` (a list of core ids) thread ``k`` is pinned to
``cpus[k]`` and the number of threads is ``len(cpus)``.
"""

import nvtx
import numpy as np

from ..base import (QPSolverInterface, QPDataHost, QPResult, SOLVER_COLORS)

DEFAULT_NUM_THREADS = 8


class PiqpOmpSparseSolver(QPSolverInterface):
    """PIQP sparse backend on ``num_threads`` OpenMP threads (default 8)."""

    def __init__(self, tol_abs: float = 1e-5, tol_rel: float = 1e-12, max_iter: int = 300,
                 dtype: str = "float64", num_threads: int = None, cpus: list = None,
                 dynamic_chunk: int = 0):
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel, max_iter=max_iter, dtype=dtype)
        self.dynamic_chunk = int(dynamic_chunk)              # > 0: dynamic OpenMP loop schedule with this chunk size
        self.cpus = list(cpus) if cpus else None
        self.num_threads = len(self.cpus) if self.cpus else (num_threads or DEFAULT_NUM_THREADS)

    @property
    def name(self) -> str:
        return "piqp-omp-sparse"

    def _prepare_data(self, data: QPDataHost) -> None:
        from ..cpu_solvers.piqp_batched import csr_from_dense
        self._data = data
        self._kwargs = dict(
            P=csr_from_dense(data.P, upper=True), c=data.c,
            A=csr_from_dense(data.A) if data.A is not None else None, b=data.b,
            G=csr_from_dense(data.G) if data.G is not None else None,
            h_l=data.h_l, h_u=data.h_u, x_l=data.x_l, x_u=data.x_u)

    @nvtx.annotate("piqp-omp-sparse::setup", color=SOLVER_COLORS["piqp"])
    def setup(self) -> None:
        from ..cpu_solvers.piqp_batched import SparseBatchedSolver
        self._solver = SparseBatchedSolver(
            num_threads=self.num_threads, cpus=self.cpus, eps_abs=self.tol_abs, eps_rel=self.tol_rel,
            eps_duality_gap_abs=self.tol_abs, eps_duality_gap_rel=self.tol_rel, max_iter=self.max_iter,
            dtype=self.dtype, dynamic_schedule=self.dynamic_chunk > 0, dynamic_chunk=max(1, self.dynamic_chunk))
        self._solver.setup(**self._kwargs)

    @nvtx.annotate("piqp-omp-sparse::solve", color=SOLVER_COLORS["piqp"])
    def solve(self) -> None:
        self._result = self._solver.solve()

    def _collect_result(self) -> QPResult:
        r = self._result
        info = (f"{self.num_threads} OpenMP threads" + (f" pinned to cores {self.cpus}" if self.cpus else "")
                + (f", dynamic schedule (chunk {self.dynamic_chunk})" if self.dynamic_chunk > 0 else ""))
        return QPResult(solver_name=self.name, x=r.x.astype(np.float64), total_time_ms=0.0,
                        total_times_all=np.empty(0), n_solved=r.n_solved, total=self._data.B,
                        n_iter_max=int(r.iter.max()), iters=np.array(r.iter, copy=True), tol_used=self.tol_abs, info=info)

    def teardown(self) -> None:
        if getattr(self, "_solver", None) is not None:
            self._solver.close()
            self._solver = None
