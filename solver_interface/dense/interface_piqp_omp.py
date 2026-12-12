"""PIQP dense interface (CPU, C++ with OpenMP).

Wraps ``piqp_batched.DenseBatchedSolver`` (see ``solver_interface/cpu_solvers/piqp_batched``): one
persistent ``piqp::DenseSolver`` per OpenMP thread, a single parallel loop over
the problems of the batch in shared memory, no Python in the loop and no
inter-process transfer. The numpy arrays are handed over without a copy.

The timed ``solve()`` is the wall time of ``num_threads`` cores working in
parallel. With ``cpus`` (a list of core ids) thread ``k`` is pinned to
``cpus[k]`` and the number of threads is ``len(cpus)``.
"""

import nvtx
import numpy as np

from ..base import (QPSolverInterface, QPDataHost, QPResult, SOLVER_COLORS)

DEFAULT_NUM_THREADS = 8


class PiqpOmpDenseSolver(QPSolverInterface):
    """PIQP dense backend on ``num_threads`` OpenMP threads (default 8)."""

    def __init__(self, tol_abs: float = 1e-5, tol_rel: float = 1e-12, max_iter: int = 300,
                 dtype: str = "float64", num_threads: int = None, cpus: list = None):
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel, max_iter=max_iter, dtype=dtype)
        self.cpus = list(cpus) if cpus else None
        self.num_threads = len(self.cpus) if self.cpus else (num_threads or DEFAULT_NUM_THREADS)

    @property
    def name(self) -> str:
        return "piqp-omp-dense"

    def _prepare_data(self, data: QPDataHost) -> None:
        self._data = data
        self._arrays = {k: getattr(data, k) for k in ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u")
                        if getattr(data, k) is not None}

    @nvtx.annotate("piqp-omp::setup", color=SOLVER_COLORS["piqp"])
    def setup(self) -> None:
        from ..cpu_solvers.piqp_batched import DenseBatchedSolver
        self._solver = DenseBatchedSolver(
            num_threads=self.num_threads, cpus=self.cpus, eps_abs=self.tol_abs, eps_rel=self.tol_rel,
            eps_duality_gap_abs=self.tol_abs, eps_duality_gap_rel=self.tol_rel, max_iter=self.max_iter,
            dtype=self.dtype)
        self._solver.setup(**self._arrays)

    @nvtx.annotate("piqp-omp::solve", color=SOLVER_COLORS["piqp"])
    def solve(self) -> None:
        self._result = self._solver.solve()

    def _collect_result(self) -> QPResult:
        r = self._result
        info = f"{self.num_threads} OpenMP threads" + (f" pinned to cores {self.cpus}" if self.cpus else "")
        return QPResult(solver_name=self.name, x=r.x.astype(np.float64), total_time_ms=0.0,
                        total_times_all=np.empty(0), n_solved=r.n_solved, total=self._data.B,
                        n_iter_max=int(r.iter.max()), iters=np.array(r.iter, copy=True), tol_used=self.tol_abs, info=info)

    def teardown(self) -> None:
        if getattr(self, "_solver", None) is not None:
            self._solver.close()
            self._solver = None
