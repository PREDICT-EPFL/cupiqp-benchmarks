"""
PIQP (CPU) sparse-multistage reference solver for the batched chain-of-mass
benchmark.

PIQP is a CPU interior-point QP solver. Its ``sparse_multistage`` KKT backend
exploits the block structure of optimal-control QPs (the stacked variable order
``z = [x_0; u_0; ...; x_N]`` used here). Like HPIPM, PIQP has no batch mode, so
this wrapper runs it serially over the batch: it sets up once on the shared
sparsity pattern, then loops over the B problems, updating the per-problem data
before each solve.

The wrapper subclasses the shared :class:`BatchedQPSolver` so it shares the exact
timing methodology with the GPU solvers, and returns the flat stacked primal
solution.
"""

from pathlib import Path
import sys

import numpy as np
import nvtx

_batch_dir = str(Path(__file__).resolve().parent.parent)
if _batch_dir not in sys.path:
    sys.path.insert(0, _batch_dir)
_repo_root = str(Path(__file__).resolve().parent.parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from batched_solver_interface import BatchedQPSolver  # noqa: E402
from typedef import BatchedQPResult  # noqa: E402

try:
    import piqp
    _PIQP_AVAILABLE = True
except ImportError:
    _PIQP_AVAILABLE = False

_PIQP_COLOR = "purple"


class PiqpMultistageBatchedSolver(BatchedQPSolver):
    """PIQP (CPU) with the ``sparse_multistage`` KKT backend, run serially.

    Consumes the flat stacked sparse QP (``SparseBatchedQPDataHost``) directly;
    no OCP spec is needed because the multistage structure is implicit in the
    variable ordering.
    """

    @property
    def name(self) -> str:
        return "piqp-multistage"

    def _prepare_data(self, data) -> None:
        if not _PIQP_AVAILABLE:
            raise ImportError("piqp is not installed")
        self._data = data
        B = data.B
        # Per-problem scipy CSC matrices (shared sparsity pattern) and vectors.
        # Built here, outside the timed window.
        self._P = [data.P.to_scipy_csc(i) for i in range(B)]
        self._A = [data.A.to_scipy_csc(i) for i in range(B)]
        self._c = data.c
        self._b = data.b
        self._x_l = data.x_l
        self._x_u = data.x_u

    @nvtx.annotate("piqp-multistage::setup", color=_PIQP_COLOR)
    def setup(self) -> None:
        solver = piqp.SparseSolver()
        solver.settings.verbose = False
        solver.settings.eps_abs = self.tol_abs
        solver.settings.max_iter = self.max_iter
        solver.settings.kkt_solver = piqp.sparse_multistage
        solver.setup(P=self._P[0], c=self._c[0], A=self._A[0], b=self._b[0],
                     G=None, h_l=None, h_u=None,
                     x_l=self._x_l[0], x_u=self._x_u[0])
        self._solver = solver

    @nvtx.annotate("piqp-multistage::solve", color=_PIQP_COLOR)
    def solve(self) -> None:
        data = self._data
        B, D = data.B, data.n
        solver = self._solver

        x_flat = np.empty((B, D), dtype=np.float64)
        status = np.empty(B, dtype=np.int64)
        n_iter = np.empty(B, dtype=np.int64)
        for i in range(B):
            solver.update(P=self._P[i], c=self._c[i], A=self._A[i], b=self._b[i],
                          G=None, h_l=None, h_u=None,
                          x_l=self._x_l[i], x_u=self._x_u[i])
            solver.solve()
            r = solver.result
            x_flat[i] = np.asarray(r.x, dtype=np.float64).reshape(D)
            status[i] = int(r.info.status)
            n_iter[i] = int(r.info.iter)

        self._x_flat = x_flat
        self._status = status
        self._n_iter = n_iter

    def _collect_result(self) -> BatchedQPResult:
        B = self._data.B
        optimal = int(piqp.PIQP_SOLVED)
        status = self._status
        idx_nonoptimal = [i for i in range(B) if status[i] != optimal]
        terminal = {optimal, int(piqp.PIQP_PRIMAL_INFEASIBLE),
                    int(piqp.PIQP_DUAL_INFEASIBLE)}
        idx_unterminated = [i for i in range(B) if status[i] not in terminal]

        return BatchedQPResult(
            x=self._x_flat,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B - len(idx_nonoptimal),
            n_terminated=B - len(idx_unterminated),
            total=B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal,
            index_unterminated=idx_unterminated,
            n_iter_max=int(self._n_iter.max()),
        )
