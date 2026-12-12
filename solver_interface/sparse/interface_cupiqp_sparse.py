"""cuPIQP sparse solver interface (GPU, cuDSS, natively batched).

One ``cupiqp.SparseSolver`` solves the whole batch. ``P``, ``A`` and ``G`` are
passed as shared-pattern CSR (the union over the batch of the nonzero
positions) with per-problem values. The data is already on the device when
``solve()`` runs, so nothing is copied in the timed window.
"""

import cupy as cp
import numpy as np
import nvtx

from ..base import (QPSolverInterface, QPDataHost, SparseQPDataHost, QPResult, SOLVER_COLORS,
                    _CUPIQP_AVAILABLE, union_csr)

_VECTORS = ("c", "b", "h_l", "h_u", "x_l", "x_u")
_MATRICES = ("P", "A", "G")


class CupiqpSparseSolver(QPSolverInterface):
    """cuPIQP sparse backend (``cupiqp.SparseSolver``)."""

    @property
    def name(self) -> str:
        return "cupiqp-sparse"

    def _prepare_data(self, data: QPDataHost) -> None:
        if not _CUPIQP_AVAILABLE:
            raise ImportError("cupiqp is required for CupiqpSparseSolver")
        self._data = data
        dt = cp.float32 if self.dtype == "float32" else cp.float64
        native = {}
        if isinstance(data, SparseQPDataHost):
            # Shared-pattern CSR given directly; the matrices are never densified.
            for k in ("P", "A"):
                pattern = getattr(data, k)
                if k == "A" and pattern.shape[0] == 0:
                    continue                                    # no equality constraints
                native[k] = (cp.asarray(pattern.indptr.astype(np.int32)),
                             cp.asarray(pattern.indices.astype(np.int32)),
                             cp.asarray(getattr(data, k + "_values"), dtype=dt))
            if data.G is not None:
                native["G"] = (cp.asarray(data.G.indptr.astype(np.int32)),
                               cp.asarray(data.G.indices.astype(np.int32)),
                               cp.asarray(data.G_values, dtype=dt))
            for k in ("c", "b", "x_l", "x_u", "h_l", "h_u"):
                if getattr(data, k) is not None and not (k == "b" and data.A.shape[0] == 0):
                    native[k] = cp.asarray(getattr(data, k), dtype=dt)
            self._native = native
            return
        for k in _MATRICES:
            mats = getattr(data, k)
            if mats is not None:
                indptr, indices, values = union_csr(mats)
                native[k] = (cp.asarray(indptr), cp.asarray(indices), cp.asarray(values, dtype=dt))
        for k in _VECTORS:
            vec = getattr(data, k)
            if vec is not None:
                native[k] = cp.asarray(vec, dtype=dt)
        self._native = native

    def _warp_dtype(self):
        import warp as wp
        return wp.float64 if self.dtype == "float64" else wp.float32

    @nvtx.annotate("cupiqp-sparse::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        import cupiqp
        self._solver = cupiqp.SparseSolver(dtype=self._warp_dtype())
        s = self._solver.settings
        s.max_iter = self.max_iter
        s.eps_abs = self.tol_abs
        s.eps_rel = self.tol_rel
        s.eps_duality_gap_abs = self.tol_abs
        s.eps_duality_gap_rel = self.tol_rel
        s.verbose = False
        self._solver.setup(**self._native)

    @nvtx.annotate("cupiqp-sparse::solve", color=SOLVER_COLORS["cupiqp"])
    def solve(self) -> None:
        self._solver.solve()
        cp.cuda.Device(0).synchronize()

    def solved_count(self):
        from cupiqp import Status
        return int((self._solver.result.info.status.numpy() == Status.CUPIQP_SOLVED.value).sum())

    def _collect_result(self) -> QPResult:
        from cupiqp import Status
        r = self._solver.result
        status = r.info.status.numpy()
        return QPResult(solver_name=self.name, x=r.x.numpy().copy(), total_time_ms=0.0,
                        total_times_all=np.empty(0),
                        n_solved=int((status == Status.CUPIQP_SOLVED.value).sum()),
                        total=self._data.B, n_iter_max=int(r.info.iter.numpy().max()), iters=r.info.iter.numpy().copy(),
                        tol_used=self.tol_abs)
