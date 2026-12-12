"""cuPIQP dense solver interface (GPU, natively batched).

One ``cupiqp.DenseSolver`` solves the whole batch, one interior-point
trajectory per problem. The data is already on the device when ``solve()``
runs, so nothing is copied in the timed window.
"""

import cupy as cp
import numpy as np
import nvtx

from ..base import (QPSolverInterface, QPDataHost, QPResult, SOLVER_COLORS,
                    _CUPIQP_AVAILABLE)

_FIELDS = ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u")


class CupiqpDenseSolver(QPSolverInterface):
    """cuPIQP dense backend (``cupiqp.DenseSolver``)."""

    @property
    def name(self) -> str:
        return "cupiqp-dense"

    def _prepare_data(self, data: QPDataHost) -> None:
        if not _CUPIQP_AVAILABLE:
            raise ImportError("cupiqp is required for CupiqpDenseSolver")
        self._data = data
        dt = cp.float32 if self.dtype == "float32" else cp.float64
        self._native = {k: cp.asarray(getattr(data, k), dtype=dt)
                        for k in _FIELDS if getattr(data, k) is not None}

    def _warp_dtype(self):
        import warp as wp
        return wp.float64 if self.dtype == "float64" else wp.float32

    @nvtx.annotate("cupiqp::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        import cupiqp
        self._solver = cupiqp.DenseSolver(dtype=self._warp_dtype())
        s = self._solver.settings
        s.max_iter = self.max_iter
        s.eps_abs = self.tol_abs
        s.eps_rel = self.tol_rel
        s.eps_duality_gap_abs = self.tol_abs
        s.eps_duality_gap_rel = self.tol_rel
        s.verbose = False
        self._solver.setup(**self._native)

    @nvtx.annotate("cupiqp::solve", color=SOLVER_COLORS["cupiqp"])
    def solve(self) -> None:
        self._solver.solve()
        cp.cuda.Device(0).synchronize()

    def _collect_result(self) -> QPResult:
        from cupiqp import Status
        r = self._solver.result
        status = r.info.status.numpy()
        return QPResult(solver_name=self.name, x=r.x.numpy().copy(), total_time_ms=0.0,
                        total_times_all=np.empty(0),
                        n_solved=int((status == Status.CUPIQP_SOLVED.value).sum()),
                        total=self._data.B, n_iter_max=int(r.info.iter.numpy().max()), iters=r.info.iter.numpy().copy(),
                        tol_used=self.tol_abs)
