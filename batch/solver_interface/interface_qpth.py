"""qpth batched solver interface (GPU, PyTorch, natively batched)."""

import numpy as np
import nvtx
import torch

from typedef import DenseBatchedQPDataHost, BatchedQPResult
from .base import BatchedQPSolver, SOLVER_COLORS, _QPTH_AVAILABLE


class QpthBatchedSolver(BatchedQPSolver):
    """qpth batched solver (GPU, PyTorch)."""

    @property
    def name(self) -> str:
        return "qpth"

    def _prepare_data(self, data: DenseBatchedQPDataHost) -> None:
        if not _QPTH_AVAILABLE:
            raise ImportError("qpth is required for QpthBatchedSolver")

        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        native_dtype = torch.float32 if self.dtype == "float32" else torch.float64

        self._Q = torch.tensor(data.P, dtype=native_dtype, device='cuda')
        self._p = torch.tensor(data.c, dtype=native_dtype, device='cuda')

        # qpth uses: Ax = b, Gx <= h (one-sided)
        # Same conversion as qpax
        if p > 0:
            self._A = torch.tensor(data.A, dtype=native_dtype, device='cuda')
            self._b = torch.tensor(data.b, dtype=native_dtype, device='cuda')
        else:
            self._A = torch.empty(0, dtype=native_dtype, device='cuda')
            self._b = torch.empty(0, dtype=native_dtype, device='cuda')

        G_parts = []
        h_parts = []

        # Pass +/-inf bounds straight through (no filtering). This is the
        # opposite of QpaxBatchedSolver, which *drops* infinite rows so that
        # every batch member shares the finite-bound mask its fixed-shape
        # vmapped solve requires. qpth has no such fixed-shape constraint:
        # QPFunction accepts a row with ``h = +inf`` and leaves it inactive
        # (no barrier effect), so the rows are kept rather than reshaped out.
        if data.G is not None and data.h_u is not None:
            G_parts.append(torch.tensor(data.G, dtype=native_dtype, device='cuda'))
            h_parts.append(torch.tensor(data.h_u, dtype=native_dtype, device='cuda'))
        if data.G is not None and data.h_l is not None:
            G_parts.append(-torch.tensor(data.G, dtype=native_dtype, device='cuda'))
            h_parts.append(-torch.tensor(data.h_l, dtype=native_dtype, device='cuda'))
        if data.x_u is not None:
            eye_b = torch.eye(n, dtype=native_dtype, device='cuda').unsqueeze(0).expand(B, -1, -1)
            G_parts.append(eye_b)
            h_parts.append(torch.tensor(data.x_u, dtype=native_dtype, device='cuda'))
        if data.x_l is not None:
            eye_b = torch.eye(n, dtype=native_dtype, device='cuda').unsqueeze(0).expand(B, -1, -1)
            G_parts.append(-eye_b)
            h_parts.append(-torch.tensor(data.x_l, dtype=native_dtype, device='cuda'))

        if G_parts:
            self._G = torch.cat(G_parts, dim=1)
            self._h = torch.cat(h_parts, dim=1)
        else:
            self._G = torch.empty(B, 0, n, dtype=native_dtype, device='cuda')
            self._h = torch.empty(B, 0, dtype=native_dtype, device='cuda')

    @nvtx.annotate("qpth::setup", color=SOLVER_COLORS["qpth"])
    def setup(self) -> None:
        from qpth.qp import QPFunction
        self._qp_fn = QPFunction(verbose=0, maxIter=self.max_iter, eps=self.tol_abs, check_Q_spd=False)
        self._last_x = None
        self._solve_error: str | None = None

    @nvtx.annotate("qpth::solve", color=SOLVER_COLORS["qpth"])
    def solve(self) -> None:
        # qpth's QPFunction silently returns None on internal failure (most
        # commonly CUDA OOM at large batches, or singular KKT systems for
        # specific problems). Catching here means the whole benchmark sweep
        # keeps running and the failure is recorded as "all unsolved" in
        # ``_collect_result`` instead of crashing the harness.
        try:
            with torch.no_grad():
                out = self._qp_fn(self._Q, self._p, self._G, self._h, self._A, self._b)
            torch.cuda.synchronize()
            if out is None:
                self._solve_error = "QPFunction returned None"
            self._last_x = out
        except Exception as e:
            self._solve_error = f"{type(e).__name__}: {e}"
            self._last_x = None

    def _collect_result(self) -> BatchedQPResult:
        B, n = self._data.B, self._data.n
        if self._last_x is None:
            return BatchedQPResult(
                x=np.full((B, n), np.nan, dtype=self._data.P.dtype),
                setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
                n_optimal=0, n_terminated=0, total=B,
                solver_name=self.name,
                index_nonoptimal=list(range(B)),
                index_unterminated=list(range(B)),
            )
        # qpth doesn't expose per-problem convergence or iter count.
        return BatchedQPResult(
            x=self._last_x.cpu().numpy(),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=-1, n_terminated=-1, total=B,
            solver_name=self.name,
            index_nonoptimal=[],
            index_unterminated=[],
        )


