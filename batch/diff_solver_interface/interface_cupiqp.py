"""cuPIQP differentiable batched solver interfaces (dense / sparse, GPU).

Core API: ``enable_grad`` + ``solver.backward(grad_x)`` -> ``grad_data.c``.
"""

from abc import abstractmethod

import numpy as np
import nvtx
import cupy as cp

from typedef import DenseBatchedQPDataHost
from .base import (
    BatchedDiffQPSolver,
    _GRADIENT_SMOOTHING_MU,
    _CUPIQP_AVAILABLE,
    SOLVER_COLORS,
)


class _CupiqpDiffSolverBase(BatchedDiffQPSolver):
    """Shared cuPIQP forward/backward plumbing.

    The forward solve builds the KKT factorization; ``backward(grad_x=...)``
    reuses that cached factor to solve the adjoint system and returns the QP
    data gradients, of which ``.c`` is the cost gradient this benchmark wants.

    Subclasses set ``_GRADIENT_SMOOTHING``: when True, cuPIQP differentiates a
    relaxed KKT system (a small re-solve toward complementarity ``s.z = mu``
    with the default ``gradient_smoothing_mu = 1e-3``) so the gradient stays
    smooth across active-set changes, at an O(mu) bias. This makes the backward
    pass do extra work (a few relaxation iterations), so the smoothed variants
    are expected to have a larger backward time and a grad that differs from the
    exact (unsmoothed) reference -- by design, akin to qpax's ``target_kappa``.
    """

    _GRADIENT_SMOOTHING: bool = False

    @abstractmethod
    def _make_solver(self):
        """Construct the concrete cuPIQP solver (Dense / Sparse)."""
        ...

    @abstractmethod
    def _to_native(self, data: DenseBatchedQPDataHost) -> dict:
        """Build the kwargs dict for ``solver.setup``."""
        ...

    def _prepare_data(self, data: DenseBatchedQPDataHost,
                      grad_x: np.ndarray) -> None:
        if not _CUPIQP_AVAILABLE:
            raise ImportError("cupiqp is required for the cuPIQP diff solvers")
        self._data = data
        self._setup_kwargs = self._to_native(data)
        self._grad_x = cp.asarray(grad_x, dtype=cp.float64)

    def setup(self) -> None:
        solver = self._make_solver()
        solver.settings.enable_grad = True
        # Opt into relaxed-KKT gradient smoothing for the *-smooth variants. The
        # smoothing strength is the shared global knob, so cuPIQP and qpax-smooth
        # relax toward the same complementarity target (mu == qpax target_kappa).
        solver.settings.gradient_smoothing_mu = _GRADIENT_SMOOTHING_MU
        solver.settings.gradient_smoothing = self._GRADIENT_SMOOTHING
        solver.settings.gradient_smoothing_max_iter = 3
        solver.settings.max_iter = self.max_iter
        solver.settings.eps_abs = self.tol_abs
        solver.settings.verbose = False
        solver.setup(**self._setup_kwargs)
        self._solver = solver

    def forward(self) -> None:
        self._status = self._solver.solve()
        cp.cuda.Device(0).synchronize()

    def backward(self) -> None:
        grad_data = self._solver.backward(grad_x=self._grad_x)
        # grad_data.c is the dL/dc VJP, shape (B, n). Reuse-buffer semantics:
        # copy so a later backward() does not overwrite the collected value.
        self._grad_c = cp.asnumpy(grad_data.c).copy()
        cp.cuda.Device(0).synchronize()

    def _collect_result(self):
        from cupiqp import Status as CupiqpStatus
        r = self._solver.result
        status_np = cp.asnumpy(r.info._status_value)
        n_optimal = int((status_np == CupiqpStatus.CUPIQP_SOLVED.value).sum())
        x = cp.asnumpy(r.x)
        n_iter_max = int(r.info.iter.max())
        return x, self._grad_c, n_optimal, n_iter_max


class CupiqpDenseDiffSolver(_CupiqpDiffSolverBase):
    """cuPIQP dense backend, forward + backward (gradient w.r.t. c)."""

    @property
    def name(self) -> str:
        return "cupiqp-dense"

    @nvtx.annotate("cupiqp-dense::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        super().setup()

    @nvtx.annotate("cupiqp-dense::forward", color=SOLVER_COLORS["cupiqp"])
    def forward(self) -> None:
        super().forward()

    @nvtx.annotate("cupiqp-dense::backward", color=SOLVER_COLORS["cupiqp"])
    def backward(self) -> None:
        super().backward()

    def _make_solver(self):
        import cupiqp
        return cupiqp.DenseSolver(dtype=self.dtype)

    def _to_native(self, data: DenseBatchedQPDataHost) -> dict:
        return dict(
            P=cp.array(data.P), c=cp.array(data.c),
            A=cp.array(data.A) if data.A is not None else None,
            b=cp.array(data.b) if data.b is not None else None,
            G=cp.array(data.G) if data.G is not None else None,
            h_l=cp.array(data.h_l) if data.h_l is not None else None,
            h_u=cp.array(data.h_u) if data.h_u is not None else None,
            x_l=cp.array(data.x_l) if data.x_l is not None else None,
            x_u=cp.array(data.x_u) if data.x_u is not None else None,
        )


class CupiqpSparseDiffSolver(_CupiqpDiffSolverBase):
    """cuPIQP sparse backend, forward + backward (gradient w.r.t. c)."""

    @property
    def name(self) -> str:
        return "cupiqp-sparse"

    @nvtx.annotate("cupiqp-sparse::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        super().setup()

    @nvtx.annotate("cupiqp-sparse::forward", color=SOLVER_COLORS["cupiqp"])
    def forward(self) -> None:
        super().forward()

    @nvtx.annotate("cupiqp-sparse::backward", color=SOLVER_COLORS["cupiqp"])
    def backward(self) -> None:
        super().backward()

    def _make_solver(self):
        import cupiqp
        return cupiqp.SparseSolver(dtype=self.dtype)

    def _to_native(self, data: DenseBatchedQPDataHost) -> dict:
        sdata = data.to_sparse() if isinstance(data, DenseBatchedQPDataHost) else data
        return dict(
            P=sdata.P.to_cupiqp_sparse_format(),
            c=cp.array(sdata.c),
            A=sdata.A.to_cupiqp_sparse_format() if sdata.A is not None else None,
            b=cp.array(sdata.b) if sdata.b is not None else None,
            G=sdata.G.to_cupiqp_sparse_format() if sdata.G is not None else None,
            h_l=cp.array(sdata.h_l) if sdata.h_l is not None else None,
            h_u=cp.array(sdata.h_u) if sdata.h_u is not None else None,
            x_l=cp.array(sdata.x_l) if sdata.x_l is not None else None,
            x_u=cp.array(sdata.x_u) if sdata.x_u is not None else None,
        )


class CupiqpDenseSmoothDiffSolver(CupiqpDenseDiffSolver):
    """cuPIQP dense backend with relaxed-KKT gradient smoothing (mu=1e-3)."""

    _GRADIENT_SMOOTHING = True

    @property
    def name(self) -> str:
        return "cupiqp-dense-smooth"


class CupiqpSparseSmoothDiffSolver(CupiqpSparseDiffSolver):
    """cuPIQP sparse backend with relaxed-KKT gradient smoothing (mu=1e-3)."""

    _GRADIENT_SMOOTHING = True

    @property
    def name(self) -> str:
        return "cupiqp-sparse-smooth"
