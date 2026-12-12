"""qpax solver interface (GPU, JAX, natively batched through vmap).

The explicit predictor-corrector interior-point method of qpax runs in float64
as ``jax.jit(jax.vmap(qpax.solve_qp))`` over the batch, on device-resident
data.

qpax solves ``A x = b, G x <= h``, so the two-sided inequalities and the
bounds are stacked into rows of ``G x <= h``; infinite bounds have no row.

If the batch does not fully converge at the requested tolerance and ``relax_to`` is set (default
``RELAXED_TOL`` = 1e-4, ``None`` switches this off), ``setup()`` rebuilds the solver at ``relax_to``;
the result reports the tolerance actually used in ``tol_used``.
"""

import numpy as np
import nvtx
import jax
import jax.numpy as jnp

from ..base import (QPSolverInterface, QPDataHost, QPResult, SOLVER_COLORS,
                    _QPAX_AVAILABLE)

RELAXED_TOL = 1e-4


def _bound_rows(x_b, sign, n):
    """Rows ``sign * I[cols]`` and rhs ``sign * x_b[:, cols]`` for the finite bounds.

    The set of finite columns must be the same for every problem of the batch.
    """
    finite = np.isfinite(x_b)
    assert (finite == finite[0]).all(), "bound pattern must be shared across the batch"
    cols = np.nonzero(finite[0])[0]
    rows = np.zeros((x_b.shape[0], len(cols), n))
    rows[:, np.arange(len(cols)), cols] = sign
    return rows, sign * x_b[:, cols]


class QpaxSolver(QPSolverInterface):
    """qpax explicit interior-point solver (JAX, GPU)."""

    def __init__(self, *args, relax_to=RELAXED_TOL, **kwargs):
        super().__init__(*args, **kwargs)
        self.relax_to = relax_to

    @property
    def name(self) -> str:
        return "qpax"

    def _prepare_data(self, data: QPDataHost) -> None:
        if not _QPAX_AVAILABLE:
            raise ImportError("qpax is required for QpaxSolver")
        if self.dtype == "float64":
            jax.config.update("jax_enable_x64", True)
        jdtype = jnp.float64 if self.dtype == "float64" else jnp.float32
        self._data = data
        B, n = data.B, data.n

        rows, rhs = [], []
        if data.G is not None:
            if data.h_u is not None:
                rows.append(data.G); rhs.append(data.h_u)
            if data.h_l is not None:
                rows.append(-data.G); rhs.append(-data.h_l)
        for bound, sign in ((data.x_u, 1.0), (data.x_l, -1.0)):
            if bound is not None:
                r, v = _bound_rows(bound, sign, n)
                if r.shape[1]:
                    rows.append(r); rhs.append(v)
        G = np.concatenate(rows, axis=1) if rows else np.zeros((B, 0, n))
        h = np.concatenate(rhs, axis=1) if rhs else np.zeros((B, 0))
        A = data.A if data.A is not None else np.zeros((B, 0, n))
        b = data.b if data.A is not None else np.zeros((B, 0))

        self._args = tuple(jnp.asarray(v, dtype=jdtype) for v in (data.P, data.c, A, b, G, h))
        jax.block_until_ready(self._args)

    def _build(self, tol: float):
        import qpax

        def solve_one(Q, q, A, b, G, h):
            return qpax.solve_qp(Q, q, A, b, G, h, backend="e",
                                 solver_tol=tol, max_iter=self.max_iter)

        self._batch_fn = jax.jit(jax.vmap(solve_one))
        out = self._batch_fn(*self._args)                # compile
        jax.block_until_ready(out)
        return out

    @nvtx.annotate("qpax::setup", color=SOLVER_COLORS["qpax"])
    def setup(self) -> None:
        self.tol_used = self.tol_abs
        out = self._build(self.tol_used)
        if not np.all(np.asarray(out[4]) == 1) and self.relax_to is not None and self.tol_used < self.relax_to:
            self.tol_used = self.relax_to
            self._build(self.tol_used)

    @nvtx.annotate("qpax::solve", color=SOLVER_COLORS["qpax"])
    def solve(self) -> None:
        self._last_out = self._batch_fn(*self._args)
        jax.block_until_ready(self._last_out)

    def _collect_result(self) -> QPResult:
        x, _, _, _, converged, iters = self._last_out
        converged = np.asarray(converged)
        return QPResult(solver_name=self.name, x=np.asarray(x), total_time_ms=0.0,
                        total_times_all=np.empty(0), n_solved=int((converged == 1).sum()),
                        total=self._data.B, n_iter_max=int(np.asarray(iters).max()), iters=np.array(iters, copy=True),
                        tol_used=self.tol_used)
