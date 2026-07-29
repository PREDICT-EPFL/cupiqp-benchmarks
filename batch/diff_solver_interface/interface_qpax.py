"""qpax differentiable batched solver interface (GPU, JAX).

Uses ``jax.vjp`` on ``solve_qp_primal`` with a relaxed-KKT smoothed gradient.
"""

from functools import partial

import numpy as np
import nvtx
import jax
import jax.numpy as jnp

from typedef import DenseBatchedQPDataHost
from utils import ensure_jax_float64
from .base import (
    BatchedDiffQPSolver,
    _GRADIENT_SMOOTHING_MU,
    _QPAX_AVAILABLE,
    SOLVER_COLORS,
)


class QpaxDiffSolver(BatchedDiffQPSolver):
    """qpax batched solver with reverse-mode gradient w.r.t. c (GPU, JAX).

    Two-sided bounds are reformulated into one-sided ``G x <= h`` exactly as
    the forward qpax wrapper does. Because this benchmark's polytopes always
    carry finite box bounds and no equalities, every stacked row is finite, so
    no inert-row padding is needed.

    forward() runs ``jax.vjp`` over the jitted primal solve, returning x and
    saving the linearization residuals; backward() applies the transpose VJP
    only, so its timing isolates the reverse pass (see base module docstring).

    qpax's explicit backend always differentiates a relaxed KKT system whose
    complementarity target is the ``target_kappa`` setting, so the amount of
    gradient smoothing is controlled by that single number. This class exposes
    it via the ``_target_kappa`` property: the plain ``qpax`` (exact) variant
    ties it to the solver tolerance ``tol_abs`` (eps_abs), so the relaxation is
    no larger than the forward solve's own accuracy and the gradient matches
    cuPIQP's exact one; the ``qpax-smooth`` subclass raises it to the shared
    ``_GRADIENT_SMOOTHING_MU`` -- the same value cuPIQP uses for
    ``gradient_smoothing_mu`` -- so the two smoothed backends are compared at an
    identical relaxation strength.
    """

    @property
    def _target_kappa(self) -> float:
        """Relaxed-KKT complementarity target: exact qpax uses the tolerance."""
        return self.tol_abs

    @property
    def name(self) -> str:
        return "qpax"

    def _prepare_data(self, data: DenseBatchedQPDataHost,
                      grad_x: np.ndarray) -> None:
        if not _QPAX_AVAILABLE:
            raise ImportError("qpax is required for QpaxDiffSolver")
        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m

        if self.dtype == "float64":
            ensure_jax_float64(True)
        jdtype = jnp.float64 if self.dtype == "float64" else jnp.float32

        self._Ps = jnp.asarray(data.P, dtype=jdtype)
        self._cs = jnp.asarray(data.c, dtype=jdtype)
        self._v = jnp.asarray(grad_x, dtype=jdtype)

        if p > 0:
            self._As = jnp.asarray(data.A, dtype=jdtype)
            self._bs = jnp.asarray(data.b, dtype=jdtype)
        else:
            self._As = jnp.zeros((B, 0, n), dtype=jdtype)
            self._bs = jnp.zeros((B, 0), dtype=jdtype)

        # Stack two-sided bounds into one-sided G x <= h. All bounds are finite
        # in this benchmark, so rows are appended verbatim (no inert padding).
        G_parts, h_parts = [], []

        def _append(mat, bound, sign=1.0):
            G_parts.append(jnp.asarray(sign * np.asarray(mat, dtype=np.float64),
                                       dtype=jdtype))
            h_parts.append(jnp.asarray(sign * np.asarray(bound, dtype=np.float64),
                                       dtype=jdtype))

        if data.G is not None and data.h_u is not None:
            _append(data.G, data.h_u)
        if data.G is not None and data.h_l is not None:
            _append(data.G, data.h_l, sign=-1.0)
        if data.x_u is not None:
            eye_b = np.broadcast_to(np.eye(n), (B, n, n))
            _append(eye_b, data.x_u)
        if data.x_l is not None:
            eye_b = np.broadcast_to(np.eye(n), (B, n, n))
            _append(eye_b, data.x_l, sign=-1.0)

        if G_parts:
            self._Gs = jnp.concatenate(G_parts, axis=1)
            self._hs = jnp.concatenate(h_parts, axis=1)
        else:
            self._Gs = jnp.zeros((B, 0, n), dtype=jdtype)
            self._hs = jnp.zeros((B, 0), dtype=jdtype)

    @nvtx.annotate("qpax::setup", color=SOLVER_COLORS["qpax"])
    def setup(self) -> None:
        import qpax
        # target_kappa controls the relaxed-KKT smoothing (only the primal
        # solve accepts it; the full solve below is used solely for convergence
        # counts, which the smoothing target does not affect).
        solve_primal = partial(qpax.solve_qp_primal, backend="e",
                               solver_tol=self.tol_abs, max_iter=self.max_iter,
                               target_kappa=self._target_kappa)
        solve_full = partial(qpax.solve_qp, backend="e",
                             solver_tol=self.tol_abs, max_iter=self.max_iter)

        # Forward map differentiated w.r.t. c only: x(c) with the other data
        # fixed, vmapped over the batch and jitted.
        self._fwd_c = jax.jit(lambda cs: jax.vmap(
            solve_primal, in_axes=(0, 0, 0, 0, 0, 0))(
                self._Ps, cs, self._As, self._bs, self._Gs, self._hs))

        # Full solve (x, s, z, y, converged, iters) for the convergence count.
        self._full_solve = jax.jit(jax.vmap(
            solve_full, in_axes=(0, 0, 0, 0, 0, 0)))

    @nvtx.annotate("qpax::forward", color=SOLVER_COLORS["qpax"])
    def forward(self) -> None:
        # jax.vjp runs the forward and saves the linearization residuals the
        # backward pass consumes; the vjp closure is stored for backward().
        self._x, self._vjp_fn = jax.vjp(self._fwd_c, self._cs)
        self._x.block_until_ready()

    @nvtx.annotate("qpax::backward", color=SOLVER_COLORS["qpax"])
    def backward(self) -> None:
        (g,) = self._vjp_fn(self._v)       # transpose VJP only
        g.block_until_ready()
        self._grad_c = g

    def _collect_result(self):
        # A separate full solve gives the per-problem convergence flags / iters
        # (outside the timed window). x / grad_c come from the timed passes.
        _, _, _, _, converged, iters = self._full_solve(
            self._Ps, self._cs, self._As, self._bs, self._Gs, self._hs)
        converged_np = np.asarray(converged)
        n_optimal = int(converged_np.sum())
        n_iter_max = int(np.asarray(iters).max())
        return (np.asarray(self._x), np.asarray(self._grad_c),
                n_optimal, n_iter_max)


class QpaxSmoothDiffSolver(QpaxDiffSolver):
    """qpax with relaxed-KKT gradient smoothing.

    ``target_kappa`` is the shared ``_GRADIENT_SMOOTHING_MU`` -- the same value
    cuPIQP uses for ``gradient_smoothing_mu`` -- so the two smoothed backends
    relax toward an identical complementarity target and are directly comparable.
    """

    @property
    def _target_kappa(self) -> float:
        return _GRADIENT_SMOOTHING_MU

    @property
    def name(self) -> str:
        return "qpax-smooth"

    @nvtx.annotate("qpax-smooth::setup", color=SOLVER_COLORS["qpax"])
    def setup(self) -> None:
        super().setup()

    @nvtx.annotate("qpax-smooth::forward", color=SOLVER_COLORS["qpax"])
    def forward(self) -> None:
        super().forward()

    @nvtx.annotate("qpax-smooth::backward", color=SOLVER_COLORS["qpax"])
    def backward(self) -> None:
        super().backward()
