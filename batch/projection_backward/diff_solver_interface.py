"""
Differentiable batched QP solver interface for the backward (gradient) benchmark.

Companion to ``batch/batched_solver_interface.py`` (which only times the
forward solve). Here every solver additionally computes a reverse-mode
gradient of the primal solution with respect to the linear cost ``c``:

    given an upstream cotangent  v = dL/dx,  return  grad_c = (dx/dc)^T v

i.e. the vector-Jacobian product of the solution map ``c -> x(c)``. This is
the "gradient of the projected point w.r.t. c" the benchmark measures, one
``(n,)`` vector per batch member.

All solvers accept the same QP (matching the forward interface):

    min  0.5 x^T P x + c^T x
    s.t. A x = b
         h_l <= G x <= h_u
         x_l <= x <= x_u

Lifecycle (each step is timed independently by ``benchmark``):
    _prepare_data(data, grad_x)  --  numpy -> native conversion (NOT timed).
    setup()                      --  grad-enabled solver init (timed once).
    forward()                    --  primal solve; leaves whatever state the
                                     backward pass consumes (factorization for
                                     cuPIQP, linearization residuals for qpax).
    backward()                   --  reverse pass producing grad_c, reusing the
                                     state forward() left behind (timed).
    _collect_result()            --  pull x / grad_c to host (NOT timed).

Measurement note on the forward/backward split. cuPIQP's ``solve()`` builds the
KKT factorization that ``backward()`` reuses, so its forward already carries the
differentiation setup and its backward is the adjoint solve alone. The qpax
wrapper mirrors this: ``forward()`` runs ``jax.vjp`` over the jitted primal
solve (producing ``x`` and saving the linearization residuals) and
``backward()`` applies only the transpose VJP. So for every solver the
backward column is the reverse pass alone, not a fused forward+backward.

IMPORTANT: cuPIQP and qpax are NOT expected to return the same gradient. qpax's
explicit backend applies relaxed-KKT gradient smoothing (a fixed ``target_kappa``)
so its gradients stay smooth across active-set changes, biasing them by O(kappa);
cuPIQP's default backward differentiates the exact (unrelaxed) KKT system. The
two cuPIQP backends (dense / sparse) DO solve the same equations, so they should
agree; the benchmark reports each solver's grad_c relative to the cuPIQP-dense
reference, treating only the cuPIQP-dense vs cuPIQP-sparse gap as a correctness
signal and qpax's deviation as expected.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
import sys
import time
from pathlib import Path

import numpy as np
import nvtx
import cupy as cp
import jax
import jax.numpy as jnp

_batched_dir = str(Path(__file__).resolve().parent.parent)  # batch/
if _batched_dir not in sys.path:
    sys.path.insert(0, _batched_dir)

from typedef import DenseBatchedQPDataHost  # noqa: E402
from utils import ensure_jax_float64  # noqa: E402
from batched_solver_interface import (  # noqa: E402
    _CUPIQP_AVAILABLE,
    _QPAX_AVAILABLE,
    SOLVER_COLORS,
)


# ----------------------------------------------------------------------
# Two global gradient knobs for this benchmark, so cuPIQP and qpax are
# smoothed / relaxed at matching strengths and stay directly comparable:
#
#   * the solver tolerance ``eps_abs`` (a.k.a. ``tol_abs``, from ``--tol``)
#     doubles as the EXACT qpax ``target_kappa`` -- qpax always differentiates a
#     relaxed KKT, so we relax it no more than the forward solve's own accuracy
#     (cuPIQP's exact backend differentiates the unrelaxed KKT, so it needs no
#     analogue).
#   * ``_GRADIENT_SMOOTHING_MU`` sets BOTH cuPIQP's
#     ``settings.gradient_smoothing_mu`` and the SMOOTHED qpax ``target_kappa``,
#     so the two smoothed backends relax toward the same complementarity target.
# ----------------------------------------------------------------------
_GRADIENT_SMOOTHING_MU = 1e-3


@dataclass
class BackwardBenchResult:
    """Result of timing one differentiable solver's forward + backward pass.

    Holds the host-side primal solution ``x`` and the cost gradient
    ``grad_c`` (the dL/dc vector-Jacobian product for the upstream cotangent
    supplied to ``benchmark``), plus separate timing for setup, the forward
    solve, and the backward (gradient) pass.
    """

    x: np.ndarray                       # (B, n) primal solution
    grad_c: np.ndarray                  # (B, n) dL/dc for the given cotangent
    setup_time_ms: float
    forward_time_ms: float              # median over repeats
    forward_times_all: np.ndarray       # (n_repeats,)
    backward_time_ms: float             # median over repeats
    backward_times_all: np.ndarray      # (n_repeats,)
    n_optimal: int                      # forward solves judged converged
    total: int
    solver_name: str
    n_iter_max: int = -1

    @property
    def forward_time_std(self) -> float:
        a = np.asarray(self.forward_times_all, dtype=float)
        return float(np.std(a)) if a.size else 0.0

    @property
    def backward_time_std(self) -> float:
        a = np.asarray(self.backward_times_all, dtype=float)
        return float(np.std(a)) if a.size else 0.0


class BatchedDiffQPSolver(ABC):
    """Base class for differentiable batched QP solvers (forward + backward).

    Subclasses convert the problem in ``_prepare_data`` and the upstream
    cotangent it is handed, build a grad-enabled solver in ``setup``, run the
    primal solve in ``forward``, and produce ``grad_c`` (the cost gradient) in
    ``backward``. ``benchmark`` orchestrates and times these.
    """

    def __init__(self, tol_abs: float = 1e-6, max_iter: int = 300,
                 dtype: str = "float64"):
        if dtype not in ("float32", "float64"):
            raise ValueError(
                f"Unsupported solver dtype {dtype!r}; expected float32 or float64.")
        self.tol_abs = tol_abs
        self.max_iter = max_iter
        self.dtype = dtype

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def _prepare_data(self, data: DenseBatchedQPDataHost,
                      grad_x: np.ndarray) -> None:
        """Convert data + upstream cotangent ``grad_x`` (B, n) to native arrays."""
        ...

    @abstractmethod
    def setup(self) -> None:
        """Build the grad-enabled solver from the prepared data (timed once)."""
        ...

    @abstractmethod
    def forward(self) -> None:
        """Run the primal solve and end with a device sync."""
        ...

    @abstractmethod
    def backward(self) -> None:
        """Produce grad_c, reusing forward() state, ending with a device sync."""
        ...

    @abstractmethod
    def _collect_result(self):
        """Return ``(x, grad_c, n_optimal, n_iter_max)`` pulled to host."""
        ...

    def teardown(self) -> None:
        """Release resources allocated in ``setup``. Default no-op."""
        ...

    def benchmark(self, data: DenseBatchedQPDataHost, grad_x: np.ndarray,
                  n_repeats: int = 10) -> BackwardBenchResult:
        """Time setup once and time forward / backward over ``n_repeats``.

        ``_prepare_data`` runs once before timing. ``setup`` is timed once
        (includes any first-call JIT / symbolic cost). One warm-up
        forward+backward is excluded; then the forward solve is timed
        ``n_repeats`` times, and the backward (gradient) pass is timed
        ``n_repeats`` times -- each backward following a fresh forward so it
        reuses valid state. Medians are reported.
        """
        self._prepare_data(data, grad_x)

        try:
            t0 = time.perf_counter()
            self.setup()
            t1 = time.perf_counter()
            setup_time_ms = (t1 - t0) * 1000.0

            # Warm-up (excluded): primes the factor / JIT cache for both passes.
            self.forward()
            self.backward()

            fwd_times, bwd_times = [], []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                self.forward()
                t1 = time.perf_counter()
                fwd_times.append((t1 - t0) * 1000.0)

                # backward() reuses the state the forward() just produced.
                t0 = time.perf_counter()
                self.backward()
                t1 = time.perf_counter()
                bwd_times.append((t1 - t0) * 1000.0)

            x, grad_c, n_optimal, n_iter_max = self._collect_result()
        finally:
            self.teardown()

        return BackwardBenchResult(
            x=x, grad_c=grad_c,
            setup_time_ms=setup_time_ms,
            forward_time_ms=float(np.median(fwd_times)),
            forward_times_all=np.asarray(fwd_times, dtype=float),
            backward_time_ms=float(np.median(bwd_times)),
            backward_times_all=np.asarray(bwd_times, dtype=float),
            n_optimal=int(n_optimal),
            total=int(data.B),
            solver_name=self.name,
            n_iter_max=int(n_iter_max),
        )


# ======================================================================
# cuPIQP (core API: enable_grad + solver.backward(grad_x) -> grad_data.c)
# ======================================================================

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


# ======================================================================
# qpax (JAX, jax.vjp on solve_qp_primal; relaxed-KKT smoothed gradient)
# ======================================================================

class QpaxDiffSolver(BatchedDiffQPSolver):
    """qpax batched solver with reverse-mode gradient w.r.t. c (GPU, JAX).

    Two-sided bounds are reformulated into one-sided ``G x <= h`` exactly as
    the forward qpax wrapper does. Because this benchmark's polytopes always
    carry finite box bounds and no equalities, every stacked row is finite, so
    no inert-row padding is needed.

    forward() runs ``jax.vjp`` over the jitted primal solve, returning x and
    saving the linearization residuals; backward() applies the transpose VJP
    only, so its timing isolates the reverse pass (see module docstring).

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


# Registry consumed by the benchmark driver. Each base solver appears with and
# without gradient smoothing so the backward-time plot can pair them.
DIFF_SOLVER_CLASSES = {
    "cupiqp-dense":         CupiqpDenseDiffSolver,
    "cupiqp-dense-smooth":  CupiqpDenseSmoothDiffSolver,
    "cupiqp-sparse":        CupiqpSparseDiffSolver,
    "cupiqp-sparse-smooth": CupiqpSparseSmoothDiffSolver,
    "qpax":                 QpaxDiffSolver,
    "qpax-smooth":          QpaxSmoothDiffSolver,
}
