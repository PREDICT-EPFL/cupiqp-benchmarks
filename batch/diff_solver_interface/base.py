"""Shared core of the differentiable batched QP solver interfaces.

Companion to ``batch/batched_solver_interface`` (which only times the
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
from dataclasses import dataclass
import sys
import time
from pathlib import Path

import numpy as np

# batch/ for typedef / utils / batched_solver_interface, repo root so the
# latter can resolve its own ``batch.*`` imports.
_batched_dir = str(Path(__file__).resolve().parent.parent)   # batch/
_repo_root = str(Path(__file__).resolve().parent.parent.parent)
for _p in (_repo_root, _batched_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from typedef import DenseBatchedQPDataHost  # noqa: E402
from batched_solver_interface import (  # noqa: E402
    _CUPIQP_AVAILABLE,
    _QPAX_AVAILABLE,
    _MOREAU_AVAILABLE,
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
    # STANDALONE forward: repeated forward() calls with no backward() in
    # between -- the clean primal-solve time, uncontaminated by any state a
    # previous backward pass may leave on the solver instance.
    forward_time_ms: float              # median over repeats
    forward_times_all: np.ndarray       # (n_repeats,)
    # TRAINING-PATTERN forward: each forward() timed inside the interleaved
    # forward(); backward() loop, i.e. following a prior backward on the same
    # solver instance. A gap vs the standalone number flags backward state
    # leaking into the next solve (a benchmark artifact for stateful solvers).
    forward_after_backward_ms: float    # median over repeats
    forward_after_backward_all: np.ndarray  # (n_repeats,)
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
        forward+backward is excluded. Then two timing phases run:

        1. STANDALONE forward: ``n_repeats`` forward() calls with no backward
           in between. This is the clean primal-solve time -- a backward pass
           can mutate solver-internal state (workspace, caches), so a forward
           timed right after a backward is not a pure forward measurement.
        2. Training pattern: ``n_repeats`` iterations of forward(); backward().
           The forward samples here give ``forward_after_backward_*`` (how the
           solve behaves inside a training loop); the backward samples give
           the backward time, each following a fresh forward so the reverse
           pass reuses valid state.

        Medians are reported; the full per-repeat samples are kept on the
        result so outliers stay visible downstream.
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

            # Phase 1: standalone forward (no interleaved backward).
            fwd_times = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                self.forward()
                t1 = time.perf_counter()
                fwd_times.append((t1 - t0) * 1000.0)

            # Untimed backward so every timed forward in phase 2 follows a
            # backward, making the "training pattern" label exact from the
            # first sample. (Phase 1's last forward left valid state for it.)
            self.backward()

            # Phase 2: interleaved forward(); backward() -- the training loop.
            fwd_ab_times, bwd_times = [], []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                self.forward()
                t1 = time.perf_counter()
                fwd_ab_times.append((t1 - t0) * 1000.0)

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
            forward_after_backward_ms=float(np.median(fwd_ab_times)),
            forward_after_backward_all=np.asarray(fwd_ab_times, dtype=float),
            backward_time_ms=float(np.median(bwd_times)),
            backward_times_all=np.asarray(bwd_times, dtype=float),
            n_optimal=int(n_optimal),
            total=int(data.B),
            solver_name=self.name,
            n_iter_max=int(n_iter_max),
        )
