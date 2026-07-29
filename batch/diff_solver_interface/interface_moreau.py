"""Moreau differentiable batched conic solver interface (torch frontend).

The QP is converted to moreau's conic form exactly as in the forward wrapper
(``batched_solver_interface.interface_moreau``), whose conic-stack builders are
reused here: rows ``[A_eq; G; -G; I; -I]`` with a zero cone for the equalities
and a nonneg cone for the rest.

Differentiation. moreau's torch frontend always enables gradients: the solve
caches the KKT/active-set state, and ``solver.backward(dx)`` solves the adjoint
system by implicit differentiation of the optimality conditions, returning
``(dP_values, dq, dA_values, db)``. Since the conic linear cost ``q`` IS the QP
cost ``c``, ``dq`` is the grad_c this benchmark measures.

TIMING CAVEAT -- full data backward. moreau exposes no ``dq``-only entry
point (verified against the installed API down to the raw impl): every
``backward(dx)`` call also assembles ``dP_values``, ``dA_values``, and ``db``,
and this wrapper simply discards them. For these projection QPs the conic
``A`` holds the stacked inequality matrix, so the discarded ``dA_values``
assembly can dominate at large ``B``. The backward column for moreau is
therefore "full data backward, reporting dq" -- more work than cuPIQP's
grad_c-only adjoint solve -- and must not be read as a like-for-like grad_c
implementation comparison.

Two variants, selected via ``IPMSettings.diff_method``: ``moreau`` uses
``'exact'`` (implicit differentiation of the exact optimality conditions, like
cuPIQP's default backward), ``moreau-smooth`` uses ``'smoothed'`` -- a
barrier-based smoothing ``h_i = z_i^2 / (z_i^2 + mu)`` that keeps the gradient
smooth across active-set changes. The smoothing strength is the shared
``_GRADIENT_SMOOTHING_MU`` knob, but NOTE that moreau's barrier formula is a
different relaxation than cuPIQP's relaxed-KKT re-solve / qpax's
``target_kappa``, so ``moreau-smooth`` is expected to deviate from
``cupiqp-dense-smooth`` even at the same nominal ``mu`` -- its grad error
column is indicative, not a matched-relaxation consistency check.

Like the forward wrapper, the value tensors (and the upstream cotangent) are
handed to moreau on-device and relocated once to the auto-tuner's winning
device after the first (warm-up, untimed) solve, so the timed forward and
backward passes pay no host<->device transfer. moreau's backward requires
float64 data, so this wrapper is float64-only.
"""

import numpy as np
import torch
import nvtx

from typedef import (
    SparseBatchedQPDataHost,
    DenseBatchedQPDataHost,
)
from batched_solver_interface.interface_moreau import (
    _build_batched_cone_A_batch,
    _build_batched_cone_A_batch_from_sparse,
    _iterations_as_numpy,
)
from .base import (
    BatchedDiffQPSolver,
    _GRADIENT_SMOOTHING_MU,
    _MOREAU_AVAILABLE,
    SOLVER_COLORS,
)

# Dense (B, m, n) -> shared-pattern UniformBatchedCsrMatrixHost (same binding
# as the forward wrapper).
_extract_sparse_batch = DenseBatchedQPDataHost._extract_sparse_batch


class MoreauDiffSolver(BatchedDiffQPSolver):
    """moreau batched solver with reverse-mode gradient w.r.t. c (GPU, torch).

    forward() runs the conic solve (which caches the state the adjoint solve
    consumes); backward() calls ``solver.backward(dx)`` -- the implicit-
    differentiation adjoint solve alone -- and keeps the ``dq`` output as
    grad_c. This matches the cuPIQP split: the backward column times the
    reverse pass only, not a fused forward+backward.

    Subclasses set ``_DIFF_METHOD``: 'exact' differentiates the exact
    optimality conditions; 'smoothed' applies moreau's barrier-based gradient
    smoothing (see the module docstring).
    """

    _DIFF_METHOD: str = "exact"

    # First-choice placement of the value tensors, before the auto-tuner has
    # picked a device; updated by _follow_tuned_device() after the first solve.
    _target_device = "cuda"

    @property
    def name(self) -> str:
        return "moreau"

    def _prepare_data(self, data, grad_x: np.ndarray) -> None:
        if not _MOREAU_AVAILABLE:
            raise ImportError("moreau is required for MoreauDiffSolver")
        if self.dtype != "float64":
            raise ValueError("moreau's backward pass supports float64 only")

        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        native_dtype = torch.float64
        target = self._target_device

        # Conic bounds; row blocks [A_eq; G (upper); -G (lower); I; -I], the
        # same stack the forward wrapper builds.
        b_parts_np = []
        num_zero = 0
        num_nonneg = 0

        if p > 0:
            b_parts_np.append(data.b)  # (B, p)
            num_zero = p

        if data.G is not None and data.h_u is not None:
            b_parts_np.append(data.h_u)
            num_nonneg += m
        if data.G is not None and data.h_l is not None:
            b_parts_np.append(-data.h_l)
            num_nonneg += m
        if data.x_u is not None:
            b_parts_np.append(data.x_u)
            num_nonneg += n
        if data.x_l is not None:
            b_parts_np.append(-data.x_l)
            num_nonneg += n

        # Shared pattern + per-problem values; sparse input is consumed
        # directly, dense input goes through the union-pattern extraction.
        if isinstance(data, SparseBatchedQPDataHost):
            P_batch = data.P
            A_batch = _build_batched_cone_A_batch_from_sparse(data)
        else:
            P_batch = _extract_sparse_batch(data.P)
            A_batch = _build_batched_cone_A_batch(data)
        self._P_sp = P_batch.pattern
        self._A_sp = A_batch.pattern
        self._num_zero = num_zero
        self._num_nonneg = num_nonneg

        self._P_vals = torch.tensor(np.ascontiguousarray(P_batch.values),
                                    dtype=native_dtype, device=target)
        self._A_vals = torch.tensor(np.ascontiguousarray(A_batch.values),
                                    dtype=native_dtype, device=target)
        self._q = torch.tensor(data.c, dtype=native_dtype, device=target)
        if b_parts_np:
            self._b = torch.tensor(np.concatenate(b_parts_np, axis=1),
                                   dtype=native_dtype, device=target)
        else:
            self._b = torch.zeros(B, 0, dtype=native_dtype, device=target)

        # Upstream cotangent dL/dx, fed to solver.backward(dx); follows the
        # tuned device with the value tensors (moreau requires dx to live on
        # the solver's device).
        self._dx = torch.tensor(np.ascontiguousarray(grad_x),
                                dtype=native_dtype, device=target)

    @nvtx.annotate("moreau::setup", color=SOLVER_COLORS["moreau"])
    def setup(self) -> None:
        import moreau
        from moreau.torch import Solver as MoreauTorchSolver
        B = int(self._P_vals.shape[0])
        n = int(self._P_sp.shape[1])

        cones = moreau.Cones(num_zero_cones=self._num_zero,
                             num_nonneg_cones=self._num_nonneg)

        # diff_method picks the exact vs barrier-smoothed backward; the
        # smoothing mu is the shared global knob (ignored by 'exact').
        ipm_settings = moreau.IPMSettings(
            direct_solve_method="cudss",
            tol_feas=self.tol_abs,
            cudss_ir_steps=0,
            diff_method=self._DIFF_METHOD,
            diff_smoothing_mu=_GRADIENT_SMOOTHING_MU,
        )
        # The torch frontend force-enables gradients and pre-allocates the
        # backward workspace itself (setup_grad), so enable_grad=True here is
        # descriptive rather than load-bearing.
        settings = moreau.Settings(
            solver='ipm',
            batch_size=B,
            auto_tune=True,
            max_iter=self.max_iter,
            enable_grad=True,
            ipm_settings=ipm_settings,
            device="cuda",
        )

        self._solver = MoreauTorchSolver(
            n=n, m=self._A_sp.shape[0],
            P_row_offsets=torch.tensor(self._P_sp.indptr, dtype=torch.int32),
            P_col_indices=torch.tensor(self._P_sp.indices, dtype=torch.int32),
            A_row_offsets=torch.tensor(self._A_sp.indptr, dtype=torch.int32),
            A_col_indices=torch.tensor(self._A_sp.indices, dtype=torch.int32),
            cones=cones,
            settings=settings,
        )

    def _follow_tuned_device(self) -> None:
        """Move the value tensors (and cotangent) to the tuner's winning device.

        Runs at the end of every forward(): after the FIRST (warm-up, untimed)
        solve the tuner has locked a device, and if it is not where the tensors
        live they are relocated once -- every later call is a no-op -- so the
        timed passes run with device-resident inputs.
        """
        dev = torch.device(str(self._solver.device))
        if self._P_vals.device.type != dev.type:
            self._target_device = str(dev)
            self._P_vals = self._P_vals.to(dev)
            self._A_vals = self._A_vals.to(dev)
            self._q = self._q.to(dev)
            self._b = self._b.to(dev)
            self._dx = self._dx.to(dev)

    @nvtx.annotate("moreau::forward", color=SOLVER_COLORS["moreau"])
    def forward(self) -> None:
        # The explicit backward() below reads the impl's cached solve state,
        # not a torch autograd graph, so the solve runs under no_grad.
        with torch.no_grad():
            self._last_sol = self._solver.solve(self._P_vals, self._A_vals,
                                                self._q, self._b)
        torch.cuda.synchronize()
        self._follow_tuned_device()

    @nvtx.annotate("moreau::backward", color=SOLVER_COLORS["moreau"])
    def backward(self) -> None:
        # Implicit-differentiation adjoint solve; returns
        # (dP_values, dq, dA_values, db) and dq == grad_c since q is the QP
        # cost c. D2H conversion happens in _collect_result (untimed).
        _, dq, _, _ = self._solver.backward(self._dx)
        torch.cuda.synchronize()
        self._grad_c_t = dq

    def _collect_result(self):
        import moreau
        optimal_statuses = {
            moreau.SolverStatus.Solved,
            moreau.SolverStatus.AlmostSolved,
        }
        status = list(self._solver.info.status)
        n_optimal = sum(1 for s in status if s in optimal_statuses)
        iters = _iterations_as_numpy(self._solver.info.iterations)
        x = self._last_sol.x.cpu().numpy()
        grad_c = self._grad_c_t.cpu().numpy()
        return x, grad_c, n_optimal, int(np.max(iters))


class MoreauSmoothDiffSolver(MoreauDiffSolver):
    """moreau with barrier-smoothed implicit differentiation.

    ``diff_method='smoothed'`` replaces the exact derivative with moreau's
    barrier smoothing ``h_i = z_i^2 / (z_i^2 + mu)``, ``mu`` being the shared
    ``_GRADIENT_SMOOTHING_MU``. This is a DIFFERENT relaxation than cuPIQP's
    relaxed-KKT smoothing / qpax's ``target_kappa``, so its gradient is
    expected to deviate from ``cupiqp-dense-smooth`` even at the same nominal
    smoothing strength (see the module docstring).
    """

    _DIFF_METHOD = "smoothed"

    @property
    def name(self) -> str:
        return "moreau-smooth"

    @nvtx.annotate("moreau-smooth::setup", color=SOLVER_COLORS["moreau"])
    def setup(self) -> None:
        super().setup()

    @nvtx.annotate("moreau-smooth::forward", color=SOLVER_COLORS["moreau"])
    def forward(self) -> None:
        super().forward()

    @nvtx.annotate("moreau-smooth::backward", color=SOLVER_COLORS["moreau"])
    def backward(self) -> None:
        super().backward()
