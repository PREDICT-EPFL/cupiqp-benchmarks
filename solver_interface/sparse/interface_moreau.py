"""Moreau solver interface (GPU, natively batched).

The wrapper drives Moreau through ``moreau.CompiledSolver`` (batch size in the settings, sparsity patterns at
construction, matrix values in ``setup()``, ``q`` and ``b`` in ``solve()``), which takes host arrays: the copies of
``q`` and ``b`` to the GPU and of the solution back are part of its timed ``solve()``. This is the faster of Moreau's two
frontends even so: the torch frontend (``frontend = "torch"``, device tensors, no copies) was 15-46 % slower on the
IK and WBC problems. The KKT backend is pinned to cuDSS on the GPU with auto-tuning off.

The QP is converted to conic form

    min 0.5 x^T P x + q^T x   s.t.   A_cone x + s = b_cone,  s in K

with K = {0}^p x R+^k and the row stack [A; G; -G; I; -I] (blocks that are
absent are skipped). Infinite bounds have no row. For a dense ``QPDataHost`` the
``P`` and ``A`` / ``G`` blocks use a dense sparsity pattern; for a
``SparseQPDataHost`` the given sparse patterns are used as they are. The bounds
always use an identity pattern.
"""

import numpy as np
import torch
import nvtx
from cuda.pathfinder import load_nvidia_dynamic_lib

from ..base import (QPSolverInterface, QPDataHost, SparseQPDataHost, QPResult, SOLVER_COLORS,
                    _MOREAU_AVAILABLE, csr_with_mask)

load_nvidia_dynamic_lib("cudss")   # Moreau's CUDA extension does not find the cuDSS of the pip wheel by itself


def _bound_block(x_b, sign, n):
    """Rows ``sign * I[cols]`` and rhs ``sign * x_b[:, cols]`` for the finite bounds.

    The set of finite columns must be the same for every problem of the batch.
    """
    finite = np.isfinite(x_b)
    assert (finite == finite[0]).all(), "bound pattern must be shared across the batch"
    cols = np.nonzero(finite[0])[0]
    rows = np.zeros((x_b.shape[0], len(cols), n))
    rows[:, np.arange(len(cols)), cols] = sign
    return rows, sign * x_b[:, cols], np.eye(n, dtype=bool)[cols]


def _conic_rows(data: QPDataHost):
    """Return ``(A_cone (B, k, n), mask (k, n), b_cone (B, k), num_zero)``."""
    n = data.n
    blocks, rhs, masks = [], [], []
    if data.A is not None:
        blocks.append(data.A); rhs.append(data.b); masks.append(np.ones((data.p, n), bool))
    if data.G is not None:
        if data.h_u is not None:
            blocks.append(data.G); rhs.append(data.h_u); masks.append(np.ones((data.m, n), bool))
        if data.h_l is not None:
            blocks.append(-data.G); rhs.append(-data.h_l); masks.append(np.ones((data.m, n), bool))
    for bound, sign in ((data.x_u, 1.0), (data.x_l, -1.0)):
        if bound is not None:
            r, v, mk = _bound_block(bound, sign, n)
            if r.shape[1]:
                blocks.append(r); rhs.append(v); masks.append(mk)
    return (np.concatenate(blocks, axis=1), np.concatenate(masks, axis=0),
            np.concatenate(rhs, axis=1), data.p)


def _conic_csr_sparse(data: SparseQPDataHost):
    """Conic form ``[A; G; -G; I; -I]`` of a ``SparseQPDataHost`` as shared-pattern CSR.

    The rows ``A x = b`` form the zero cone; ``G x <= h_u``, ``-G x <= -h_l`` (each
    only if that bound is given, and finite) and the finite bounds form the
    nonnegative cone. Returns ``(A_ptr, A_idx, A_val (B, nnz), b_cone (B, k),
    num_zero)``. Rows are stacked in CSR order, so the value blocks are
    concatenated along the nnz axis.
    """
    B, n = data.B, data.n
    ptrs, idxs, vals, rhs = [data.A.indptr], [data.A.indices], [data.A_values], [data.b]
    nnz = data.A.nnz
    if data.G is not None:
        for bound, sign in ((data.h_u, 1.0), (data.h_l, -1.0)):
            if bound is None:
                continue
            assert np.isfinite(bound).all(), "infinite G bounds are not supported; drop the row instead"
            ptrs.append(nnz + data.G.indptr[1:])
            idxs.append(data.G.indices)
            vals.append(sign * data.G_values)
            rhs.append(sign * bound)
            nnz += data.G.nnz
    for bound, sign in ((data.x_u, 1.0), (data.x_l, -1.0)):
        finite = np.isfinite(bound)
        assert (finite == finite[0]).all(), "bound pattern must be shared across the batch"
        cols = np.nonzero(finite[0])[0]
        if len(cols):
            ptrs.append(nnz + 1 + np.arange(len(cols)))
            idxs.append(cols)
            vals.append(np.full((B, len(cols)), sign))
            rhs.append(sign * bound[:, cols])
            nnz += len(cols)
    return (np.concatenate(ptrs).astype(np.int32), np.concatenate(idxs).astype(np.int32),
            np.concatenate(vals, axis=1), np.concatenate(rhs, axis=1), data.p)


class MoreauCudssSolver(QPSolverInterface):
    """Moreau interior-point solver with the cuDSS backend on the GPU."""

    direct_solve_method = "cudss"
    cudss_ir_steps = 0                       # cuDSS refinement steps; None keeps Moreau's default
    frontend = "compiled"                    # "compiled": moreau.CompiledSolver (host arrays); "torch": moreau.torch.Solver
    device = "cuda"                          # "auto" lets Moreau choose between its CPU and GPU backends

    def __init__(self, *args, separate_rel_tol: bool = False, **kwargs):
        """``separate_rel_tol``: Moreau's relative tolerances (``tol_gap_rel``, ``tol_infeas_rel``) get ``tol_rel``;
        otherwise all six tolerances get ``tol_abs`` (the behaviour the other benchmarks rely on)."""
        super().__init__(*args, **kwargs)
        self.separate_rel_tol = separate_rel_tol
    auto_tune = False                        # True: the first solve() benchmarks the candidates and keeps the fastest

    @property
    def name(self) -> str:
        return "moreau"

    def _torch_dtype(self):
        return torch.float32 if self.dtype == "float32" else torch.float64

    def _prepare_data(self, data: QPDataHost) -> None:
        if not _MOREAU_AVAILABLE:
            raise ImportError("moreau is required for MoreauCudssSolver")
        self._data = data
        dt = self._torch_dtype()
        if isinstance(data, SparseQPDataHost):
            P_ptr, P_idx = data.P.indptr.astype(np.int32), data.P.indices.astype(np.int32)
            P_val = data.P_values
            A_ptr, A_idx, A_val, b_cone, self._num_zero = _conic_csr_sparse(data)
            self._m_cone = b_cone.shape[1]
        else:
            A_cone, mask, b_cone, self._num_zero = _conic_rows(data)
            P_ptr, P_idx, P_val = csr_with_mask(data.P, np.ones((data.n, data.n), bool))
            A_ptr, A_idx, A_val = csr_with_mask(A_cone, mask)
            self._m_cone = A_cone.shape[1]
        self._num_nonneg = self._m_cone - self._num_zero
        self._patterns = (P_ptr, P_idx, A_ptr, A_idx)

        if self.frontend == "torch":
            dev = "cuda"
            self._P_vals = torch.tensor(P_val, dtype=dt, device=dev)
            self._A_vals = torch.tensor(A_val, dtype=dt, device=dev)
            self._q = torch.tensor(data.c, dtype=dt, device=dev)
            self._b = torch.tensor(b_cone, dtype=dt, device=dev)
        else:
            host = lambda a: np.ascontiguousarray(a, dtype=np.float64)
            self._P_np, self._A_np, self._q_np, self._b_np = host(P_val), host(A_val), host(data.c), host(b_cone)

    def _new_solver(self, batch_size: int):
        import moreau
        from moreau.torch import Solver

        P_ptr, P_idx, A_ptr, A_idx = self._patterns
        tol = self.tol_abs
        rel = self.tol_rel if self.separate_rel_tol else tol
        extra = {} if self.cudss_ir_steps is None else dict(cudss_ir_steps=self.cudss_ir_steps)
        ipm = moreau.IPMSettings(
            direct_solve_method=self.direct_solve_method,
            tol_gap_abs=tol, tol_gap_rel=rel, tol_feas=tol,
            tol_infeas_abs=tol, tol_infeas_rel=rel, tol_ktratio=tol,
            **extra,
        )
        settings = moreau.Settings(
            solver="ipm", batch_size=batch_size, auto_tune=self.auto_tune, device=self.device,
            max_iter=self.max_iter, enable_grad=False, ipm_settings=ipm,
        )
        cones = moreau.Cones(num_zero_cones=self._num_zero, num_nonneg_cones=self._num_nonneg)
        if self.frontend == "compiled":
            return moreau.CompiledSolver(
                n=self._data.n, m=self._m_cone,
                P_row_offsets=P_ptr, P_col_indices=P_idx, A_row_offsets=A_ptr, A_col_indices=A_idx,
                cones=cones, settings=settings)
        as_i32 = lambda a: torch.tensor(a, dtype=torch.int32)
        return Solver(
            n=self._data.n, m=self._m_cone,
            P_row_offsets=as_i32(P_ptr), P_col_indices=as_i32(P_idx),
            A_row_offsets=as_i32(A_ptr), A_col_indices=as_i32(A_idx),
            cones=cones, settings=settings,
        )

    @nvtx.annotate("moreau::setup", color=SOLVER_COLORS["moreau"])
    def setup(self) -> None:
        self._solver = self._new_solver(self._data.B)
        if self.frontend == "compiled":
            self._solver.setup(self._P_np, self._A_np)

    @nvtx.annotate("moreau::solve", color=SOLVER_COLORS["moreau"])
    def solve(self) -> None:
        if self.frontend == "compiled":
            self._last_sol = self._solver.solve(self._q_np, self._b_np)           # synchronous: returns host arrays
            return
        with torch.no_grad():
            self._last_sol = self._solver.solve(self._P_vals, self._A_vals, self._q, self._b)
        torch.cuda.synchronize()

    def solved_count(self):
        import moreau
        return int(sum(st == moreau.SolverStatus.Solved for st in self._solver.info.status))

    def _collect_result(self) -> QPResult:
        import moreau
        B, n = self._data.B, self._data.n
        status = list(self._solver.info.status)
        iters = np.atleast_1d(np.asarray(self._solver.info.iterations))
        n_solved = sum(st == moreau.SolverStatus.Solved for st in status)
        x = np.asarray(self._last_sol.x if self.frontend == "compiled" else self._last_sol.x.cpu().numpy())
        tuned = getattr(self._solver, "tune_result", None)
        info = f"tuned to {tuned.device}/{tuned.method}" if tuned is not None else ""
        return QPResult(solver_name=self.name, x=x.reshape(B, n), info=info,
                        total_time_ms=0.0, total_times_all=np.empty(0), n_solved=int(n_solved),
                        total=B, n_iter_max=int(iters.max()), iters=iters.copy(), tol_used=self.tol_abs)


class MoreauAutoSolver(MoreauCudssSolver):
    """Moreau in its automatic mode: ``device="auto"``, ``direct_solve_method="auto"`` and ``auto_tune=True``.

    The first ``solve()`` (the warm-up of the benchmark) tries the available device / KKT-method combinations and
    keeps the fastest one; ``result.info`` names the choice. On these problems that is Moreau's CPU backend
    (``qdldl`` or ``faer``), which runs on all cores of the CPU, not the GPU. The cuDSS refinement steps are
    left at Moreau's default.
    """

    direct_solve_method = "auto"
    cudss_ir_steps = None
    device = "auto"
    auto_tune = True

    @property
    def name(self) -> str:
        return "moreau-auto"
