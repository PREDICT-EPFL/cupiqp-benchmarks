"""
Unified batched QP solver interface for benchmarking.

All solvers accept the same QP formulation:

    min  0.5 x^T P x + c^T x
    s.t. A x = b
         h_l <= G x <= h_u
         x_l <= x <= x_u

Data shapes:
    P:   (B, n, n)
    c:   (B, n)
    A:   (B, p, n) or None
    b:   (B, p)    or None
    G:   (B, m, n) or None
    h_l: (B, m)    or None
    h_u: (B, m)    or None
    x_l: (B, n)    or None
    x_u: (B, n)    or None
"""

from abc import ABC, abstractmethod
from typing import Union
from functools import partial
import importlib.util as _importlib_util
import os
import time
import nvtx
import numpy as np
import scipy.sparse as sp
import cupy as cp
from cupyx.scipy.sparse import csr_matrix as gpu_csr_matrix
import torch
import jax
import jax.numpy as jnp

from typedef import (
    SparseBatchedQPDataHost,
    DenseBatchedQPDataHost,
    UniformBatchedCsrMatrixHost,
    BatchedQPData,
    BatchedQPResult,
)
from utils import ensure_jax_float64
from batch.kkt_residuals import kkt_residuals_from_result

# Dense (B, m, n) -> shared-pattern UniformBatchedCsrMatrixHost. Defined on the
# data class; bound here for the conic / sparse builders the moreau wrappers use.
_extract_sparse_batch = DenseBatchedQPDataHost._extract_sparse_batch


# ---------------------------------------------------------------------------
# Optional solver availability
# ---------------------------------------------------------------------------
# CuPy, Torch and JAX are required dependencies (imported above). The optional
# solver-wrapper packages are probed with ``importlib.util.find_spec``, which
# locates a package without importing it -- so probing pulls in no solver
# machinery and, in particular, does not let moreau flip JAX x64 on at import.
# Each wrapper is imported on demand inside the solver method that uses it.
_CUPIQP_AVAILABLE     = _importlib_util.find_spec("cupiqp") is not None
_QPAX_AVAILABLE       = _importlib_util.find_spec("qpax") is not None
_QPTH_AVAILABLE       = _importlib_util.find_spec("qpth") is not None
_PIQP_AVAILABLE       = _importlib_util.find_spec("piqp") is not None
_MOREAU_AVAILABLE     = _importlib_util.find_spec("moreau") is not None
_MOREAU_JAX_AVAILABLE = _importlib_util.find_spec("moreau") is not None
_JAXOPT_AVAILABLE     = _importlib_util.find_spec("jaxopt") is not None



SOLVER_COLORS = {
    "cupiqp":              "blue",
    "qpax":                "green",
    "qpth":                "red",
    "moreau-torch":        "yellow",
    "moreau-jax":          "purple",
    "jaxopt":              "magenta",
    "cuclarabel":          "red",
}


class BatchedQPSolver(ABC):
    """Base class for batched QP solvers.

    Lifecycle:
        _prepare_data(data)  --  numpy → native conversion (NOT timed).
        setup()              --  solver-specific init (allocate, JIT, factor pre-conditions).
        solve()              --  the actual solve.

    Splitting ``_prepare_data`` from ``setup`` makes timing fair: every solver
    sees the input as numpy ``BatchedQPData``, but the cost of converting
    to its native representation (cupy / jax / torch / scipy.sparse) is
    counted as a one-off, not part of per-solve setup.
    """

    def __init__(self, tol_abs: float = 1e-6, max_iter: int = 300,
                 dtype: str = "float64"):
        if dtype not in ("float32", "float64"):
            raise ValueError(
                f"Unsupported solver dtype {dtype!r}; expected float32 or float64."
            )
        self.tol_abs = tol_abs
        self.max_iter = max_iter
        self.dtype = dtype

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def _prepare_data(self, data: BatchedQPData) -> None:
        """Convert numpy ``BatchedQPData`` to native arrays, store on ``self``.

        Called once before timing begins. Must populate whatever ``self.*``
        attributes ``setup()`` and ``solve()`` need.
        """
        ...

    @abstractmethod
    def setup(self) -> None:
        """Solver-specific setup using the prepared data already on ``self``."""
        ...

    @abstractmethod
    def solve(self) -> None:
        """Run the solver kernels and end with a stream sync.

        Must NOT pull data to host or build a result object — those go in
        ``_collect_result()`` so they don't inflate the timing.
        """
        ...

    @abstractmethod
    def _collect_result(self) -> BatchedQPResult:
        """Pull the solution to host side and build the ``BatchedQPResult``.

        Called once after the timing loop. May freely D2H whatever it needs
        (primal x, status array, iter counter, etc.).
        """
        ...

    def teardown(self) -> None:
        """Release any resources allocated in ``setup()`` (worker processes,
        shared memory, etc.). Default is a no-op; ``benchmark()`` always calls
        it in a ``finally`` so a solver that spawns helpers cleans up even when
        a solve raises. Must be safe to call when ``setup()`` never ran or has
        already been torn down.
        """
        ...

    def benchmark(self, data: DenseBatchedQPDataHost, n_repeats: int = 5,
                  kkt_tol: float = 1e-4) -> BatchedQPResult:
        """Time setup once and solve over n_repeats, return median.

        ``_prepare_data`` runs once before timing. ``setup()`` runs once
        (timed — includes any first-call JIT / symbolic-analysis cost).
        The first solve is a warm-up and excluded; the remaining
        ``n_repeats`` solves are timed. ``_collect_result`` runs once at
        the end, outside the timed window.

        After the timed window, an independent KKT check (``batch/kkt.py``)
        measures the four optimality residuals from the returned primal/dual
        solution and stores them on the result. ``n_optimal`` is then the
        number of problems whose residuals are all at or below ``kkt_tol``,
        replacing the solver's self-reported optimality count so the count is
        the same yardstick for every solver. Pass ``kkt_tol=None`` to skip the
        check and keep the solver's own count. (A solver that does not report
        duals is checked on primal feasibility only.)
        """
        self._prepare_data(data)

        try:
            t0 = time.perf_counter()
            self.setup()
            t1 = time.perf_counter()
            setup_time_ms = (t1 - t0) * 1000

            # Warm-up solve
            self.solve()

            solve_times = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                self.solve()
                t1 = time.perf_counter()
                solve_times.append((t1 - t0) * 1000)

            result = self._collect_result()
        finally:
            self.teardown()

        result.setup_time_ms = setup_time_ms
        result.solve_time_ms = float(np.median(solve_times))
        result.solve_times_all = np.asarray(solve_times, dtype=float)

        if kkt_tol is not None:
            kkt_res = kkt_residuals_from_result(data, result)
            result.primal_residual = kkt_res.primal_residual
            result.dual_residual = kkt_res.dual_residual
            result.compl_residual = kkt_res.complementarity_residual
            result.duality_gap = kkt_res.duality_gap

            worst = np.nanmax(np.stack([
                kkt_res.primal_residual, kkt_res.dual_residual,
                kkt_res.complementarity_residual, kkt_res.duality_gap], axis=0), axis=0)
            valid = worst <= kkt_tol
            result.n_optimal = int(valid.sum())
            result.index_nonoptimal = np.flatnonzero(~valid)
        return result


# ======================================================================
# cuPIQP
# ======================================================================

class CupiqpBatchedSolverBase(BatchedQPSolver):
    """Base class for cuPIQP batched solvers."""

    @abstractmethod
    def _to_native(self, data: BatchedQPData) -> dict:
        """Convert BatchedQPData to kwargs for SolverBase.setup().

        Returns a dict with keys: P, c, and optionally A, b, G, h_l, h_u, x_l, x_u.
        """
        ...

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _CUPIQP_AVAILABLE:
            raise ImportError("cupiqp is required for CupiqpBatchedSolver")
        self._data = data
        self._setup_kwargs = self._to_native(data)

    @nvtx.annotate("cupiqp::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        ...

    @nvtx.annotate("cupiqp::solve", color=SOLVER_COLORS["cupiqp"])
    def solve(self) -> None:
        self._solver.solve()
        cp.cuda.Device(0).synchronize()

    def _collect_result(self) -> BatchedQPResult:
        from cupiqp import Status as CupiqpStatus
        optimal_statuses = {CupiqpStatus.CUPIQP_SOLVED.value}
        terminal_statuses = {
            *optimal_statuses,
            CupiqpStatus.CUPIQP_PRIMAL_INFEASIBLE.value,
            CupiqpStatus.CUPIQP_DUAL_INFEASIBLE.value,
        }
        status_np = cp.asnumpy(self._solver.result.info._status_value)
        idx_nonoptimal = [i for i, s in enumerate(status_np) if s not in optimal_statuses]
        idx_unterminated = [i for i, s in enumerate(status_np) if s not in terminal_statuses]

        d = self._data
        r = self._solver.result
        has_gu = d.G is not None and d.h_u is not None
        has_gl = d.G is not None and d.h_l is not None

        # cuPIQP returns each per-side dual / slack at the full constraint
        # length (m for G rows, n for the box), carrying 0 on infinite-bound
        # rows, so they already line up with G / the box and the KKT check --
        # no scatter back from a compressed layout is needed.
        return BatchedQPResult(
            x=cp.asnumpy(r.x),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],  # filled by benchmark()
            n_optimal=len(status_np) - len(idx_nonoptimal),
            n_terminated=len(status_np) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal,
            index_unterminated=idx_unterminated,
            n_iter_max=int(r.info.iter.max()),
            y=cp.asnumpy(r.y) if d.p > 0 else None,
            z_u=cp.asnumpy(r.z_u) if has_gu else None,
            z_l=cp.asnumpy(r.z_l) if has_gl else None,
            z_xu=cp.asnumpy(r.z_bu) if d.x_u is not None else None,
            z_xl=cp.asnumpy(r.z_bl) if d.x_l is not None else None,
            s_u=cp.asnumpy(r.s_u) if has_gu else None,
            s_l=cp.asnumpy(r.s_l) if has_gl else None,
            s_xu=cp.asnumpy(r.s_bu) if d.x_u is not None else None,
            s_xl=cp.asnumpy(r.s_bl) if d.x_l is not None else None,
        )


class CupiqpDenseBatchedSolver(CupiqpBatchedSolverBase):
    """cuPIQP dense solver."""

    @property
    def name(self) -> str:
        return "cupiqp-dense"
    
    def setup(self) -> None:
        import cupiqp
        self._solver = cupiqp.DenseSolver(dtype=self.dtype)
        self._solver.settings.max_iter = self.max_iter
        self._solver.settings.eps_abs = self.tol_abs
        self._solver.settings.eps_rel = 1e-12   # TODO: to be tuned
        self._solver.settings.verbose = False
        self._solver.setup(**self._setup_kwargs)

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


class CupiqpSparseBatchedSolver(CupiqpBatchedSolverBase):
    """cuPIQP sparse solver."""

    @property
    def name(self) -> str:
        return "cupiqp-sparse"
    
    def setup(self) -> None:
        import cupiqp
        self._solver = cupiqp.SparseSolver(dtype=self.dtype)
        self._solver.settings.max_iter = self.max_iter
        self._solver.settings.eps_abs = self.tol_abs
        self._solver.settings.eps_rel = 1e-10   # TODO: to be tuned
        self._solver.settings.verbose = False
        self._solver.setup(**self._setup_kwargs)

    def _to_native(
        self, data: Union[DenseBatchedQPDataHost, SparseBatchedQPDataHost],
    ) -> dict:
        if isinstance(data, DenseBatchedQPDataHost):
            data = data.to_sparse()
        return dict(
            P=data.P.to_cupiqp_sparse_format(),
            c=cp.array(data.c),
            A=data.A.to_cupiqp_sparse_format() if data.A is not None else None,
            b=cp.array(data.b) if data.b is not None else None,
            G=data.G.to_cupiqp_sparse_format() if data.G is not None else None,
            h_l=cp.array(data.h_l) if data.h_l is not None else None,
            h_u=cp.array(data.h_u) if data.h_u is not None else None,
            x_l=cp.array(data.x_l) if data.x_l is not None else None,
            x_u=cp.array(data.x_u) if data.x_u is not None else None,
        )


# ======================================================================
# qpax
# ======================================================================

class QpaxBatchedSolver(BatchedQPSolver):
    """qpax batched solver (GPU, JAX)."""

    @property
    def name(self) -> str:
        return "qpax"

    def _prepare_data(self, data: DenseBatchedQPDataHost) -> None:
        if not _QPAX_AVAILABLE:
            raise ImportError("qpax is required for QpaxBatchedSolver")
        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m

        if self.dtype == "float64":
            ensure_jax_float64(True)
        jdtype = jnp.float64 if self.dtype == "float64" else jnp.float32

        self._Ps = jnp.array(data.P, dtype=jdtype)
        self._cs = jnp.array(data.c, dtype=jdtype)

        # qpax uses: Ax = b, Gx <= h (one-sided inequality)
        # Convert cuPIQP format to qpax format:
        #   equality: A, b passed directly
        #   h_l <= Gx <= h_u  ->  Gx <= h_u  AND  -Gx <= -h_l  (stack both)
        #   x_l <= x <= x_u   ->  -Ix <= -x_l AND  Ix <= x_u   (stack both)

        if p > 0:
            self._As = jnp.array(data.A, dtype=jdtype)
            self._bs = jnp.array(data.b, dtype=jdtype)
        else:
            self._As = jnp.zeros((B, 0, n), dtype=jdtype)
            self._bs = jnp.zeros((B, 0), dtype=jdtype)

        G_parts = []
        h_parts = []
        # Row layout of the stacked Gx <= h, in append order, so _collect_result
        # can split qpax's flat slack (s) / dual (z) vectors back into per-bound
        # fields. Each entry is (base, full_dim, finite_mask): base names the
        # constraint side ("u"/"l"/"xu"/"xl"), full_dim is the bound length
        # (m or n), and finite_mask is a (B, full_dim) bool marking which rows
        # carry a real (finite) bound for each batch member.
        ineq_layout = []

        # Reformulate PIQP-style two-sided bounds into one-sided Gx <= h for
        # qpax. qpax is vmapped over the batch, so every batch member must feed
        # the same number of inequality rows -- but the *pattern* of finite
        # bounds may differ across members. So rather than dropping infinite
        # rows (which would require a uniform pattern), keep all full_dim rows
        # and replace each infinite-bound row, independently per member, with
        # the trivially-satisfied constraint 0 . x <= 1. Such a row is always
        # strictly feasible (slack 1) and well-conditioned, so qpax leaves it
        # inactive and returns a ~0 multiplier there; _collect_result zeros the
        # dual / slack on those rows to honor the absent-constraint convention.
        def _append_all_rows(mat, bound, base, full_dim, sign=1.0):
            finite = np.isfinite(bound)                              # (B, full_dim)
            G_side = sign * np.array(mat, dtype=np.float64)          # (B, full_dim, n)
            h_side = sign * np.array(bound, dtype=np.float64)        # (B, full_dim)
            inf_rows = ~finite
            if np.any(inf_rows):
                G_side[inf_rows, :] = 0.0
                h_side[inf_rows] = 1.0
            ineq_layout.append((base, full_dim, finite))
            G_parts.append(jnp.array(G_side, dtype=jdtype))
            h_parts.append(jnp.array(h_side, dtype=jdtype))

        if data.G is not None and data.h_u is not None:
            _append_all_rows(data.G, data.h_u, "u", m)
        if data.G is not None and data.h_l is not None:
            _append_all_rows(data.G, data.h_l, "l", m, sign=-1.0)
        if data.x_u is not None:
            eye_b = np.broadcast_to(np.eye(n, dtype=data.x_u.dtype), (B, n, n))
            _append_all_rows(eye_b, data.x_u, "xu", n)
        if data.x_l is not None:
            eye_b = np.broadcast_to(np.eye(n, dtype=data.x_l.dtype), (B, n, n))
            _append_all_rows(eye_b, data.x_l, "xl", n, sign=-1.0)

        if G_parts:
            self._Gs = jnp.concatenate(G_parts, axis=1)
            self._hs = jnp.concatenate(h_parts, axis=1)
        else:
            self._Gs = jnp.zeros((B, 0, n), dtype=jdtype)
            self._hs = jnp.zeros((B, 0), dtype=jdtype)

        self._ineq_layout = ineq_layout

    @nvtx.annotate("qpax::setup", color=SOLVER_COLORS["qpax"])
    def setup(self) -> None:
        import qpax
        # use the explicit backend of QPAX
        solve_fn = partial(qpax.solve_qp, backend="e",
                           solver_tol=self.tol_abs, max_iter=self.max_iter)
        self._batch_solve = jax.jit(jax.vmap(solve_fn, in_axes=(0, 0, 0, 0, 0, 0)))

    @nvtx.annotate("qpax::solve", color=SOLVER_COLORS["qpax"])
    def solve(self) -> None:
        xs, ss, zs, ys, converged, pdip_iter = self._batch_solve(
            self._Ps, self._cs, self._As, self._bs, self._Gs, self._hs)
        xs.block_until_ready()
        self._last_xs        = xs
        self._last_ss        = ss
        self._last_zs        = zs
        self._last_ys        = ys
        self._last_converged = converged
        self._last_iters     = pdip_iter

    def _collect_result(self) -> BatchedQPResult:
        converged_np = np.asarray(self._last_converged)

        # qpax returns one flat slack (s) and dual (z) vector over the stacked
        # Gx <= h rows. Each side contributes a fixed full_dim block (all rows
        # kept, infinite-bound rows fed as the inert 0 . x <= 1; see
        # _prepare_data), so walk the row layout splitting off one full_dim
        # block per side. The inert rows carry a ~0 multiplier; mask them to
        # exactly 0 so the reported dual / slack honor the absent-constraint
        # convention. The lower blocks were passed as -Gx <= -h_l / -x <= -x_l,
        # whose nonneg qpax dual and slack (Gx - h_l, x - x_l) already are the
        # lower-side multiplier and margin, so no sign flip is applied.
        z_flat = np.asarray(self._last_zs)   # (B, n_ineq)
        s_flat = np.asarray(self._last_ss)   # (B, n_ineq)
        z_by_base, s_by_base = {}, {}
        col = 0
        for base, full_dim, finite in self._ineq_layout:
            z_block = z_flat[:, col:col + full_dim]
            s_block = s_flat[:, col:col + full_dim]
            col += full_dim
            z_by_base[base] = np.where(finite, z_block, 0.0)
            s_by_base[base] = np.where(finite, s_block, 0.0)
        assert col == z_flat.shape[1], (
            f"qpax dual/slack split consumed {col} of {z_flat.shape[1]} rows")

        p = self._data.p
        return BatchedQPResult(
            x=np.asarray(self._last_xs),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=int(converged_np.sum()), n_terminated=int(converged_np.sum()),
            total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=[i for i, c in enumerate(converged_np) if not c],
            index_unterminated=[i for i, c in enumerate(converged_np) if not c],
            n_iter_max=int(self._last_iters.max()),
            # Dual / slack solutions; None for any constraint side absent from
            # the input problem.
            y=np.asarray(self._last_ys) if p > 0 else None,
            z_u=z_by_base.get("u"), z_l=z_by_base.get("l"),
            z_xu=z_by_base.get("xu"), z_xl=z_by_base.get("xl"),
            s_u=s_by_base.get("u"), s_l=s_by_base.get("l"),
            s_xu=s_by_base.get("xu"), s_xl=s_by_base.get("xl"),
        )


# ======================================================================
# qpth
# ======================================================================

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


# ======================================================================
# PIQP (CPU reference solvers)
# ======================================================================

def _build_piqp_problems(data: SparseBatchedQPDataHost) -> list:
    """Pre-build the per-problem CSC blocks + contiguous vectors PIQP expects.

    ``data`` must be a ``SparseBatchedQPDataHost`` so every problem is
    materialized from the *same* shared sparsity pattern (``to_scipy_csc``).
    This is essential: PIQP's ``update`` requires each problem to have the
    structure ``setup`` was built with. Converting dense matrices to CSC
    independently would give problems with mismatched patterns (numerical
    zeros differ), which PIQP silently rejects -- returning a wrong solution.
    Callers normalize dense input with ``data.to_sparse()`` first.

    Returns a length-B list of dicts with keys P, c, A, b, G, h_l, h_u, x_l,
    x_u (absent blocks left as None). Done once, outside the timed window.
    """
    def _csc(mat, i):
        return mat.to_scipy_csc(i) if mat is not None else None

    def _vec(v, i):
        return np.ascontiguousarray(v[i], dtype=np.float64) if v is not None else None

    probs = []
    for i in range(data.B):
        probs.append(dict(
            P=_csc(data.P, i), c=_vec(data.c, i),
            A=_csc(data.A, i), b=_vec(data.b, i),
            G=_csc(data.G, i), h_l=_vec(data.h_l, i), h_u=_vec(data.h_u, i),
            x_l=_vec(data.x_l, i), x_u=_vec(data.x_u, i),
        ))
    return probs


def _piqp_native_data(data: BatchedQPData) -> SparseBatchedQPDataHost:
    """Shared-pattern sparse view of the batch (one master pattern, per-problem
    values), so all problems are structurally identical for PIQP."""
    return data.to_sparse() if isinstance(data, DenseBatchedQPDataHost) else data


def _build_piqp_dense_problems(data: DenseBatchedQPDataHost) -> list:
    """Pre-build the per-problem dense blocks + contiguous vectors PIQP's
    ``DenseSolver`` expects (plain ndarrays, no sparsity pattern). ``data`` must
    be a ``DenseBatchedQPDataHost``; sparse input is materialized first.

    Returns a length-B list of dicts with keys P, c, A, b, G, h_l, h_u, x_l,
    x_u (absent blocks left as None). Done once, outside the timed window.
    """
    def _arr(v, i):
        return np.ascontiguousarray(v[i], dtype=np.float64) if v is not None else None

    probs = []
    for i in range(data.B):
        probs.append(dict(
            P=_arr(data.P, i), c=_arr(data.c, i),
            A=_arr(data.A, i), b=_arr(data.b, i),
            G=_arr(data.G, i), h_l=_arr(data.h_l, i), h_u=_arr(data.h_u, i),
            x_l=_arr(data.x_l, i), x_u=_arr(data.x_u, i),
        ))
    return probs


def _piqp_dense_data(data: BatchedQPData) -> DenseBatchedQPDataHost:
    """Dense view of the batch for PIQP's DenseSolver (densifies sparse input)."""
    return data.to_dense() if isinstance(data, SparseBatchedQPDataHost) else data


def _alloc_piqp_outputs(data: BatchedQPData) -> dict:
    """Parent-side result buffers, one row per batch problem; None for any
    constraint side absent from the input problem."""
    B, n, m, p = data.B, data.n, data.m, data.p
    has_gu = data.G is not None and data.h_u is not None
    has_gl = data.G is not None and data.h_l is not None
    z = lambda w: np.zeros((B, w), dtype=np.float64)
    return dict(
        x=z(n), status=np.zeros(B, dtype=np.int64), iters=np.zeros(B, dtype=np.int64),
        y=z(p) if p > 0 else None,
        z_u=z(m) if has_gu else None, z_l=z(m) if has_gl else None,
        z_xu=z(n) if data.x_u is not None else None,
        z_xl=z(n) if data.x_l is not None else None,
        s_u=z(m) if has_gu else None, s_l=z(m) if has_gl else None,
        s_xu=z(n) if data.x_u is not None else None,
        s_xl=z(n) if data.x_l is not None else None,
    )


def _piqp_result(name: str, data: BatchedQPData, out: dict) -> BatchedQPResult:
    """Build a BatchedQPResult from the filled output buffers (shared by the
    sequential and parallel PIQP solvers)."""
    import piqp
    B = data.B
    statuses = out["status"]
    optimal_statuses = {int(piqp.PIQP_SOLVED)}
    terminal_statuses = {
        int(piqp.PIQP_SOLVED),
        int(piqp.PIQP_PRIMAL_INFEASIBLE),
        int(piqp.PIQP_DUAL_INFEASIBLE),
    }
    idx_nonoptimal = [i for i in range(B) if int(statuses[i]) not in optimal_statuses]
    idx_unterminated = [i for i in range(B) if int(statuses[i]) not in terminal_statuses]
    return BatchedQPResult(
        x=out["x"],
        setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
        n_optimal=B - len(idx_nonoptimal), n_terminated=B - len(idx_unterminated),
        total=B,
        solver_name=name,
        index_nonoptimal=idx_nonoptimal,
        index_unterminated=idx_unterminated,
        n_iter_max=int(out["iters"].max()) if B > 0 else -1,
        y=out["y"],
        z_u=out["z_u"], z_l=out["z_l"], z_xu=out["z_xu"], z_xl=out["z_xl"],
        s_u=out["s_u"], s_l=out["s_l"], s_xu=out["s_xu"], s_xl=out["s_xl"],
    )


def _contiguous_chunks(B: int, k: int) -> list:
    """Split ``range(B)`` into ``k`` contiguous, approximately equal,
    non-empty ``(start, stop)`` ranges (requires ``1 <= k <= B``)."""
    base, rem = divmod(B, k)
    chunks, s = [], 0
    for j in range(k):
        e = s + base + (1 if j < rem else 0)
        chunks.append((s, e))
        s = e
    return chunks


class PiqpCpuBatchedSolverBase(BatchedQPSolver):
    """Shared machinery for the multiprocess PIQP CPU baselines.

    The batch is split into ``num_workers`` contiguous chunks, one assigned
    permanently to each worker process. Every worker holds one PIQP solver
    (pinned to a single native thread via ``threadpool_limits(1)``) and solves
    its fixed chunk on each ``solve()``; the chunk data is shipped once at
    setup, not re-serialized per solve. Processes use the ``spawn`` start method
    so the parent's CUDA context is never duplicated.

    It reports the wall time of N cores working in parallel, set by the slowest
    worker. Each worker warm-starts within its own chunk, so per-problem
    iteration counts depend on ``num_workers`` even though the solutions do not.

    Subclasses set ``_SOLVER_KIND`` ("sparse"/"dense", selecting PIQP's backend)
    and implement ``_build_problems`` (the per-problem blocks in that backend's
    matrix form).
    """

    _SOLVER_KIND: str = None

    def __init__(self, tol_abs: float = 1e-6, max_iter: int = 300,
                 dtype: str = "float64", num_workers: int = None):
        super().__init__(tol_abs=tol_abs, max_iter=max_iter, dtype=dtype)
        self.num_workers = num_workers
        self._procs = []
        self._conns = []

    def _build_problems(self, data: BatchedQPData) -> list:
        raise NotImplementedError

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _PIQP_AVAILABLE:
            raise ImportError("piqp is required for the PIQP CPU solvers")
        self._data = data
        self._probs = self._build_problems(data)
        requested = self.num_workers or (os.cpu_count() or 1)
        self._workers = max(1, min(requested, data.B, os.cpu_count() or 1))
        self._chunks = _contiguous_chunks(data.B, self._workers)

    def setup(self) -> None:
        import multiprocessing as mp
        from piqp_parallel_worker import piqp_worker

        ctx = mp.get_context("spawn")
        settings = dict(eps_abs=self.tol_abs, max_iter=self.max_iter,
                        solver_kind=self._SOLVER_KIND)
        self._out = _alloc_piqp_outputs(self._data)

        # One persistent worker per fixed chunk, talking over a duplex pipe.
        self._procs, self._conns = [], []
        for (s, e) in self._chunks:
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(target=piqp_worker,
                               args=(child_conn, self._probs[s:e], settings),
                               daemon=True)
            proc.start()
            child_conn.close()   # parent keeps only its end; EOF if worker dies
            self._procs.append(proc)
            self._conns.append(parent_conn)

        for k in range(len(self._conns)):
            self._recv(k)        # each worker reports "ready" once its solver is built

    def _recv(self, k):
        """Receive one message from worker k, raising if it errored or died.

        A blocking receive is enough: if the worker dies (e.g. a native PIQP
        crash) its end of the pipe closes, so ``recv`` raises ``EOFError``
        rather than hanging.
        """
        conn, proc = self._conns[k], self._procs[k]
        try:
            tag, payload = conn.recv()
        except EOFError:
            proc.join(timeout=1)
            raise RuntimeError(
                f"PIQP worker {k} died (exitcode={proc.exitcode}) "
                f"without sending a result")
        if tag == "error":
            raise RuntimeError(f"PIQP worker {k} failed:\n{payload}")
        return payload

    def solve(self) -> None:
        # Dispatch "solve" to every worker, then collect each chunk result.
        # Dispatch, the workers' solves, result IPC and this barrier are all
        # timed; process creation (setup) is not.
        for conn in self._conns:
            conn.send("solve")
        out = self._out
        for k, (s, e) in enumerate(self._chunks):
            for key, block in self._recv(k).items():
                out[key][s:e] = block

    def _collect_result(self) -> BatchedQPResult:
        return _piqp_result(self.name, self._data, self._out)

    def teardown(self) -> None:
        for conn in self._conns:
            try:
                conn.send("shutdown")
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2)
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        self._procs, self._conns = [], []


class PiqpSparseCpuBatchedSolver(PiqpCpuBatchedSolverBase):
    """Multiprocess PIQP **sparse** LDLT CPU baseline. Problems are materialized
    from one shared sparsity pattern so PIQP's ``update`` accepts them."""

    _SOLVER_KIND = "sparse"

    @property
    def name(self) -> str:
        return "piqp-sparse"

    def _build_problems(self, data: BatchedQPData) -> list:
        return _build_piqp_problems(_piqp_native_data(data))


class PiqpDenseCpuBatchedSolver(PiqpCpuBatchedSolverBase):
    """Multiprocess PIQP **dense** CPU baseline -- same machinery as the sparse
    variant but using PIQP's ``DenseSolver`` with dense per-problem matrices.
    Provided for comparison against the sparse path."""

    _SOLVER_KIND = "dense"

    @property
    def name(self) -> str:
        return "piqp-dense"

    def _build_problems(self, data: BatchedQPData) -> list:
        return _build_piqp_dense_problems(_piqp_dense_data(data))


# ======================================================================
# moreau (GPU, PyTorch)
# ======================================================================

def _build_batched_cone_A_batch(data: BatchedQPData) -> UniformBatchedCsrMatrixHost:
    """Build the shared-pattern conic matrix batch used by both Moreau wrappers.

    Both wrappers form the conic A as the row stack
    ``[A_eq[i]; G[i]; -G[i]; I; -I]`` per batch (with the obvious blocks
    omitted when the corresponding data field is None). The CSR pattern is
    the union over all batch members, so numerical zeros in problem 0 do not
    discard coefficients required by later problems.
    """
    B, n, p = data.B, data.n, data.p
    parts = []
    if p > 0:
        parts.append(data.A)
    if data.G is not None and data.h_u is not None:
        parts.append(data.G)
    if data.G is not None and data.h_l is not None:
        parts.append(-data.G)
    if data.x_u is not None:
        parts.append(np.broadcast_to(np.eye(n), (B, n, n)))
    if data.x_l is not None:
        parts.append(np.broadcast_to(-np.eye(n), (B, n, n)))
    A_cone = (np.concatenate(parts, axis=1)
              if parts else np.zeros((B, 0, n), dtype=data.P.dtype))
    return _extract_sparse_batch(A_cone)


def _moreau_cone_blocks(data: BatchedQPData):
    """Ordered conic row blocks ``(name, width)`` of the stack built by
    ``_build_batched_cone_A_batch``: the zero-cone equality block first, then
    the nonneg-cone blocks. ``name`` is one of 'eq', 'u', 'l', 'xu', 'xl'.
    """
    n, p, m = data.n, data.p, data.m
    blocks = []
    if p > 0:
        blocks.append(("eq", p))
    if data.G is not None and data.h_u is not None:
        blocks.append(("u", m))
    if data.G is not None and data.h_l is not None:
        blocks.append(("l", m))
    if data.x_u is not None:
        blocks.append(("xu", n))
    if data.x_l is not None:
        blocks.append(("xl", n))
    return blocks


def _moreau_split_duals(data: BatchedQPData, z: np.ndarray, s: np.ndarray) -> dict:
    """Split moreau's conic dual ``z`` and slack ``s`` (each ``(B, total)``)
    into BatchedQPResult dual/slack fields.

    moreau solves ``min 0.5 x'Px + q'x s.t. A_cone x + s = b_cone, s in K``
    with KKT ``P x + q + A_cone^T z = 0`` and ``z`` in the dual cone. With the
    row stack ``[A_eq; G; -G; I; -I]`` the dual blocks map straight onto the
    QP multipliers (no sign change) and the slack blocks onto the per-side
    constraint slacks. The equality (zero-cone) slack is ~0 and not reported.
    """
    z = np.asarray(z)
    s = np.asarray(s)
    out = dict(y=None, z_u=None, z_l=None, z_xu=None, z_xl=None,
               s_u=None, s_l=None, s_xu=None, s_xl=None)
    col = 0
    for name, w in _moreau_cone_blocks(data):
        zb = z[:, col:col + w]
        sb = s[:, col:col + w]
        col += w
        if name == "eq":
            out["y"] = zb
        else:
            out["z_" + name] = zb
            out["s_" + name] = sb
    return out


class MoreauTorchBatchedSolver(BatchedQPSolver):
    """moreau batched conic solver via the PyTorch interface (GPU).

    Converts QP to conic form:
        min 0.5 x^T P x + q^T x
        s.t.  A_cone x + s = b_cone,  s in K

    where K = {0}^p x R+^(num_ineq) for equality + inequality constraints.

    NOTE: The Moreau solver uses Sparse linear algebra by default!
    """

    @property
    def name(self) -> str:
        return "moreau-torch"

    def _prepare_data(self, data: SparseBatchedQPDataHost) -> None:
        if not _MOREAU_AVAILABLE:
            raise ImportError("moreau is required for MoreauBatchedSolver")

        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        native_dtype = torch.float32 if self.dtype == "float32" else torch.float64

        # Build conic bounds; the shared matrix pattern is packed below.
        # Row blocks: [A_eq; G (upper); -G (lower); I (x_upper); -I (x_lower)]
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

        # Moreau stores one pattern with per-problem values. Construct the
        # pattern from the union across the full batch.
        P_batch = _extract_sparse_batch(data.P)
        A_batch = _build_batched_cone_A_batch(data)
        self._P_sp = P_batch.pattern
        self._A_sp = A_batch.pattern
        self._num_zero = num_zero
        self._num_nonneg = num_nonneg

        # Batched values on CUDA -- moreau's solver runs on cuda (device="cuda"
        # in setup()), so leaving these on CPU forces a H2D copy of every
        # input tensor on every solve() call, polluting the timed window.
        self._P_vals = torch.tensor(P_batch.values, dtype=native_dtype, device='cuda')
        self._A_vals = torch.tensor(A_batch.values, dtype=native_dtype, device='cuda')

        self._q = torch.tensor(data.c, dtype=native_dtype, device='cuda')

        # b_cone: (B, total_constraints)
        if b_parts_np:
            self._b = torch.tensor(
                np.concatenate(b_parts_np, axis=1),
                dtype=native_dtype, device='cuda',
            )
        else:
            self._b = torch.zeros(B, 0, dtype=native_dtype, device='cuda')

    @nvtx.annotate("moreau-torch::setup", color=SOLVER_COLORS["moreau-torch"])
    def setup(self) -> None:
        import moreau
        from moreau.torch import Solver as MoreauTorchSolver
        B, n = self._data.B, self._data.n

        cones = moreau.Cones(num_zero_cones=self._num_zero, num_nonneg_cones=self._num_nonneg)
        ipm_settings = moreau.IPMSettings(
            direct_solve_method="cudss",
            tol_feas=self.tol_abs,
            cudss_ir_steps=0,
            )
        settings = moreau.Settings(
            batch_size=B,
            max_iter=self.max_iter,
            enable_grad=False,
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

    @nvtx.annotate("moreau-torch::solve", color=SOLVER_COLORS["moreau-torch"])
    def solve(self) -> None:
        with torch.no_grad():
            self._last_sol = self._solver.solve(self._P_vals, self._A_vals, self._q, self._b)
        torch.cuda.synchronize()

    def _collect_result(self) -> BatchedQPResult:
        import moreau
        optimal_statuses = {
            moreau.SolverStatus.Solved,
            moreau.SolverStatus.AlmostSolved,
        }
        terminal_statuses = {
            *optimal_statuses,
            moreau.SolverStatus.PrimalInfeasible,
            moreau.SolverStatus.DualInfeasible,
            moreau.SolverStatus.AlmostPrimalInfeasible,
            moreau.SolverStatus.AlmostDualInfeasible,
        }
        status = self._solver.info.status  # already host-side
        idx_nonoptimal = [i for i, s in enumerate(status) if s not in optimal_statuses]
        idx_unterminated = [i for i, s in enumerate(status) if s not in terminal_statuses]
        # Split moreau's conic dual / slack into the per-side fields (D2H here
        # is outside the timed window).
        duals = _moreau_split_duals(self._data,
                                    self._last_sol.z.cpu().numpy(),
                                    self._last_sol.s.cpu().numpy())
        return BatchedQPResult(
            x=self._last_sol.x.cpu().numpy(),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=len(status) - len(idx_nonoptimal),
            n_terminated=len(status) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal, index_unterminated=idx_unterminated,
            n_iter_max=int(np.max(self._solver.info.iterations)),
            **duals,
        )


# ======================================================================
# moreau via JAX
# ======================================================================

class MoreauJaxBatchedSolver(BatchedQPSolver):
    """moreau batched conic solver via the JAX interface (GPU).

    Same conic encoding as ``MoreauTorchBatchedSolver`` (the conic
    constraint matrix and value layout are identical — only the tensor
    framework differs). Unlike the Torch wrapper, moreau's JAX wrapper
    does NOT iterate over the per-batch status tensor inside its
    ``solve()``; status stays as a JAX array on device until the user
    pulls it explicitly. So no ``Hacked`` bypass variant is needed.

    NOTE: The Moreau solver uses Sparse linear algebra by default!
    """

    @property
    def name(self) -> str:
        return "moreau-jax"

    def _prepare_data(self, data: SparseBatchedQPDataHost) -> None:
        if not _MOREAU_JAX_AVAILABLE:
            raise ImportError("moreau.jax is required for MoreauJaxBatchedSolver")

        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        if self.dtype == "float64":
            ensure_jax_float64(True)
        jdtype = jnp.float64 if self.dtype == "float64" else jnp.float32

        # Build the conic bounds; matrix packing is identical
        # row blocks to the Torch path:
        #   [A_eq; G (upper); -G (lower); I (x_upper); -I (x_lower)]
        b_parts_np = []
        num_zero = 0
        num_nonneg = 0

        if p > 0:
            b_parts_np.append(data.b)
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

        P_batch = _extract_sparse_batch(data.P)
        A_batch = _build_batched_cone_A_batch(data)
        self._P_sp = P_batch.pattern
        self._A_sp = A_batch.pattern
        self._num_zero = num_zero
        self._num_nonneg = num_nonneg

        # Per-batch P/A values aligned with the master CSR sparsity pattern,
        # carrying a leading batch dim of size B. setup() wraps the per-problem
        # ``_solver._solve_raw`` in jax.vmap (in_axes=0) to map it over this
        # batch dim, relying on moreau's custom_vmap rule to dispatch the
        # mapped call onto its batched CUDA kernels.
        self._P_vals = jnp.array(P_batch.values, dtype=jdtype)
        self._A_vals = jnp.array(A_batch.values, dtype=jdtype)
        self._q = jnp.array(data.c, dtype=jdtype)
        if b_parts_np:
            self._b = jnp.array(np.concatenate(b_parts_np, axis=1), dtype=jdtype)
        else:
            self._b = jnp.zeros((B, 0), dtype=jdtype)

    @nvtx.annotate("moreau-jax::setup", color=SOLVER_COLORS["moreau-jax"])
    def setup(self) -> None:
        import moreau
        from moreau.jax import Solver as MoreauJaxSolver
        B, n = self._data.B, self._data.n

        cones = moreau.Cones(num_zero_cones=self._num_zero, num_nonneg_cones=self._num_nonneg)
        ipm_settings = moreau.IPMSettings(
            direct_solve_method="cudss",
            tol_feas=self.tol_abs,
            cudss_ir_steps=0,
        )
        settings = moreau.Settings(
            batch_size=B,
            max_iter=self.max_iter,
            enable_grad=False,
            ipm_settings=ipm_settings,
            device="cuda",
        )

        self._solver = MoreauJaxSolver(
            n=n, m=self._A_sp.shape[0],
            P_row_offsets=np.asarray(self._P_sp.indptr, dtype=np.int64),
            P_col_indices=np.asarray(self._P_sp.indices, dtype=np.int64),
            A_row_offsets=np.asarray(self._A_sp.indptr, dtype=np.int64),
            A_col_indices=np.asarray(self._A_sp.indices, dtype=np.int64),
            cones=cones,
            settings=settings,
        )
        self._batch_solve = jax.jit(
            jax.vmap(self._solver._solve_raw, in_axes=(0, 0, 0, 0))
        )

    @nvtx.annotate("moreau-jax::solve", color=SOLVER_COLORS["moreau-jax"])
    def solve(self) -> None:
        sol, info = self._batch_solve(
            self._P_vals, self._A_vals, self._q, self._b
        )
        self._last_sol = sol
        self._last_info = info
        # JAX is async — sync on the primal so the timed range covers
        # actual solver work rather than just the dispatch.
        sol.x.block_until_ready()

    def _collect_result(self) -> BatchedQPResult:
        import moreau
        optimal_statuses = {
            moreau.SolverStatus.Solved,
            moreau.SolverStatus.AlmostSolved,
        }
        terminal_statuses = {
            *optimal_statuses,
            moreau.SolverStatus.PrimalInfeasible,
            moreau.SolverStatus.DualInfeasible,
            moreau.SolverStatus.AlmostPrimalInfeasible,
            moreau.SolverStatus.AlmostDualInfeasible,
        }
        from moreau._types import normalize_status as _normalize_status
        info = self._last_info
        # Bulk D2H of the per-batch status / iterations arrays (one copy each).
        status_np = np.asarray(info.status)
        iters_np  = np.asarray(info.iterations)
        statuses = [_normalize_status(int(s)) for s in status_np]
        idx_nonoptimal = [i for i, s in enumerate(statuses) if s not in optimal_statuses]
        idx_unterminated = [i for i, s in enumerate(statuses) if s not in terminal_statuses]

        # Split moreau's conic dual / slack into the per-side fields (D2H here
        # is outside the timed window).
        duals = _moreau_split_duals(self._data,
                                    np.asarray(self._last_sol.z),
                                    np.asarray(self._last_sol.s))
        return BatchedQPResult(
            x=np.asarray(self._last_sol.x),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=len(statuses) - len(idx_nonoptimal),
            n_terminated=len(statuses) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal, index_unterminated=idx_unterminated,
            n_iter_max=int(iters_np.max()),
            **duals,
        )


# ======================================================================
# jaxopt BoxOSQP
# ======================================================================

class JaxoptBatchedSolver(BatchedQPSolver):
    """jaxopt BoxOSQP batched solver (GPU, JAX)."""

    @property
    def name(self) -> str:
        return "jaxopt"

    def _prepare_data(self, data: SparseBatchedQPDataHost) -> None:
        if not _JAXOPT_AVAILABLE:
            raise ImportError("jaxopt is required for JaxoptBatchedSolver")
        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        if self.dtype == "float64":
            ensure_jax_float64(True)
        jdtype = jnp.float64 if self.dtype == "float64" else jnp.float32

        self._Ps = jnp.array(data.P, dtype=jdtype)
        self._cs = jnp.array(data.c, dtype=jdtype)

        # BoxOSQP: params_ineq=(A, l, u) for l <= Ax <= u
        # Stack: [A_eq; G; I] with bounds [b,b; h_l,h_u; x_l,x_u]
        A_full_parts = []
        l_full_parts = []
        u_full_parts = []

        if p > 0:
            A_full_parts.append(jnp.array(data.A, dtype=jdtype))
            l_full_parts.append(jnp.array(data.b, dtype=jdtype))
            u_full_parts.append(jnp.array(data.b, dtype=jdtype))  # equality: l = u = b

        if data.G is not None:
            A_full_parts.append(jnp.array(data.G, dtype=jdtype))
            l_full_parts.append(jnp.array(data.h_l, dtype=jdtype) if data.h_l is not None
                                 else jnp.full((B, m), -jnp.inf, dtype=jdtype))
            u_full_parts.append(jnp.array(data.h_u, dtype=jdtype) if data.h_u is not None
                                 else jnp.full((B, m), jnp.inf, dtype=jdtype))

        x_l_jo = (jnp.array(data.x_l, dtype=jdtype) if data.x_l is not None
                  else jnp.full((B, n), -jnp.inf, dtype=jdtype))
        x_u_jo = (jnp.array(data.x_u, dtype=jdtype) if data.x_u is not None
                  else jnp.full((B, n), jnp.inf, dtype=jdtype))

        # Box bounds as identity rows
        I_n = jnp.tile(jnp.eye(n, dtype=jdtype)[None], (B, 1, 1))
        A_full_parts.append(I_n)
        l_full_parts.append(x_l_jo)
        u_full_parts.append(x_u_jo)

        self._A_full = jnp.concatenate(A_full_parts, axis=1)
        self._l_full = jnp.concatenate(l_full_parts, axis=1)
        self._u_full = jnp.concatenate(u_full_parts, axis=1)

    @nvtx.annotate("jaxopt::setup", color=SOLVER_COLORS["jaxopt"])
    def setup(self) -> None:
        from jaxopt import BoxOSQP
        osqp = BoxOSQP(
            maxiter=self.max_iter,
            tol=self.tol_abs,
            jit=True,
            check_primal_dual_infeasability=True,
        )

        def solve_one(Q, c, A, l, u):
            sol = osqp.run(
                params_obj=(Q, c),
                params_ineq=(A, l, u),
            )
            return sol.params.primal[0]  # x

        self._batch_solve = jax.jit(jax.vmap(solve_one, in_axes=(0, 0, 0, 0, 0)))

    @nvtx.annotate("jaxopt::solve", color=SOLVER_COLORS["jaxopt"])
    def solve(self) -> None:
        xs = self._batch_solve(
            self._Ps, self._cs, self._A_full, self._l_full, self._u_full)
        xs.block_until_ready()
        self._last_xs = xs

    def _collect_result(self) -> BatchedQPResult:
        return BatchedQPResult(
            x=np.asarray(self._last_xs),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=-1,  # BoxOSQP doesn't report per-problem convergence easily
            n_terminated=-1,
            total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=[], index_unterminated=[],
        )
