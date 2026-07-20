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
# torch and jax are optional: they are only touched inside the method bodies of
# the torch/jax-based solvers (moreau-torch, moreau-jax, qpax, jaxopt), never at
# import time. Importing them lazily lets this module load in a minimal env that
# has only a non-JAX/non-torch solver installed -- e.g. the separate "qoco" env
# (cuDSS 0.7) used to run qoco-gpu -- without pulling in torch/jax (several GB).
try:
    import torch
except ModuleNotFoundError:
    torch = None
try:
    import jax
    import jax.numpy as jnp
except ModuleNotFoundError:
    jax = jnp = None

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


def _kkt_residual_summary(data, result, kkt_tol: float):
    """Score a batch of solutions against the independent KKT check.

    Returns ``(n_optimal, summary)``. A problem is optimal iff the relative KKT
    residuals that count toward the verdict -- primal, dual, and duality gap --
    are all at or below ``kkt_tol``. The complementarity residual is still
    computed and reported but is DELIBERATELY EXCLUDED from the pass/fail
    decision: its product normalization is too strict on degenerate /
    ill-conditioned active sets, flagging solutions that are otherwise feasible,
    stationary, and zero-gap. ``np.nanmax`` ignores residuals a solver cannot
    supply, so a primal-only result (no duals) is scored on primal feasibility
    alone. ``summary`` holds the worst (max over the batch) of each relative
    residual, so the actual solution quality is visible, not just the count:
    ``primal_max``, ``dual_max``, ``compl_max``, ``gap_max``, ``worst_max``
    (nan for a residual the solver did not report). ``worst_max`` is the
    pass/fail residual and excludes complementarity.
    """
    kkt = kkt_residuals_from_result(data, result)
    # Complementarity is excluded from the verdict (too strict on degenerate
    # active sets); the pass/fail residual is max(primal, dual, gap).
    worst = np.nanmax(np.stack([
        kkt.primal_residual, kkt.dual_residual,
        kkt.duality_gap], axis=0), axis=0)
    n_optimal = int((worst <= kkt_tol).sum())

    def _mx(a) -> float:
        a = np.asarray(a, dtype=np.float64)
        if a.size == 0 or np.all(np.isnan(a)):
            return float("nan")
        return float(np.nanmax(a))

    summary = {
        "primal_max": _mx(kkt.primal_residual),
        "dual_max": _mx(kkt.dual_residual),
        "compl_max": _mx(kkt.complementarity_residual),
        "gap_max": _mx(kkt.duality_gap),
        "worst_max": _mx(worst),
    }
    return n_optimal, summary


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
_QOCO_AVAILABLE       = _importlib_util.find_spec("qoco") is not None



SOLVER_COLORS = {
    "cupiqp":              "blue",
    "qpax":                "green",
    "qpth":                "red",
    "moreau-torch":        "yellow",
    "moreau-jax":          "purple",
    "jaxopt":              "magenta",
    "cuclarabel":          "red",
    "qoco-gpu":            "cyan",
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

    def __init__(self, tol_abs: float = 1e-6, tol_rel: float = 1e-12,
                 max_iter: int = 300, dtype: str = "float64"):
        if dtype not in ("float32", "float64"):
            raise ValueError(
                f"Unsupported solver dtype {dtype!r}; expected float32 or float64."
            )
        self.tol_abs = tol_abs
        # Relative stopping tolerance, applied by every solver whose backend
        # exposes one (cuPIQP eps_rel, cuClarabel tol_gap_rel, qoco reltol,
        # PIQP eps_rel). Solvers with only a single tolerance (qpax, qpth)
        # ignore it and use tol_abs alone.
        self.tol_rel = tol_rel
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

            # Complementarity is stored (result.compl_residual) but excluded
            # from the verdict -- its product normalization is too strict on
            # degenerate active sets. Pass/fail is max(primal, dual, gap).
            worst = np.nanmax(np.stack([
                kkt_res.primal_residual, kkt_res.dual_residual,
                kkt_res.duality_gap], axis=0), axis=0)
            valid = worst <= kkt_tol
            result.n_optimal = int(valid.sum())
            result.index_nonoptimal = np.flatnonzero(~valid)
        return result

    def update_data(self, data: BatchedQPData) -> None:
        """Swap in new numerical values of the SAME structure for the next solve.

        Used to re-solve a problem whose sparsity pattern, block presence, and
        batch size are unchanged and only the numbers differ (e.g. successive
        chunks of one big problem pool). The default is a full re-setup, which
        is always correct; a solver whose backend exposes a value-only fast
        path (reusing the allocations / symbolic factorization from ``setup``)
        should override this. ``teardown`` runs first so a solver that spawns
        helpers in ``setup`` does not leak them across the swap.
        """
        self.teardown()
        self._prepare_data(data)
        self.setup()

    def benchmark_chunks(self, n_chunks: int, chunk_fn, n_repeats: int = 5,
                         kkt_tol: float = 1e-4, per_chunk_hook=None):
        """Solve a pool of same-structure problems as a sequence of equal chunks.

        The pool is presented as ``n_chunks`` chunks, built on demand by
        ``chunk_fn(idx) -> BatchedQPData`` (one chunk is held at a time, so a
        large pool is never materialized all at once). Every chunk must share
        the same structure: sparsity pattern, block presence, and batch size.

        ``setup`` runs ONCE, on the first chunk (timed, so it carries any
        first-call JIT / symbolic-analysis cost). Every later chunk is swapped
        in with ``update_data`` -- a value-only fast path where the solver
        supports one, otherwise a full re-setup -- and that swap is timed
        separately from the solve. Timing fields on the returned result:

            setup_time_ms   first-chunk ``setup`` (once)
            update_time_ms  mean per-chunk ``update_data`` (0 when 1 chunk)
            solve_time_ms   mean solve time (the samples in ``solve_times_all``)

        Timing methodology: EVERY chunk gets one excluded warm-up solve, then
        its solve is timed (one steady-state sample per chunk when there are
        several; ``n_repeats`` samples for a single chunk). The warm-up absorbs
        any per-chunk one-time cost -- a JIT / XLA or Julia recompile triggered
        by a fallback re-setup, or first-touch GPU allocation -- so the samples
        measure steady-state solve rather than compilation. This relies on the
        solvers re-initializing each solve() (no cross-solve warm start), which
        holds for the IPM / re-init solvers here, so a repeat solve is the true
        cost. ``update_time_ms`` is the per-chunk data-swap (streaming) cost, so
        ``update_time_ms + solve_time_ms`` approximates the mean time to process
        one fresh chunk of the pool; solve and update are kept separate rather
        than merged, because ``update_data`` includes wrapper-side host->device
        conversion that is not solver kernel time.

        Solution quality is judged per chunk and accumulated over the WHOLE
        pool, so ``total`` / ``n_optimal`` / ``n_terminated`` count every
        problem in every chunk -- the failure count reflects the entire pool,
        not just the first chunk. When ``kkt_tol`` is not None each chunk is
        scored by the independent KKT check (a problem passes iff every KKT
        residual the solver's output supports -- primal always, and the dual /
        complementarity / gap when duals are reported -- is at or below
        ``kkt_tol``; a primal-only result is judged on feasibility alone).
        Otherwise the solver's own optimality count is used. An optional
        ``per_chunk_hook(chunk_data, chunk_result, idx)`` may return a dict of
        integer counts, which are summed across chunks.

        Returns ``(result, extra)`` where ``result`` is a ``BatchedQPResult``
        with pool-level counts and averaged timing, and ``extra`` is the summed
        hook dict (empty when no hook is given). ``result.chunk_stats`` holds
        one record per chunk (in order, including chunk 0): ``idx``, ``chunk_size``
        (problems in the chunk), ``solve_ms``, ``update_ms``, ``n_iter_max``,
        ``n_optimal``, ``n_terminated``, ``total``, any per-chunk hook integer
        counts, and -- when ``kkt_tol`` is not None -- the worst relative KKT
        residuals over the chunk (``kkt_primal_max``, ``kkt_dual_max``,
        ``kkt_compl_max``, ``kkt_gap_max``, ``kkt_worst_max``).
        """
        if n_chunks < 1:
            raise ValueError("benchmark_chunks requires at least one chunk")

        # Per-chunk solves timed: with 1 chunk we take n_repeats samples, with
        # several each chunk contributes one steady-state sample.
        reps = n_repeats if n_chunks == 1 else 1
        setup_time_ms = 0.0
        update_ms = []
        per_sample_ms = []
        chunk_stats = []
        total = n_optimal = n_terminated = 0
        has_terminated = False
        n_iter_max = -1
        n_iter_per_qp_all = []   # per-QP iteration counts concatenated over the pool
        extra: dict = {}
        agg_result = None

        try:
            for idx in range(n_chunks):
                chunk = chunk_fn(idx)
                chunk_update_ms = 0.0
                if idx == 0:
                    self._prepare_data(chunk)
                    t0 = time.perf_counter()
                    self.setup()
                    setup_time_ms = (time.perf_counter() - t0) * 1000
                else:
                    t0 = time.perf_counter()
                    self.update_data(chunk)
                    chunk_update_ms = (time.perf_counter() - t0) * 1000
                    update_ms.append(chunk_update_ms)

                # One warm-up solve per chunk (excluded): it absorbs any per-chunk
                # first-call cost -- JIT / XLA or Julia recompile after a fallback
                # re-setup, first-touch GPU allocation -- so the timed samples
                # measure steady-state solve, not one-time compilation. The timed
                # solve(s) are then a repeat on the same chunk; that is the TRUE
                # solve cost here because every solver re-initializes each solve()
                # (no cross-solve warm start), and it keeps the reported solve
                # time comparable across chunks and batch sizes.
                self.solve()

                samples = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    self.solve()
                    samples.append((time.perf_counter() - t0) * 1000)
                per_sample_ms.extend(samples)
                chunk_solve_ms = float(np.mean(samples))

                res = self._collect_result()

                kkt_summary = None
                if kkt_tol is not None:
                    chunk_optimal, kkt_summary = _kkt_residual_summary(
                        chunk, res, kkt_tol)
                else:
                    chunk_optimal = res.n_optimal if res.n_optimal >= 0 else 0
                n_optimal += chunk_optimal
                total += res.total
                if res.n_terminated >= 0:
                    has_terminated = True
                    n_terminated += res.n_terminated
                n_iter_max = max(n_iter_max, res.n_iter_max)
                if res.n_iter_per_qp is not None:
                    n_iter_per_qp_all.append(np.asarray(res.n_iter_per_qp, dtype=int))

                hook_out = (per_chunk_hook(chunk, res, idx)
                            if per_chunk_hook is not None else None) or {}
                for k, v in hook_out.items():
                    extra[k] = extra.get(k, 0) + v

                rec = {
                    "idx": idx,
                    "chunk_size": int(res.total),
                    "solve_ms": float(chunk_solve_ms),
                    "update_ms": float(chunk_update_ms),
                    "n_iter_max": int(res.n_iter_max),
                    "n_optimal": int(chunk_optimal),
                    "n_terminated": int(res.n_terminated),
                    "total": int(res.total),
                    **{k: int(v) for k, v in hook_out.items()},
                }
                if kkt_summary is not None:
                    # Worst relative KKT residuals over the chunk, so the JSON
                    # shows the actual KKT solution quality, not just the pass
                    # count. Judged optimal at kkt_tol.
                    rec.update({f"kkt_{k}": v for k, v in kkt_summary.items()})
                chunk_stats.append(rec)

                if idx == 0:
                    agg_result = res
                del chunk   # free before building the next one (streaming)
        finally:
            self.teardown()

        agg_result.setup_time_ms = setup_time_ms
        agg_result.update_time_ms = float(np.mean(update_ms)) if update_ms else 0.0
        agg_result.solve_time_ms = float(np.mean(per_sample_ms))
        agg_result.solve_times_all = np.asarray(per_sample_ms, dtype=float)
        agg_result.chunk_stats = chunk_stats
        agg_result.n_optimal = n_optimal
        agg_result.n_terminated = n_terminated if has_terminated else -1
        agg_result.total = total
        agg_result.n_iter_max = n_iter_max
        agg_result.n_iter_per_qp = (np.concatenate(n_iter_per_qp_all)
                                    if n_iter_per_qp_all else None)
        return agg_result, extra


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

    @nvtx.annotate("cupiqp::update", color=SOLVER_COLORS["cupiqp"])
    def update_data(self, data: BatchedQPData) -> None:
        # cuPIQP's value-only fast path: same sparsity pattern / block presence
        # / batch size, new numbers. The cuPIQP solver object and its internal
        # setup are reused (no rebuild); it only refreshes the values and the
        # KKT refactorization. Note the wrapper-side conversion in _to_native
        # still allocates fresh CuPy arrays / sparse wrappers each call, and
        # that host->device cost is included in the measured update time.
        self._data = data
        self._solver.update(**self._to_native(data))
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
            # Per-QP iteration counts: in a native batch each QP follows its own
            # interior-point trajectory, so this is the distribution underlying
            # n_iter_max (used by the native-vs-stacked iteration figure).
            n_iter_per_qp=cp.asnumpy(r.info.iter).astype(int),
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
        self._solver.settings.eps_rel = self.tol_rel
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
        self._solver.settings.eps_rel = self.tol_rel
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


def _stack_block_diag(mat: UniformBatchedCsrMatrixHost) -> UniformBatchedCsrMatrixHost:
    """Stack a shared-pattern batch into one block-diagonal CSR (batch size 1).

    The ``B`` matrices ``M_0, ..., M_{B-1}`` (each sharing the pattern ``(m, n)``)
    become the single ``(B*m, B*n)`` block-diagonal matrix
    ``diag(M_0, ..., M_{B-1})``, returned as a ``UniformBatchedCsrMatrixHost``
    with batch size 1. Because every block reuses the same pattern, the stacked
    indptr / indices are built by shifting the shared pattern per block, and the
    stacked values are just the per-block value rows laid end to end.
    """
    B = mat.batch_size
    m, n = mat.shape
    nnz = mat.nnz
    offsets = np.arange(B)
    # Each block appends nnz nonzeros to the running indptr and shifts its
    # columns right by n (block i occupies rows [i*m, (i+1)*m), cols [i*n,...)).
    block_indptr = mat.indptr[1:][None, :] + offsets[:, None] * nnz    # (B, m)
    indptr = np.empty(B * m + 1, dtype=np.int32)
    indptr[0] = 0
    indptr[1:] = block_indptr.reshape(-1)
    indices = (mat.indices[None, :] + offsets[:, None] * n).reshape(-1).astype(np.int32)
    pattern = sp.csr_matrix(
        (np.zeros(B * nnz), indices, indptr), shape=(B * m, B * n))
    return UniformBatchedCsrMatrixHost(pattern=pattern, values=mat.values.reshape(1, B * nnz))


class CupiqpSparseStackedBatchedSolver(BatchedQPSolver):
    """cuPIQP sparse solver on the block-diagonal *stack* of the batch.

    Rather than the native batched API (``B`` problems sharing one pattern,
    solved together), this concatenates the whole batch into a single large QP
    whose ``P`` and ``G`` are block-diagonal:

        min  0.5 x^T diag(P_0..P_{B-1}) x + [c_0; ...; c_{B-1}]^T x
        s.t. diag(G_0..G_{B-1}) x <= [h_u_0; ...; h_u_{B-1}]

    with ``x = [x_0; ...; x_{B-1}]``. It is handed to cuPIQP as one sparse
    problem (batch size 1). Use it to compare the "one big sparse solve"
    formulation against the batched path on the same data.
    """

    @property
    def name(self) -> str:
        return "cupiqp-sparse-stacked"

    def _prepare_data(
        self, data: Union[DenseBatchedQPDataHost, SparseBatchedQPDataHost],
    ) -> None:
        if not _CUPIQP_AVAILABLE:
            raise ImportError("cupiqp is required for CupiqpSparseStackedBatchedSolver")
        if isinstance(data, DenseBatchedQPDataHost):
            data = data.to_sparse()
        self._data = data

        def _stack_mat(mat):
            return _stack_block_diag(mat).to_cupiqp_sparse_format() if mat is not None else None

        def _stack_vec(v):
            return cp.array(v.reshape(1, -1)) if v is not None else None

        self._setup_kwargs = dict(
            P=_stack_mat(data.P), c=_stack_vec(data.c),
            A=_stack_mat(data.A), b=_stack_vec(data.b),
            G=_stack_mat(data.G), h_l=_stack_vec(data.h_l), h_u=_stack_vec(data.h_u),
            x_l=_stack_vec(data.x_l), x_u=_stack_vec(data.x_u),
        )

    @nvtx.annotate("cupiqp-sparse-stacked::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        import cupiqp
        self._solver = cupiqp.SparseSolver(dtype=self.dtype)
        self._solver.settings.max_iter = self.max_iter
        self._solver.settings.eps_abs = self.tol_abs
        self._solver.settings.eps_rel = self.tol_rel
        self._solver.settings.verbose = False
        self._solver.setup(**self._setup_kwargs)

    @nvtx.annotate("cupiqp-sparse-stacked::solve", color=SOLVER_COLORS["cupiqp"])
    def solve(self) -> None:
        self._solver.solve()
        cp.cuda.Device(0).synchronize()

    def _collect_result(self) -> BatchedQPResult:
        from cupiqp import Status as CupiqpStatus
        B, n = self._data.B, self._data.n
        r = self._solver.result

        # One stacked problem: a single status governs the whole batch. If the
        # stack is solved, every embedded sub-problem is solved; likewise for
        # any recognized terminal status.
        status = int(cp.asnumpy(r.info._status_value)[0])
        solved = status == CupiqpStatus.CUPIQP_SOLVED.value
        terminated = status in {
            CupiqpStatus.CUPIQP_SOLVED.value,
            CupiqpStatus.CUPIQP_PRIMAL_INFEASIBLE.value,
            CupiqpStatus.CUPIQP_DUAL_INFEASIBLE.value,
        }
        # Un-stack the block-diagonal duals / slacks back to the per-problem
        # batch layout. The stack lays block i's rows contiguously (see
        # _stack_block_diag / the h_u stacking in _prepare_data), so each
        # (1, B*width) vector reshapes to (B, width); this puts cupiqp-sparse-
        # stacked on the same full KKT check (dual / complementarity / gap) as
        # the batched cuPIQP solvers instead of a primal-only check.
        d = self._data
        m, p = d.m, d.p
        has_gu = d.G is not None and d.h_u is not None
        has_gl = d.G is not None and d.h_l is not None
        has_xu = d.x_u is not None
        has_xl = d.x_l is not None

        def unstack_to_batch(stacked_vector, per_problem_width):
            # The stacked solve returns one flat (1, B * per_problem_width)
            # vector laid out block by block; reshape it back to the per-problem
            # (B, per_problem_width) batch layout. Return None for a missing
            # vector or a zero-width block so the field stays cleanly absent
            # instead of producing a malformed reshape.
            if stacked_vector is None or per_problem_width == 0:
                return None
            return cp.asnumpy(stacked_vector).reshape(B, per_problem_width)

        return BatchedQPResult(
            x=cp.asnumpy(r.x).reshape(B, n),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B if solved else 0,
            n_terminated=B if terminated else 0,
            total=B,
            solver_name=self.name,
            index_nonoptimal=[] if solved else list(range(B)),
            index_unterminated=[] if terminated else list(range(B)),
            n_iter_max=int(r.info.iter.max()),
            y=unstack_to_batch(r.y, p) if p > 0 else None,
            z_u=unstack_to_batch(r.z_u, m) if has_gu else None,
            z_l=unstack_to_batch(r.z_l, m) if has_gl else None,
            z_xu=unstack_to_batch(r.z_bu, n) if has_xu else None,
            z_xl=unstack_to_batch(r.z_bl, n) if has_xl else None,
            s_u=unstack_to_batch(r.s_u, m) if has_gu else None,
            s_l=unstack_to_batch(r.s_l, m) if has_gl else None,
            s_xu=unstack_to_batch(r.s_bu, n) if has_xu else None,
            s_xl=unstack_to_batch(r.s_bl, n) if has_xl else None,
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

    @nvtx.annotate("qpax::update", color=SOLVER_COLORS["qpax"])
    def update_data(self, data: DenseBatchedQPDataHost) -> None:
        # Value-only swap: rebuild the JAX input arrays (host->device) but KEEP
        # the compiled self._batch_solve from setup(). Because jax.jit caches by
        # shape/dtype and every chunk shares them, reusing it avoids a wasteful
        # per-chunk XLA recompile (a full re-setup would build a new jitted
        # function and re-trace on the next solve, which is a benchmark artifact
        # -- a real streaming loop compiles once and reuses). The host->device
        # array rebuild here is the honest per-chunk update cost.
        self._prepare_data(data)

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

    def __init__(self, tol_abs: float = 1e-6, tol_rel: float = 1e-12,
                 max_iter: int = 300, dtype: str = "float64",
                 num_workers: int = None):
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel,
                         max_iter=max_iter, dtype=dtype)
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
        settings = dict(eps_abs=self.tol_abs, eps_rel=self.tol_rel,
                        max_iter=self.max_iter, solver_kind=self._SOLVER_KIND)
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


class PiqpCpuSingleSolverBase(PiqpCpuBatchedSolverBase):
    """Single-process, single-thread PIQP CPU baseline.

    Same problem build and same per-problem solve loop as the multiprocess
    base, but the whole batch is solved in this process: no worker subprocess
    and no inter-process result transfer. This is the natural single-process
    reference for the batched GPU solvers, without the IPC cost that
    ``PiqpCpuBatchedSolverBase(num_workers=1)`` would fold into the timed solve.
    No ``threadpool_limits`` is applied (there are no sibling workers to
    oversubscribe against); PIQP runs with its native threading.
    ``num_workers`` is ignored.

    Subclasses set ``_SOLVER_KIND`` and ``_build_problems`` exactly as for the
    multiprocess base.
    """

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _PIQP_AVAILABLE:
            raise ImportError("piqp is required for the PIQP CPU solvers")
        self._data = data
        self._probs = self._build_problems(data)

    def setup(self) -> None:
        import piqp

        Solver = piqp.DenseSolver if self._SOLVER_KIND == "dense" \
            else piqp.SparseSolver
        self._out = _alloc_piqp_outputs(self._data)
        p0 = self._probs[0]
        solver = Solver()
        solver.settings.verbose = False
        solver.settings.eps_abs = self.tol_abs
        solver.settings.eps_rel = self.tol_rel
        solver.settings.max_iter = self.max_iter
        solver.setup(P=p0["P"], c=p0["c"], A=p0["A"], b=p0["b"],
                     G=p0["G"], h_l=p0["h_l"], h_u=p0["h_u"],
                     x_l=p0["x_l"], x_u=p0["x_u"])
        self._solver = solver

    def solve(self) -> None:
        from piqp_parallel_worker import _solve_chunk

        chunk = _solve_chunk(self._solver, self._probs)
        # _solve_chunk returns only the blocks present in the problem; scatter
        # them into the pre-allocated full-batch buffers (absent sides stay
        # None, matching what _piqp_result expects).
        for key, block in chunk.items():
            self._out[key][:] = block

    def _collect_result(self) -> BatchedQPResult:
        return _piqp_result(self.name, self._data, self._out)

    def teardown(self) -> None:
        self._solver = None


class PiqpSparseCpuSingleSolver(PiqpCpuSingleSolverBase):
    """In-process, single-thread PIQP **sparse** LDLT CPU baseline."""

    _SOLVER_KIND = "sparse"

    @property
    def name(self) -> str:
        return "piqp-sparse-1core"

    def _build_problems(self, data: BatchedQPData) -> list:
        return _build_piqp_problems(_piqp_native_data(data))


class PiqpDenseCpuSingleSolver(PiqpCpuSingleSolverBase):
    """In-process, single-thread PIQP **dense** CPU baseline."""

    _SOLVER_KIND = "dense"

    @property
    def name(self) -> str:
        return "piqp-dense-1core"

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
        # ipm_settings = moreau.IPMSettings(
        #     direct_solve_method="cudss",  # NOTE: this should be set to ?
        #     tol_feas=self.tol_abs,
        #     cudss_ir_steps=0,
        #     )
        # settings = moreau.Settings(
        #     batch_size=B,
        #     max_iter=self.max_iter,
        #     enable_grad=False,
        #     ipm_settings=ipm_settings,
        #     device="cuda",
        # )

        ipm_settings = moreau.IPMSettings(
            direct_solve_method="auto",  # NOTE: this should be set to ?
            tol_feas=self.tol_abs,
            cudss_ir_steps=0,
            )
        settings = moreau.Settings(
            solver='ipm',
            batch_size=B,
            auto_tune=True,
            max_iter=self.max_iter,
            enable_grad=False,
            ipm_settings=ipm_settings,
            device="auto",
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

    def update_data(self, data: SparseBatchedQPDataHost) -> None:
        """Value-only chunk swap: rebuild the value tensors and keep the solver.

        moreau's ``solve()`` takes the value tensors as arguments, and the
        solver object itself depends only on the CSR patterns, cones, and batch
        size -- which successive chunks of one pool share by construction. So a
        chunk swap only re-runs ``_prepare_data`` (host -> device values) and
        reuses the existing solver, keeping its auto-tuned backend choice
        instead of re-tuning on every chunk. Falls back to a full re-setup if
        the extracted union pattern happens to differ (an entry numerically
        zero across one whole chunk but not another).
        """
        old_P, old_A = self._P_sp, self._A_sp
        self._prepare_data(data)
        same_pattern = (
            np.array_equal(old_P.indptr, self._P_sp.indptr)
            and np.array_equal(old_P.indices, self._P_sp.indices)
            and np.array_equal(old_A.indptr, self._A_sp.indptr)
            and np.array_equal(old_A.indices, self._A_sp.indices)
        )
        if not same_pattern:
            self.teardown()
            self.setup()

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
        # info.iterations may be a numpy array or a torch tensor depending on
        # which backend moreau's auto-tuner selected; normalize to numpy before
        # reducing (np.max on a torch tensor raises TypeError).
        iters = self._solver.info.iterations
        if torch.is_tensor(iters):
            iters = iters.cpu().numpy()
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
            n_iter_max=int(np.max(iters)),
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


# ======================================================================
# cuClarabel (GPU, Clarabel.jl + CUDA.jl via juliacall)
# ======================================================================
#
# cuClarabel is not a batched solver. To benchmark it on a batch we
# concatenate the B problems into one block-diagonal mega-QP and solve it in a
# single call:
#
#     P_big = blkdiag(P_0, ..., P_{B-1})            (Bn x Bn)
#     q_big = [c_0; ...; c_{B-1}]
#     A_big = blkdiag(A_0, ..., A_{B-1}),  b_big = [b_0; ...; b_{B-1}]
#
# where each member's  A_i x_i + s_i = b_i,  s_i in Zero(p_i) x Nonneg(nn_i)
# is its Clarabel cone form: the equality block A_eq becomes the zero cone,
# and the non-negative cone stacks the *finite-bound* rows of  G x <= h_u,
# h_l <= G x,  x <= x_u,  x_l <= x  (rows whose bound is +/-inf carry no
# constraint and are dropped, so per-member cone sizes may differ). The cone
# list follows the block order [Zero_0, Nonneg_0, Zero_1, Nonneg_1, ...].
#
# Mirrors the single-QP CuClarabelSolver in single_solver_interface.py: cupy
# CSR matrices, raw GPU pointers handed to Julia through Clarabel's PythonExt
# FFI, and direct_solve_method=:cudss for the KKT solve.
#
# Because it is a single mega-solve, Clarabel reports ONE status / iteration
# count for the whole batch, not per problem; _collect_result reports it for
# every member. The harness's independent KKT check (kkt_tol) then recomputes
# true per-problem optimality from the returned primal/dual, so the reported
# count is corrected to the same yardstick as the other solvers.
# ---------------------------------------------------------------------------

# juliacall is probed with find_spec (no import); the Julia runtime is started
# lazily inside CuClarabelBatchedSolver, exactly as in the single-QP wrapper.
_CUCLARABEL_AVAILABLE = _importlib_util.find_spec("juliacall") is not None


def _clarabel_member_stack(P_csr, A_eq, b_eq, G_csr, h_l, h_u, x_l, x_u, n):
    """Build one batch member's Clarabel cone form, dropping infinite rows.

    Returns ``(A_i, b_i, zero_dim, nn_rows)``:
      * ``A_i`` (CSR) and ``b_i`` -- the stacked  [A_eq; finite nonneg rows].
      * ``zero_dim`` -- number of equality (zero-cone) rows.
      * ``nn_rows`` -- ordered ``(side, orig_row)`` per non-negative row, where
        ``side`` is 'u'/'l'/'xu'/'xl'; used to scatter the dual back per side.
    """
    blocks, b_parts, nn_rows = [], [], []

    if A_eq is not None and A_eq.shape[0] > 0:
        blocks.append(A_eq)
        b_parts.append(b_eq)
        zero_dim = A_eq.shape[0]
    else:
        zero_dim = 0

    def _add_ineq(bound, sign, side):
        idx = np.flatnonzero(np.isfinite(bound))
        if idx.size:
            blocks.append(sign * G_csr[idx])
            b_parts.append(sign * np.asarray(bound, dtype=np.float64)[idx])
            nn_rows.extend(((side, int(j)) for j in idx))

    if G_csr is not None and h_u is not None:
        _add_ineq(h_u, 1.0, 'u')
    if G_csr is not None and h_l is not None:
        _add_ineq(h_l, -1.0, 'l')

    eye = None
    for bound, sign, side in ((x_u, 1.0, 'xu'), (x_l, -1.0, 'xl')):
        if bound is None:
            continue
        idx = np.flatnonzero(np.isfinite(bound))
        if not idx.size:
            continue
        if eye is None:
            eye = sp.identity(n, format='csr', dtype=np.float64)
        blocks.append(sign * eye[idx])
        b_parts.append(sign * np.asarray(bound, dtype=np.float64)[idx])
        nn_rows.extend(((side, int(j)) for j in idx))

    if blocks:
        A_i = sp.vstack(blocks, format='csr')
        b_i = np.concatenate(b_parts)
    else:
        A_i = sp.csr_matrix((0, n), dtype=np.float64)
        b_i = np.zeros(0, dtype=np.float64)
    return A_i, b_i, zero_dim, nn_rows


class CuClarabelBatchedSolver(BatchedQPSolver):
    """cuClarabel run on a batch by solving one block-diagonal mega-QP.

    Requires Clarabel.jl + CUDA.jl + CUDA.CUSPARSE in the Julia environment and
    libcudss at runtime; juliacall bridges Python -> Julia.
    """

    # Class-level cache shared by all instances in this process: the Julia
    # runtime, the ``using Clarabel/CUDA`` load and the PythonExt handle are
    # built once (a fresh solver per benchmark cell would otherwise re-run the
    # Julia init inside its timed setup()).
    _jl_initialized = False
    _pyext = None

    @property
    def name(self) -> str:
        return "cuclarabel"

    @classmethod
    def _init_julia(cls):
        if cls._jl_initialized:
            return
        from juliacall import Main as jl
        jl.seval("using Clarabel, LinearAlgebra, SparseArrays")
        jl.seval("using CUDA, CUDA.CUSPARSE")
        cls._pyext = jl.Base.get_extension(jl.Clarabel, jl.Symbol("PythonExt"))
        if cls._pyext is None:
            raise RuntimeError(
                "Clarabel.PythonExt extension not loaded -- make sure your "
                "Clarabel.jl version supports the Python CUDA bridge.")
        cls._jl_initialized = True

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _CUCLARABEL_AVAILABLE:
            raise ImportError("juliacall is required for CuClarabelBatchedSolver")

        self._data = data
        ds = _piqp_native_data(data)   # shared-pattern sparse view
        B, n, m, p = ds.B, ds.n, ds.m, ds.p
        self._B, self._n, self._m, self._p = B, n, m, p

        # Which constraint sides exist for the whole batch (shapes mirror
        # _alloc_piqp_outputs); absent sides stay None in the result.
        self._has_eq = p > 0
        self._has_gu = ds.G is not None and ds.h_u is not None
        self._has_gl = ds.G is not None and ds.h_l is not None
        self._has_xu = ds.x_u is not None
        self._has_xl = ds.x_l is not None

        def _row(v, i):
            return None if v is None else np.asarray(v[i], dtype=np.float64)

        P_blocks, A_blocks, b_parts = [], [], []
        zero_dims = np.empty(B, dtype=np.int64)
        nn_dims = np.empty(B, dtype=np.int64)
        self._nn_rows = []   # per-member ordered (side, orig_row) list

        for i in range(B):
            P_i = ds.P.to_scipy_csc(i).tocsr().astype(np.float64)   # full symmetric
            A_eq_i = ds.A.to_scipy_csc(i).tocsr().astype(np.float64) if ds.A is not None else None
            G_i = ds.G.to_scipy_csc(i).tocsr().astype(np.float64) if ds.G is not None else None
            A_i, b_i, zd, nn_rows = _clarabel_member_stack(
                P_i, A_eq_i, _row(ds.b, i), G_i,
                _row(ds.h_l, i), _row(ds.h_u, i),
                _row(ds.x_l, i), _row(ds.x_u, i), n)
            P_blocks.append(P_i)
            A_blocks.append(A_i)
            b_parts.append(b_i)
            zero_dims[i] = zd
            nn_dims[i] = len(nn_rows)
            self._nn_rows.append(nn_rows)

        P_big = sp.block_diag(P_blocks, format="csr").astype(np.float64)
        A_big = sp.block_diag(A_blocks, format="csr").astype(np.float64)
        q_big = np.ascontiguousarray(ds.c, dtype=np.float64).reshape(-1)
        b_big = np.concatenate(b_parts) if b_parts else np.zeros(0, dtype=np.float64)
        self._zero_dims = zero_dims
        self._nn_dims = nn_dims

        # Group the cones. The block_diag stack lays the rows out per member as
        # [Zero_0, Nonneg_0, Zero_1, Nonneg_1, ...], which forces a 2*B-long
        # cone list. Clarabel's CompositeCone walks that list on the host every
        # IPM iteration, so per-iteration cost grew linearly with the batch
        # size B. Reorder the rows into two contiguous blocks
        # [all Zero rows ; all Nonneg rows] so a single ZeroConeT plus a single
        # NonnegativeConeT covers the whole batch (O(1) cones). This is a pure
        # row permutation: it changes neither the problem nor the block-diagonal
        # KKT structure, and the dual is un-permuted in _collect_result so the
        # per-member unpacking there is reused verbatim.
        total_zero = int(zero_dims.sum())
        total_nn = int(nn_dims.sum())
        row_perm = np.empty(total_zero + total_nn, dtype=np.int64)
        orig_off = 0
        zpos = 0
        npos = total_zero
        for i in range(B):
            zd = int(zero_dims[i])
            nd = int(nn_dims[i])
            row_perm[zpos:zpos + zd] = np.arange(orig_off, orig_off + zd)
            zpos += zd
            orig_off += zd
            row_perm[npos:npos + nd] = np.arange(orig_off, orig_off + nd)
            npos += nd
            orig_off += nd
        A_big = A_big[row_perm]
        b_big = b_big[row_perm]
        self._row_perm = row_perm
        self._total_zero = total_zero
        self._total_nn = total_nn

        def _to_gpu_csr(M):
            G = gpu_csr_matrix(M)
            G.indices = G.indices.astype(cp.int32)
            G.indptr = G.indptr.astype(cp.int32)
            G.data = cp.ascontiguousarray(G.data, dtype=cp.float64)
            return G

        self._Pgpu = _to_gpu_csr(P_big)
        self._Agpu = _to_gpu_csr(A_big)
        self._qgpu = cp.ascontiguousarray(cp.asarray(q_big, dtype=cp.float64))
        self._bgpu = cp.ascontiguousarray(cp.asarray(b_big, dtype=cp.float64))

    @nvtx.annotate("cuclarabel::setup", color=SOLVER_COLORS.get("cuclarabel", "red"))
    def setup(self) -> None:
        self._init_julia()
        from juliacall import Main as jl
        pyext = self._pyext
        N = self._B * self._n

        if self._Pgpu.nnz != 0:
            jl.P = pyext.cupy_to_cucsrmat(
                jl.Float64,
                int(self._Pgpu.data.data.ptr),
                int(self._Pgpu.indices.data.ptr),
                int(self._Pgpu.indptr.data.ptr),
                self._Pgpu.shape[0], self._Pgpu.shape[1], self._Pgpu.nnz)
        else:
            jl.seval(f"P = CuSparseMatrixCSR(sparse(Float64[], Float64[], "
                     f"Float64[], {N}, {N}))")

        jl.q = pyext.cupy_to_cuvector(
            jl.Float64, int(self._qgpu.data.ptr), self._qgpu.size)
        jl.A = pyext.cupy_to_cucsrmat(
            jl.Float64,
            int(self._Agpu.data.data.ptr),
            int(self._Agpu.indices.data.ptr),
            int(self._Agpu.indptr.data.ptr),
            self._Agpu.shape[0], self._Agpu.shape[1], self._Agpu.nnz)
        jl.b = pyext.cupy_to_cuvector(
            jl.Float64, int(self._bgpu.data.ptr), self._bgpu.size)

        # Two grouped cones (see the row reordering in _prepare_data): the rows
        # are laid out [all Zero ; all Nonneg], so one ZeroConeT plus one
        # NonnegativeConeT covers the whole batch -- O(1) cones rather than the
        # O(B)-long list whose host-side bookkeeping made each IPM iteration
        # scale linearly with B.
        jl.seval(f"""
            cones = Clarabel.SupportedCone[]
            {self._total_zero} > 0 && push!(cones, Clarabel.ZeroConeT({self._total_zero}))
            {self._total_nn} > 0 && push!(cones, Clarabel.NonnegativeConeT({self._total_nn}))
        """)

        jl.seval(f"""
            settings = Clarabel.Settings(
                direct_solve_method = :cudss,
                tol_gap_abs = {self.tol_abs},
                tol_gap_rel = {self.tol_rel},
                tol_feas    = {self.tol_abs},
                max_iter    = {self.max_iter},
                verbose     = false,
            )
            solver = Clarabel.Solver(settings)
            solver = Clarabel.setup!(solver, P, q, A, b, cones)
        """)

    @nvtx.annotate("cuclarabel::solve", color=SOLVER_COLORS.get("cuclarabel", "red"))
    def solve(self) -> None:
        from juliacall import Main as jl
        # Clarabel.jl + CUDA.jl run on Julia's own CUDA stream; solve! returns
        # once kernels are queued, so an explicit CUDA.synchronize() from Julia
        # is needed for the timed window to cover the actual GPU work. The
        # trailing CuPy sync is kept for symmetry.
        jl.seval("Clarabel.solve!(solver); CUDA.synchronize()")
        cp.cuda.Device(0).synchronize()

    def _collect_result(self) -> BatchedQPResult:
        from juliacall import Main as jl
        B, n, m, p = self._B, self._n, self._m, self._p

        x = np.asarray(jl.seval("Array(solver.solution.x)"),
                       dtype=np.float64).reshape(B, n)
        z = np.asarray(jl.seval("Array(solver.solution.z)"),
                       dtype=np.float64).ravel()
        # The solver returns z in grouped-cone order [all Zero ; all Nonneg];
        # scatter it back to the original per-member [Zero_i; Nonneg_i] order so
        # the block-by-block unpacking below lines up unchanged.
        z_orig = np.empty_like(z)
        z_orig[self._row_perm] = z
        z = z_orig
        status = str(jl.seval("string(solver.solution.status)"))
        n_iter = int(jl.seval("solver.solution.iterations"))
        solved = ("solved" in status.lower())

        # Pre-allocate the per-side dual blocks that exist for this batch.
        y = np.zeros((B, p)) if self._has_eq else None
        z_u = np.zeros((B, m)) if self._has_gu else None
        z_l = np.zeros((B, m)) if self._has_gl else None
        z_xu = np.zeros((B, n)) if self._has_xu else None
        z_xl = np.zeros((B, n)) if self._has_xl else None
        side_to_arr = {"u": z_u, "l": z_l, "xu": z_xu, "xl": z_xl}

        # Walk the conic dual block by block, in the same [Zero_i; Nonneg_i]
        # order the cones were built. Clarabel's nonneg dual is already the
        # canonical nonnegative multiplier for each side (no sign flip): the
        # lower sides were encoded as -G x <= -h_l / -x <= -x_l, so their dual
        # is z_l / z_xl directly.
        off = 0
        for i in range(B):
            zd = int(self._zero_dims[i])
            if y is not None and zd:
                y[i] = z[off:off + zd]
            off += zd
            nd = int(self._nn_dims[i])
            nn = z[off:off + nd]
            off += nd
            for k, (side, row) in enumerate(self._nn_rows[i]):
                arr = side_to_arr[side]
                if arr is not None:
                    arr[i, row] = nn[k]

        # One mega-solve -> one status shared by every member. The harness
        # KKT check (when enabled) overrides these per-problem counts.
        idx_bad = [] if solved else list(range(B))
        return BatchedQPResult(
            x=x,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B if solved else 0,
            n_terminated=B if solved else 0,
            total=B,
            solver_name=self.name,
            index_nonoptimal=idx_bad,
            index_unterminated=idx_bad,
            n_iter_max=n_iter,
            y=y, z_u=z_u, z_l=z_l, z_xu=z_xu, z_xl=z_xl,
        )

    def teardown(self) -> None:
        """Release the GPU memory held by the Julia/CUDA/cuDSS solve.

        cuClarabel runs inside a persistent Julia runtime, so the stacked
        problem matrices and the cuDSS factorization live in Julia globals that
        the usual Python-side GPU-pool cleanup cannot see. Without this, each
        batched solve strands several GB on the device; a batch-size sweep then
        accumulates that memory until the next (larger) solve runs out and the
        native CUDA/cuDSS code aborts the process. This clears those globals and
        forces a Julia garbage collection plus a CUDA memory reclaim, so every
        run starts from a clean device. Safe to call even if the Julia runtime
        was never initialized (it is then a no-op).
        """
        if not type(self)._jl_initialized:
            return
        try:
            from juliacall import Main as jl
            jl.seval(
                "P = nothing; q = nothing; A = nothing; b = nothing; "
                "cones = nothing; settings = nothing; solver = nothing; "
                "GC.gc(); CUDA.reclaim()")
        except Exception:
            pass
        # Drop the Python-side GPU CSR / vector handles so their CuPy pool
        # blocks are freed by the caller's pool cleanup.
        self._Pgpu = self._Agpu = self._qgpu = self._bgpu = None


# ---------------------------------------------------------------------------
# qoco-gpu run on a batch by solving one block-diagonal mega-QP.
#
# qoco-gpu (qoco built with algebra='cuda') solves the conic QP
#     min 0.5 x^T P x + c^T x  s.t.  A x = b,  h - G x in K
# with K a non-negative orthant for plain QPs. Stacking the B problems as a
# block-diagonal mega-QP keeps the SAME row layout as the cuClarabel wrapper:
# the equality rows become the single big A/b equality block and every finite
# inequality / box row becomes one row of a single big non-negative orthant
# (l = total finite rows), so _clarabel_member_stack is reused verbatim.
#
# Unlike cuClarabel this wrapper hands scipy matrices straight to qoco (which
# performs its own host->device transfer inside the timed setup), wants only
# the upper triangle of P, and needs no per-member cone list -- one orthant of
# dimension l covers the whole batch.
#
# As with cuClarabel it is a single mega-solve, so qoco reports ONE status /
# iteration count for the whole batch; _collect_result reports it for every
# member and the harness's independent KKT check (kkt_tol) recomputes true
# per-problem optimality.
# ---------------------------------------------------------------------------


class QocoGpuBatchedSolver(BatchedQPSolver):
    """qoco-gpu run on a batch by solving one block-diagonal mega-QP.

    Requires the qoco wheel built with CUDA support (algebra='cuda') and
    libcudss on the runtime library path.
    """

    @property
    def name(self) -> str:
        return "qoco-gpu"

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _QOCO_AVAILABLE:
            raise ImportError("qoco is required for QocoGpuBatchedSolver")
        from qoco.interface import algebra_available
        if not algebra_available('cuda'):
            raise ImportError("qoco was not built with CUDA support")

        self._data = data
        ds = _piqp_native_data(data)   # shared-pattern sparse view
        B, n, m, p = ds.B, ds.n, ds.m, ds.p
        self._B, self._n, self._m, self._p = B, n, m, p

        # Which constraint sides exist for the whole batch (mirrors cuClarabel;
        # absent sides stay None in the result).
        self._has_eq = p > 0
        self._has_gu = ds.G is not None and ds.h_u is not None
        self._has_gl = ds.G is not None and ds.h_l is not None
        self._has_xu = ds.x_u is not None
        self._has_xl = ds.x_l is not None

        def _row(v, i):
            return None if v is None else np.asarray(v[i], dtype=np.float64)

        P_blocks, eq_blocks, b_parts, nn_blocks, h_parts = [], [], [], [], []
        zero_dims = np.empty(B, dtype=np.int64)
        nn_dims = np.empty(B, dtype=np.int64)
        self._nn_rows = []   # per-member ordered (side, orig_row) list

        for i in range(B):
            P_i = ds.P.to_scipy_csc(i).tocsr().astype(np.float64)   # full symmetric
            A_eq_i = ds.A.to_scipy_csc(i).tocsr().astype(np.float64) if ds.A is not None else None
            G_i = ds.G.to_scipy_csc(i).tocsr().astype(np.float64) if ds.G is not None else None
            # Reuse the cuClarabel member stack; A_i = [A_eq; finite nonneg rows].
            A_i, b_i, zd, nn_rows = _clarabel_member_stack(
                P_i, A_eq_i, _row(ds.b, i), G_i,
                _row(ds.h_l, i), _row(ds.h_u, i),
                _row(ds.x_l, i), _row(ds.x_u, i), n)
            P_blocks.append(P_i)
            # Split the equality (zero-cone) rows from the non-negative rows:
            # qoco keeps them in separate A/b and G/h arguments.
            eq_blocks.append(A_i[:zd])
            b_parts.append(b_i[:zd])
            nn_blocks.append(A_i[zd:])
            h_parts.append(b_i[zd:])
            zero_dims[i] = zd
            nn_dims[i] = len(nn_rows)
            self._nn_rows.append(nn_rows)

        self._zero_dims = zero_dims
        self._nn_dims = nn_dims
        self._n_big = B * n
        self._p_big = int(zero_dims.sum())
        self._m_big = int(nn_dims.sum())

        # qoco wants only the upper triangle of P (csc).
        self._P = sp.triu(
            sp.block_diag(P_blocks, format='csc'), format='csc').astype(np.float64)
        self._c = np.ascontiguousarray(ds.c, dtype=np.float64).reshape(-1)

        if self._p_big:
            self._A = sp.block_diag(eq_blocks, format='csc').astype(np.float64)
            self._b = np.concatenate(b_parts)
        else:
            self._A = None
            self._b = None

        if self._m_big:
            self._G = sp.block_diag(nn_blocks, format='csc').astype(np.float64)
            self._h = np.concatenate(h_parts)
        else:
            self._G = None
            self._h = None

    @nvtx.annotate("qoco-gpu::setup", color=SOLVER_COLORS["qoco-gpu"])
    def setup(self) -> None:
        import qoco
        self._solver = qoco.QOCO(algebra='cuda')
        # qoco.setup is positional (see qoco-gpu-benchmarks/solvers.py): the
        # single non-negative orthant has dimension l = m_big, nsoc = 0.
        self._solver.setup(
            self._n_big, self._m_big, self._p_big,
            self._P, self._c,
            self._A, self._b,
            self._G, self._h,
            self._m_big,    # l: nonneg orthant dim (all finite rows)
            0,              # nsoc
            None,           # q (SOC dims)
            abstol=self.tol_abs, reltol=self.tol_rel,
            max_iters=self.max_iter,
            verbose=False,
        )

    @nvtx.annotate("qoco-gpu::solve", color=SOLVER_COLORS["qoco-gpu"])
    def solve(self) -> None:
        self._last = self._solver.solve()
        # qoco-gpu queues work on the device; sync so the timed window covers
        # the actual GPU solve (mirrors the cuClarabel wrapper).
        cp.cuda.Device(0).synchronize()

    def _collect_result(self) -> BatchedQPResult:
        r = self._last
        B, n, m, p = self._B, self._n, self._m, self._p

        x = np.asarray(r.x, dtype=np.float64).reshape(B, n)
        status = str(r.status)
        n_iter = int(r.iters)
        solved = ("solved" in status.lower())

        # qoco reports the equality dual (y, aligned with A) and the cone dual
        # (z, aligned with the stacked non-negative rows), both in canonical
        # non-negative sign -- the lower sides were encoded as -G / -I rows so
        # their dual is z_l / z_xl directly (no sign flip), exactly as in the
        # cuClarabel wrapper.
        y_full = np.asarray(getattr(r, 'y', None), dtype=np.float64).ravel() \
            if (self._has_eq and getattr(r, 'y', None) is not None) else None
        z_full = np.asarray(getattr(r, 'z', None), dtype=np.float64).ravel() \
            if getattr(r, 'z', None) is not None else None

        y = np.zeros((B, p)) if self._has_eq else None
        z_u = np.zeros((B, m)) if self._has_gu else None
        z_l = np.zeros((B, m)) if self._has_gl else None
        z_xu = np.zeros((B, n)) if self._has_xu else None
        z_xl = np.zeros((B, n)) if self._has_xl else None
        side_to_arr = {"u": z_u, "l": z_l, "xu": z_xu, "xl": z_xl}

        # Walk the equality block and the non-negative block independently:
        # qoco keeps the two duals in separate y / z arrays (cuClarabel
        # interleaves them in one conic dual), so the offsets are separate.
        y_off = 0
        z_off = 0
        for i in range(B):
            zd = int(self._zero_dims[i])
            if y is not None and zd and y_full is not None:
                y[i] = y_full[y_off:y_off + zd]
            y_off += zd
            nd = int(self._nn_dims[i])
            if z_full is not None:
                nn = z_full[z_off:z_off + nd]
                for k, (side, row) in enumerate(self._nn_rows[i]):
                    arr = side_to_arr[side]
                    if arr is not None:
                        arr[i, row] = nn[k]
            z_off += nd

        # One mega-solve -> one status shared by every member. The harness
        # KKT check (when enabled) overrides these per-problem counts.
        idx_bad = [] if solved else list(range(B))
        return BatchedQPResult(
            x=x,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B if solved else 0,
            n_terminated=B if solved else 0,
            total=B,
            solver_name=self.name,
            index_nonoptimal=idx_bad,
            index_unterminated=idx_bad,
            n_iter_max=n_iter,
            y=y, z_u=z_u, z_l=z_l, z_xu=z_xu, z_xl=z_xl,
        )
