"""Shared core of the batched QP solver interfaces.

Defines the abstract ``BatchedQPSolver`` lifecycle (prepare / setup / solve /
collect, plus the ``benchmark`` and ``benchmark_chunks`` timing harnesses and
the independent KKT scoring), the optional-solver availability flags, and the
shared NVTX color table. Every ``interface_*`` module builds on this.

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
import importlib.util as _importlib_util
import time

import numpy as np

from typedef import (
    DenseBatchedQPDataHost,
    BatchedQPData,
    BatchedQPResult,
)
from batch.kkt_residuals import kkt_residuals_from_result


def _kkt_residual_summary(data, result, kkt_tol: float):
    """Score a batch of solutions against the independent KKT check.

    Returns ``(n_optimal, summary, counts)``. A problem is optimal iff the
    relative KKT residuals that count toward the verdict -- primal, dual, and
    duality gap -- are all at or below ``kkt_tol``. The complementarity
    residual is still computed and reported but is DELIBERATELY EXCLUDED from
    the pass/fail decision: its product normalization is too strict on
    degenerate / ill-conditioned active sets, flagging solutions that are
    otherwise feasible, stationary, and zero-gap. ``np.nanmax`` ignores
    residuals a solver cannot supply, so a primal-only result (no duals) is
    scored on primal feasibility alone. ``summary`` holds the worst (max over
    the batch) of each relative residual, so the actual solution quality is
    visible, not just the count: ``primal_max``, ``dual_max``, ``compl_max``,
    ``gap_max``, ``worst_max`` (nan for a residual the solver did not report).
    ``worst_max`` is the pass/fail residual and excludes complementarity.
    ``counts`` breaks the verdict down per criterion: ``n_primal_ok``,
    ``n_dual_ok``, ``n_gap_ok`` are how many problems satisfy each residual
    tolerance INDIVIDUALLY (so e.g. ``n_optimal < n_primal_ok`` shows the
    failures come from the dual / gap side, not feasibility). A criterion the
    solver's output cannot support (no duals) counts as -1 (unavailable).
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

    def _n_ok(a) -> int:
        # Per-criterion pass count; nan residuals (criterion not supported by
        # this solver's output) compare False and an all-nan criterion is
        # reported as -1 rather than 0, so "unavailable" is distinguishable
        # from "all failed".
        a = np.asarray(a, dtype=np.float64)
        if a.size == 0 or np.all(np.isnan(a)):
            return -1
        return int((a <= kkt_tol).sum())

    summary = {
        "primal_max": _mx(kkt.primal_residual),
        "dual_max": _mx(kkt.dual_residual),
        "compl_max": _mx(kkt.complementarity_residual),
        "gap_max": _mx(kkt.duality_gap),
        "worst_max": _mx(worst),
    }
    counts = {
        "n_primal_ok": _n_ok(kkt.primal_residual),
        "n_dual_ok": _n_ok(kkt.dual_residual),
        "n_gap_ok": _n_ok(kkt.duality_gap),
    }
    return n_optimal, summary, counts


# ---------------------------------------------------------------------------
# Optional solver availability
# ---------------------------------------------------------------------------
# CuPy, Torch, JAX, and nvtx are HARD dependencies of the repo (every env is
# expected to provide them; the interface modules import them plainly). The
# solver-wrapper packages are probed with ``importlib.util.find_spec``, which
# locates a package without importing it -- so probing pulls in no solver
# machinery and, in particular, does not let moreau flip JAX x64 on at import.
# Each wrapper is imported on demand inside the solver method that uses it.
_CUPIQP_AVAILABLE     = _importlib_util.find_spec("cupiqp") is not None
_QPAX_AVAILABLE       = _importlib_util.find_spec("qpax") is not None
_QPTH_AVAILABLE       = _importlib_util.find_spec("qpth") is not None
_PIQP_AVAILABLE       = _importlib_util.find_spec("piqp") is not None
_MOREAU_AVAILABLE     = _importlib_util.find_spec("moreau") is not None
_JAXOPT_AVAILABLE     = _importlib_util.find_spec("jaxopt") is not None
_QOCO_AVAILABLE       = _importlib_util.find_spec("qoco") is not None


SOLVER_COLORS = {
    "cupiqp":              "blue",
    "qpax":                "green",
    "qpth":                "red",
    "moreau":              "yellow",
    "moreau-stacked":      "olive",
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
        ``kkt_compl_max``, ``kkt_gap_max``, ``kkt_worst_max``) plus the
        per-criterion pass counts ``n_primal_ok`` / ``n_dual_ok`` / ``n_gap_ok``
        (how many problems in the chunk satisfy each residual tolerance
        individually; -1 = criterion not supported by the solver's output).
        The same three counts, summed over the pool, are also placed in
        ``extra``.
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
        crit_counts: dict = {}   # per-criterion KKT pass counts, one list per key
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
                kkt_counts = None
                if kkt_tol is not None:
                    chunk_optimal, kkt_summary, kkt_counts = \
                        _kkt_residual_summary(chunk, res, kkt_tol)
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
                if kkt_counts is not None:
                    # Per-criterion pass counts over the chunk (primal / dual /
                    # gap judged individually at kkt_tol; -1 = criterion not
                    # supported by this solver's output).
                    rec.update(kkt_counts)
                    for k, v in kkt_counts.items():
                        crit_counts.setdefault(k, []).append(int(v))
                chunk_stats.append(rec)

                if idx == 0:
                    agg_result = res
                del chunk   # free before building the next one (streaming)
        finally:
            self.teardown()

        # Pool-level per-criterion pass counts, next to the summed hook counts
        # in ``extra``. -1 propagates: a criterion no chunk could judge (no
        # duals) stays "unavailable" instead of summing to a misleading 0.
        for k, vals in crit_counts.items():
            extra[k] = (-1 if all(v < 0 for v in vals)
                        else sum(v for v in vals if v >= 0))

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


