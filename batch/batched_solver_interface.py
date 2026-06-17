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
from dataclasses import dataclass
from typing import Optional, Union
from functools import partial
import importlib.util as _importlib_util
import time
import nvtx
import numpy as np
import scipy.sparse as sp_cpu
import cupy as cp
import torch
import jax
import jax.numpy as jnp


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


# ---------------------------------------------------------------------------
# JAX 64-bit policy
# ---------------------------------------------------------------------------
# JAX defaults to 32-bit arithmetic; 64-bit lives behind the global
# ``jax_enable_x64`` switch, which must be flipped before the first array is
# created. The switch is applied on demand -- only when a solver is actually
# asked for float64 -- so a float32 benchmark keeps JAX in its 32-bit mode.

def _ensure_jax_x64(enable: bool) -> None:
    """Turn JAX 64-bit mode on when a solver needs float64.

    Only ever switches x64 *on*. Once enabled it is left on for the rest of
    the process, since float32 arrays are still created with an explicit
    dtype and are unaffected by the global flag.
    """
    if enable and not bool(jax.config.read("jax_enable_x64")):
        jax.config.update("jax_enable_x64", True)


SOLVER_COLORS = {
    "cupiqp":              "blue",
    "qpax":                "green",
    "qpth":                "red",
    "moreau-torch":        "yellow",
    "moreau-torch-hacked": "orange",
    "moreau-jax":          "purple",
    "jaxopt":              "magenta",
}


# ---------------------------------------------------------------------------
# Sparse batched matrix container
# ---------------------------------------------------------------------------
@dataclass
class SparseMatBatch:
    """A batch of sparse matrices sharing one structural sparsity pattern.

    ``pattern`` is a scipy CSR carrying ``indices`` and ``indptr`` (and a
    placeholder values array that is ignored — the real per-batch values
    live in ``values``). ``values`` has shape ``(B, nnz)`` and is aligned
    to ``pattern.indices`` / ``pattern.indptr``: ``values[b, k]`` is the
    nonzero at the same CSR slot as ``pattern.data[k]``.

    This mirrors the layout that ``UniformBatchedCsrMatrix`` uses on the
    device, so converting to/from the cupiqp form is a one-shot transfer
    with no Python loop over batches.
    """
    pattern: sp_cpu.csr_matrix
    values: np.ndarray   # (B, nnz)

    @property
    def B(self) -> int:
        return self.values.shape[0]

    @property
    def nnz(self) -> int:
        return self.pattern.nnz

    @property
    def shape(self) -> tuple[int, int]:
        return self.pattern.shape


# ---------------------------------------------------------------------------
# Batched QP data — dense and sparse storage variants
# ---------------------------------------------------------------------------
@dataclass
class DenseBatchedQPData:
    """Batched QP data with dense numpy storage.

    Use ``to_sparse()`` to convert to ``SparseBatchedQPData`` when feeding
    a sparse-natural solver.
    """
    P: np.ndarray       # (B, n, n)
    c: np.ndarray       # (B, n)
    A: Optional[np.ndarray] = None   # (B, p, n)
    b: Optional[np.ndarray] = None   # (B, p)
    G: Optional[np.ndarray] = None   # (B, m, n)
    h_l: Optional[np.ndarray] = None # (B, m)
    h_u: Optional[np.ndarray] = None # (B, m)
    x_l: Optional[np.ndarray] = None # (B, n)
    x_u: Optional[np.ndarray] = None # (B, n)

    @property
    def B(self) -> int:
        return self.P.shape[0]

    @property
    def n(self) -> int:
        return self.P.shape[1]

    @property
    def p(self) -> int:
        return self.A.shape[1] if self.A is not None else 0

    @property
    def m(self) -> int:
        return self.G.shape[1] if self.G is not None else 0

    def to_sparse(self) -> "SparseBatchedQPData":
        """Build a ``SparseBatchedQPData`` view: master CSR pattern from
        problem 0, per-batch values gathered by direct dense indexing."""
        return SparseBatchedQPData(
            P=_extract_sparse_batch(self.P),
            c=self.c,
            A=_extract_sparse_batch(self.A) if self.A is not None else None,
            b=self.b,
            G=_extract_sparse_batch(self.G) if self.G is not None else None,
            h_l=self.h_l, h_u=self.h_u,
            x_l=self.x_l, x_u=self.x_u,
        )


@dataclass
class SparseBatchedQPData:
    """Batched QP data with sparse matrix storage (shared sparsity per matrix).

    ``P``, ``A``, ``G`` are ``SparseMatBatch`` (pattern + per-batch values).
    Vectors stay dense — they have no useful sparsity.
    """
    P: SparseMatBatch                          # (n, n) pattern + (B, nnz) values
    c: np.ndarray                              # (B, n)
    A: Optional[SparseMatBatch] = None         # (p, n) pattern + (B, A_nnz) values
    b: Optional[np.ndarray] = None             # (B, p)
    G: Optional[SparseMatBatch] = None         # (m, n) pattern + (B, G_nnz) values
    h_l: Optional[np.ndarray] = None           # (B, m)
    h_u: Optional[np.ndarray] = None           # (B, m)
    x_l: Optional[np.ndarray] = None           # (B, n)
    x_u: Optional[np.ndarray] = None           # (B, n)

    @property
    def B(self) -> int:
        return self.P.B

    @property
    def n(self) -> int:
        return self.P.shape[1]

    @property
    def p(self) -> int:
        return self.A.shape[0] if self.A is not None else 0

    @property
    def m(self) -> int:
        return self.G.shape[0] if self.G is not None else 0

    def to_dense(self) -> "DenseBatchedQPData":
        """Materialize ``(B, m, n)`` dense ndarrays by scattering values
        back into zero-initialized buffers at the master CSR positions."""
        return DenseBatchedQPData(
            P=_densify_sparse_batch(self.P),
            c=self.c,
            A=_densify_sparse_batch(self.A) if self.A is not None else None,
            b=self.b,
            G=_densify_sparse_batch(self.G) if self.G is not None else None,
            h_l=self.h_l, h_u=self.h_u,
            x_l=self.x_l, x_u=self.x_u,
        )


def _extract_sparse_batch(arr_3d: np.ndarray) -> SparseMatBatch:
    """Build a ``SparseMatBatch`` from a ``(B, m, n)`` dense ndarray.

    The master sparsity pattern is the *union* of per-batch nonzero patterns:
    position ``(r, c)`` is included iff at least one batch element has a
    nonzero there. This is what scipy's ``csr_matrix(dense)`` would produce
    if you fed it the element-wise-OR of the absolute values — every
    nonzero in any batch is preserved, every shared structural zero (a
    position where *all* batches are zero) is dropped. Then per-batch
    values at the master positions are gathered in one vectorized step.

    Robustness: this avoids the "batch 0 happens to have a zero where batch
    1 has a nonzero" silent-corruption case. If you already have a known
    structural pattern (e.g. from a sparse problem builder), construct the
    ``SparseMatBatch`` directly instead of round-tripping through dense.
    """
    B, m, n = arr_3d.shape
    # (m, n) bool: True iff any batch has a nonzero at (r, c).
    mask = np.any(arr_3d != 0.0, axis=0)
    rows, cols = np.nonzero(mask)   # both already in row-major order
    # Build a canonical CSR (indices sorted within each row by construction).
    indptr = np.zeros(m + 1, dtype=np.int32)
    np.add.at(indptr, rows + 1, 1)
    indptr = np.cumsum(indptr).astype(np.int32)
    indices = cols.astype(np.int32)
    # The template's .data field is a placeholder. Real per-batch values
    # live in ``values`` below — consumers only read pattern.indices /
    # pattern.indptr / pattern.shape from the template.
    template = sp_cpu.csr_matrix(
        (np.zeros(len(cols), dtype=arr_3d.dtype), indices, indptr),
        shape=(m, n),
    )
    values = arr_3d[:, rows, cols]   # (B, nnz)
    return SparseMatBatch(pattern=template, values=values)


def _densify_sparse_batch(sp_mat: SparseMatBatch) -> np.ndarray:
    """Materialize a ``(B, m, n)`` dense ndarray from a ``SparseMatBatch``."""
    m, n = sp_mat.shape
    rows = np.repeat(
        np.arange(m, dtype=np.int64), np.diff(sp_mat.pattern.indptr),
    )
    cols = sp_mat.pattern.indices
    out = np.zeros((sp_mat.B, m, n), dtype=sp_mat.values.dtype)
    out[:, rows, cols] = sp_mat.values
    return out


# Backward-compatibility alias. The original ``BatchedQPData`` name was
# always dense-only; existing benchmark scripts construct via this alias.
# New sparse-native benchmarks should construct ``SparseBatchedQPData``
# directly.
BatchedQPData = DenseBatchedQPData


@dataclass
class BatchedQPResult:
    """Unified result from batched QP solve."""
    x: np.ndarray            # (B, n) primal solution
    setup_time_ms: float     # median wall-clock time for setup in ms
    solve_time_ms: float     # median wall-clock time for solve in ms
    solve_times_all: list    # all individual solve times in ms (excluding warmup)
    n_optimal: int           # problems with an acceptable primal optimum; -1 if unavailable
    n_terminated: int        # problems with any recognized terminal status; -1 if unavailable
    total: int               # total number of problems
    index_nonoptimal: list[int]   # problems without an acceptable primal optimum
    index_unterminated: list[int] # problems with no recognized terminal status
    solver_name: str         # name of the solver
    n_iter_max: int = -1     # max iteration count over the batch; -1 if solver does not expose it

    @property
    def solve_time_std(self) -> float:
        """Standard deviation of solve times in ms."""
        return float(np.std(self.solve_times_all)) if self.solve_times_all else 0.0

    @property
    def solve_time_stderr(self) -> float:
        """Standard error of the mean of solve times in ms."""
        n = len(self.solve_times_all)
        return float(np.std(self.solve_times_all) / np.sqrt(n)) if n > 0 else 0.0

    @property
    def n_solved(self) -> int:
        """Backward-compatible alias for callers expecting primal optima."""
        return self.n_optimal

    @property
    def index_unsolved(self) -> list[int]:
        """Backward-compatible alias for problems without a primal optimum."""
        return self.index_nonoptimal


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

    def benchmark(self, data: BatchedQPData, n_repeats: int = 5) -> BatchedQPResult:
        """Time setup once and solve over n_repeats, return median.

        ``_prepare_data`` runs once before timing. ``setup()`` runs once
        (timed — includes any first-call JIT / symbolic-analysis cost).
        The first solve is a warm-up and excluded; the remaining
        ``n_repeats`` solves are timed. ``_collect_result`` runs once at
        the end, outside the timed window.
        """
        self._prepare_data(data)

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
        result.setup_time_ms = setup_time_ms
        result.solve_time_ms = float(np.median(solve_times))
        result.solve_times_all = solve_times
        return result


# ======================================================================
# cuPIQP
# ======================================================================

# cuPIQP backend KKT solver -> cupiqp solver-class name. The classes are
# resolved from the cupiqp module lazily in setup() via getattr.
_CUPIQP_BACKENDS = {
    'dense_cholesky':            'DenseSolver',
    'sparse_ldlt':               'SparseSolver',
    'multistage_block_cholesky': 'MultistageSolver',
}


class CupiqpBatchedSolverBase(BatchedQPSolver):
    """Base class for cuPIQP batched solvers (GPU, CuPy).

    Subclasses must implement ``_to_native()`` and set ``_kkt_solver``.
    """
    _kkt_solver: str  # set by subclass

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
        import cupiqp
        solver_cls = getattr(cupiqp, _CUPIQP_BACKENDS[self._kkt_solver])
        self._solver = solver_cls(dtype=self.dtype)
        self._solver.settings.preconditioner_iter = 10
        self._solver.settings.max_iter = self.max_iter
        self._solver.settings.eps_abs = self.tol_abs
        self._solver.settings.verbose = False
        self._solver.setup(**self._setup_kwargs)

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
        return BatchedQPResult(
            x=cp.asnumpy(self._solver.result.x),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],  # filled by benchmark()
            n_optimal=len(status_np) - len(idx_nonoptimal),
            n_terminated=len(status_np) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal, index_unterminated=idx_unterminated,
            n_iter_max=int(self._solver.result.info.iter.max()),
        )


class CupiqpDenseBatchedSolver(CupiqpBatchedSolverBase):
    """cuPIQP with dense Cholesky backend."""
    _kkt_solver = 'dense_cholesky'

    @property
    def name(self) -> str:
        return "cupiqp-dense"

    def _to_native(self, data: DenseBatchedQPData) -> dict:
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
    """cuPIQP with sparse direct backend.

    Consumes ``SparseBatchedQPData`` natively. If given a ``DenseBatchedQPData``
    it canonicalizes to sparse first via ``to_sparse()`` — runs outside the
    timed window in ``_prepare_data``, so the conversion cost is visible to
    the caller but not counted as solve time.
    """
    _kkt_solver = 'sparse_ldlt'

    @property
    def name(self) -> str:
        return "cupiqp-sparse"

    @staticmethod
    def _pack(sp_mat: SparseMatBatch) -> "UniformBatchedCsrMatrix":
        """Wrap a ``SparseMatBatch`` as a ``UniformBatchedCsrMatrix`` on device.

        Two H2D copies — indices/indptr and the ``(B, nnz)`` values block —
        no Python loop over batches, no per-batch CSR object construction.
        """
        from cupiqp import UniformBatchedCsrMatrix
        return UniformBatchedCsrMatrix(
            batch_size=sp_mat.B,
            indices=cp.asarray(sp_mat.pattern.indices, dtype=cp.int32),
            indptr=cp.asarray(sp_mat.pattern.indptr, dtype=cp.int32),
            data=cp.asarray(sp_mat.values),
            shape=sp_mat.shape,
        )

    def _to_native(
        self, data: Union[DenseBatchedQPData, SparseBatchedQPData],
    ) -> dict:
        if isinstance(data, DenseBatchedQPData):
            data = data.to_sparse()
        return dict(
            P=self._pack(data.P),
            c=cp.array(data.c),
            A=self._pack(data.A) if data.A is not None else None,
            b=cp.array(data.b) if data.b is not None else None,
            G=self._pack(data.G) if data.G is not None else None,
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

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _QPAX_AVAILABLE:
            raise ImportError("qpax is required for QpaxBatchedSolver")
        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m

        if self.dtype == "float64":
            _ensure_jax_x64(True)
        jdtype = jnp.float64 if self.dtype == "float64" else jnp.float32

        self._Ps = jnp.array(data.P, dtype=jdtype)
        self._cs = jnp.array(data.c, dtype=jdtype)

        # qpax uses: Ax = b, Gx <= h (one-sided inequality)
        # Convert cuPIQP format to qpax format:
        #   equality: A, b passed directly
        #   h_l <= Gx <= h_u  →  Gx <= h_u  AND  -Gx <= -h_l  (stack both)
        #   x_l <= x <= x_u   →  -Ix <= -x_l AND  Ix <= x_u    (stack both)

        if p > 0:
            self._As = jnp.array(data.A, dtype=jdtype)
            self._bs = jnp.array(data.b, dtype=jdtype)
        else:
            self._As = jnp.zeros((B, 0, n), dtype=jdtype)
            self._bs = jnp.zeros((B, 0), dtype=jdtype)

        G_parts = []
        h_parts = []

        # Installed qpax converts each infinite upper bound to the boundary
        # row ``0 <= 0`` internally. That row is feasible but has no strictly
        # interior slack, which is an artificial degeneracy for its PDIP
        # method. Drop vacuous one-sided rows before converting to JAX. The
        # fixed-shape vmapped solve requires the finite-bound mask to be the
        # same in every batch member.
        def _append_finite_rows(mat, bound, sign=1.0):
            finite = np.isfinite(bound)
            if not np.all(finite == finite[0]):
                raise ValueError(
                    "qpax batching requires a uniform finite-bound pattern "
                    "when filtering infinite inequalities."
                )
            mask = finite[0]
            if np.any(mask):
                G_parts.append(sign * jnp.array(mat[:, mask, :], dtype=jdtype))
                h_parts.append(sign * jnp.array(bound[:, mask], dtype=jdtype))

        if data.G is not None and data.h_u is not None:
            _append_finite_rows(data.G, data.h_u)
        if data.G is not None and data.h_l is not None:
            _append_finite_rows(data.G, data.h_l, sign=-1.0)
        if data.x_u is not None:
            eye_b = np.broadcast_to(np.eye(n, dtype=data.x_u.dtype), (B, n, n))
            _append_finite_rows(eye_b, data.x_u)
        if data.x_l is not None:
            eye_b = np.broadcast_to(np.eye(n, dtype=data.x_l.dtype), (B, n, n))
            _append_finite_rows(eye_b, data.x_l, sign=-1.0)

        if G_parts:
            self._Gs = jnp.concatenate(G_parts, axis=1)
            self._hs = jnp.concatenate(h_parts, axis=1)
        else:
            self._Gs = jnp.zeros((B, 0, n), dtype=jdtype)
            self._hs = jnp.zeros((B, 0), dtype=jdtype)

    @nvtx.annotate("qpax::setup", color=SOLVER_COLORS["qpax"])
    def setup(self) -> None:
        import qpax
        # Pin the explicit predictor-corrector PDIP backend (qpax >= 0.x exposes
        # ``backend='e'`` explicit and ``backend='i'`` implicit; default is 'e',
        # but we pin it so an upstream default flip cannot silently switch us
        # to the implicit retraction-manifold path).
        solve_fn = partial(qpax.solve_qp, backend="e",
                           solver_tol=self.tol_abs, max_iter=self.max_iter)
        self._batch_solve = jax.jit(jax.vmap(solve_fn, in_axes=(0, 0, 0, 0, 0, 0)))

    @nvtx.annotate("qpax::solve", color=SOLVER_COLORS["qpax"])
    def solve(self) -> None:
        xs, _, _, _, converged, pdip_iter = self._batch_solve(
            self._Ps, self._cs, self._As, self._bs, self._Gs, self._hs)
        xs.block_until_ready()
        self._last_xs        = xs
        self._last_converged = converged
        self._last_iters     = pdip_iter

    def _collect_result(self) -> BatchedQPResult:
        converged_np = np.asarray(self._last_converged)
        return BatchedQPResult(
            x=np.asarray(self._last_xs),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=int(converged_np.sum()), n_terminated=int(converged_np.sum()),
            total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=[i for i, c in enumerate(converged_np) if not c],
            index_unterminated=[i for i, c in enumerate(converged_np) if not c],
            n_iter_max=int(self._last_iters.max()),
        )


# ======================================================================
# qpth
# ======================================================================

class QpthBatchedSolver(BatchedQPSolver):
    """qpth batched solver (GPU, PyTorch)."""

    @property
    def name(self) -> str:
        return "qpth"

    def _prepare_data(self, data: BatchedQPData) -> None:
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
# PIQP (CPU, single-thread reference — the proximal IPM cuPIQP is based on)
# ======================================================================

class PiqpSparseCpuBatchedSolver(BatchedQPSolver):
    """PIQP sparse LDLᵀ solver on the CPU, **single-threaded**, looping over
    the batch sequentially.

    This is the reference point for the GPU batched solvers: the same
    proximal interior-point algorithm cuPIQP implements, but solving the B
    problems one at a time on one CPU thread. It is *slow* by construction
    (no batching, no GPU), so only run it at small batch sizes.

    Threads are pinned to 1 via ``threadpoolctl`` around the setup/solve
    loops so the comparison is honestly single-threaded regardless of the
    ambient OpenMP / BLAS thread pool.
    """

    @property
    def name(self) -> str:
        return "piqp-cpu"

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _PIQP_AVAILABLE:
            raise ImportError("piqp is required for PiqpSparseCpuBatchedSolver")
        self._data = data
        B = data.B

        def _csc(arr_i):
            return sp_cpu.csc_matrix(arr_i) if arr_i is not None else None

        # Pre-build per-problem CSC blocks + vectors (NOT timed).
        self._probs = []
        for i in range(B):
            self._probs.append(dict(
                P=sp_cpu.csc_matrix(data.P[i]),
                c=np.ascontiguousarray(data.c[i]),
                A=_csc(data.A[i]) if data.A is not None else None,
                b=np.ascontiguousarray(data.b[i]) if data.b is not None else None,
                G=_csc(data.G[i]) if data.G is not None else None,
                h_l=np.ascontiguousarray(data.h_l[i]) if data.h_l is not None else None,
                h_u=np.ascontiguousarray(data.h_u[i]) if data.h_u is not None else None,
                x_l=np.ascontiguousarray(data.x_l[i]) if data.x_l is not None else None,
                x_u=np.ascontiguousarray(data.x_u[i]) if data.x_u is not None else None,
            ))

    def setup(self) -> None:
        import piqp
        from threadpoolctl import threadpool_limits
        self._solvers = []
        with threadpool_limits(limits=1):
            for prob in self._probs:
                s = piqp.SparseSolver()
                s.settings.verbose = False
                s.settings.eps_abs = self.tol_abs
                s.settings.max_iter = self.max_iter
                s.setup(P=prob["P"], c=prob["c"],
                        A=prob["A"], b=prob["b"],
                        G=prob["G"], h_l=prob["h_l"], h_u=prob["h_u"],
                        x_l=prob["x_l"], x_u=prob["x_u"])
                self._solvers.append(s)

    def solve(self) -> None:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            for s in self._solvers:
                s.solve()

    def _collect_result(self) -> BatchedQPResult:
        import piqp
        B = self._data.B
        n = self._data.n
        xs = np.zeros((B, n), dtype=np.float64)
        raw_statuses, iters = [], []
        optimal_statuses = {int(piqp.PIQP_SOLVED)}
        terminal_statuses = {
            int(piqp.PIQP_SOLVED),
            int(piqp.PIQP_PRIMAL_INFEASIBLE),
            int(piqp.PIQP_DUAL_INFEASIBLE),
        }
        for i, s in enumerate(self._solvers):
            xs[i] = np.asarray(s.result.x, dtype=np.float64).reshape(n)
            raw_statuses.append(int(s.result.info.status))
            iters.append(int(s.result.info.iter))
        idx_nonoptimal = [i for i, s in enumerate(raw_statuses) if s not in optimal_statuses]
        idx_unterminated = [i for i, s in enumerate(raw_statuses) if s not in terminal_statuses]
        return BatchedQPResult(
            x=xs,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B - len(idx_nonoptimal), n_terminated=B - len(idx_unterminated), total=B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal,
            index_unterminated=idx_unterminated,
            n_iter_max=int(max(iters)) if iters else -1,
        )


# ======================================================================
# moreau (GPU, PyTorch)
# ======================================================================

def _build_batched_cone_A_batch(data: BatchedQPData) -> SparseMatBatch:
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

    def _prepare_data(self, data: BatchedQPData) -> None:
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
            direct_solve_method="cudss",  # NOTE: if not set it to cudss, maybe it switches to CPU when batch size is small?
            tol_feas=self.tol_abs,
            cudss_ir_steps=0,  # NOTE: the default IR step is 2
            )
        settings = moreau.Settings(
            batch_size=B,  # NOTE: passing the batch_size seems to enhance the Moreau's perform a lot!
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
        return BatchedQPResult(
            x=self._last_sol.x.cpu().numpy(),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=len(status) - len(idx_nonoptimal),
            n_terminated=len(status) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal, index_unterminated=idx_unterminated,
            n_iter_max=int(np.max(self._solver.info.iterations)),
        )


class MoreauTorchHackedBatchedSolver(MoreauTorchBatchedSolver):
    """Same problem encoding as ``MoreauTorchBatchedSolver``, but bypasses
    moreau's public ``Solver.solve()`` wrapper and calls the underlying
    autograd ``_SolveFunction.apply`` directly.

    Why: ``Solver.solve()`` does ``[_normalize_status(int(st)) for st in
    cached['status']]`` (moreau/torch/__init__.py:752) on every call to
    populate ``self._info.status``. With batch size B that's B element-wise
    D2H syncs inside the timed window. Calling ``_SolveFunction.apply``
    directly skips that loop; we read the device-resident status array
    once in ``_collect_result()`` via a single bulk D2H.

    Reaches into moreau's private API — may break across moreau versions.
    """

    @property
    def name(self) -> str:
        return "moreau-torch-hacked"

    @nvtx.annotate("moreau-torch-hacked::setup", color=SOLVER_COLORS["moreau-torch-hacked"])
    def setup(self) -> None:
        super().setup()
        # Run moreau's internal P/A setup once so ``_solver._P_values`` and
        # ``_solver._A_values`` are populated for the bypass path. The
        # public ``Solver.solve()`` calls this on every solve, but with
        # unchanged P/A values it's a cached no-op after the first run.
        self._solver.setup(self._P_vals, self._A_vals)

    @nvtx.annotate("moreau-torch-hacked::solve", color=SOLVER_COLORS["moreau-torch-hacked"])
    def solve(self) -> None:
        from moreau.torch import _SolveFunction
        with torch.no_grad():
            x, _z, _s = _SolveFunction.apply(
                self._solver, self._q, self._b,
                self._solver._P_values, self._solver._A_values,
            )
        self._last_x = x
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
        from moreau.torch import _normalize_status
        cached = self._solver._last_result
        status_dev = cached['status']
        status_np = status_dev.cpu().numpy() if hasattr(status_dev, 'cpu') \
                    else np.asarray(status_dev)
        statuses = [_normalize_status(int(s)) for s in status_np]
        idx_nonoptimal = [i for i, s in enumerate(statuses) if s not in optimal_statuses]
        idx_unterminated = [i for i, s in enumerate(statuses) if s not in terminal_statuses]

        iters = cached['iterations']
        iters_np = iters.cpu().numpy() if hasattr(iters, 'cpu') else np.asarray(iters)

        return BatchedQPResult(
            x=self._last_x.cpu().numpy(),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=len(statuses) - len(idx_nonoptimal),
            n_terminated=len(statuses) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal, index_unterminated=idx_unterminated,
            n_iter_max=int(iters_np.max()),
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

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _MOREAU_JAX_AVAILABLE:
            raise ImportError("moreau.jax is required for MoreauJaxBatchedSolver")

        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        if self.dtype == "float64":
            _ensure_jax_x64(True)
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

        return BatchedQPResult(
            x=np.asarray(self._last_sol.x),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=len(statuses) - len(idx_nonoptimal),
            n_terminated=len(statuses) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal, index_unterminated=idx_unterminated,
            n_iter_max=int(iters_np.max()),
        )


# ======================================================================
# jaxopt BoxOSQP
# ======================================================================

class JaxoptBatchedSolver(BatchedQPSolver):
    """jaxopt BoxOSQP batched solver (GPU, JAX)."""

    @property
    def name(self) -> str:
        return "jaxopt"

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _JAXOPT_AVAILABLE:
            raise ImportError("jaxopt is required for JaxoptBatchedSolver")
        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        if self.dtype == "float64":
            _ensure_jax_x64(True)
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
