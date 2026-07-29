from dataclasses import dataclass
from typing import Optional, Union
import numpy as np
import scipy.sparse as sp


@dataclass
class UniformBatchedCsrMatrixHost:
    """A batch of sparse matrices sharing one structural sparsity pattern. """
    pattern: sp.csr_matrix
    values: np.ndarray   # (B, nnz)

    @property
    def batch_size(self) -> int:
        return self.values.shape[0]

    @property
    def nnz(self) -> int:
        return self.pattern.nnz

    @property
    def shape(self) -> tuple[int, int]:
        return self.pattern.shape
    
    @property
    def indices(self) -> np.ndarray:
        return self.pattern.indices
    
    @property
    def indptr(self) -> np.ndarray:
        return self.pattern.indptr
    
    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        """Batched matrix-vector product ``self @ other``.

        ``other`` is a per-batch stack of vectors with shape ``(B, n)``, or a
        single ``(n,)`` vector applied to every matrix in the batch. Returns
        the ``(B, m)`` stack of products: row ``b`` is ``M_b @ other_b`` for
        the ``b``-th matrix ``M_b`` (sharing the common sparsity pattern).
        """
        other = np.asarray(other)
        m, n = self.pattern.shape
        if other.shape[-1] != n:
            raise ValueError(
                f"matmul shape mismatch: matrix has {n} columns but the "
                f"operand's last axis is {other.shape[-1]}.")
        # One (col, row) pair per stored nonzero; accumulate value * operand[col]
        # into the destination row (np.add.at handles rows with several nonzeros).
        rows = np.repeat(np.arange(m), np.diff(self.indptr))   # (nnz,)
        prod = self.values * other[..., self.indices]          # (B, nnz)
        out = np.zeros((m, self.batch_size), dtype=prod.dtype)
        np.add.at(out, rows, prod.T)
        return out.T                                           # (B, m)

    def to_dense(self) -> np.ndarray:
        m, n = self.pattern.shape
        rows = np.repeat(
            np.arange(m, dtype=np.int64), np.diff(self.indptr),
        )
        cols = self.indices
        out = np.zeros((self.batch_size, m, n), dtype=self.values.dtype)
        out[:, rows, cols] = self.values
        return out

    def to_scipy_csc(self, i: int) -> sp.csc_matrix:
        """Materialize batch element ``i`` as a scipy CSC matrix.

        The shared structural pattern (``indptr`` / ``indices``) is combined
        with this element's value row ``values[i]`` and converted to CSC, the
        layout PIQP's sparse solver expects. Because every element shares this
        one pattern, the per-problem matrices PIQP's ``update`` sees are
        structurally identical -- which is exactly what ``update`` requires.
        """
        csr = sp.csr_matrix(
            (self.values[i], self.indices, self.indptr), shape=self.shape,
        )
        return csr.tocsc()

    def to_cupiqp_sparse_format(self):
        # Values are deliberately forced to float64: the sparse cuPIQP
        # benchmarks always run in double precision, independent of the
        # wrapper-level ``dtype`` option (which only the dense path honors).
        import cupy as cp
        from cupiqp import UniformBatchedCsrMatrix
        return UniformBatchedCsrMatrix(
            batch_size=self.batch_size,
            indices=cp.asanyarray(self.indices, dtype=cp.int32),
            indptr=cp.asanyarray(self.indptr, dtype=cp.int32),
            data=cp.asarray(self.values, dtype=cp.float64),
            shape=self.shape,
        )


# ---------------------------------------------------------------------------
# Batched QP data (on host side) — dense and sparse storage variants
# ---------------------------------------------------------------------------
@dataclass
class DenseBatchedQPDataHost:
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

    def to_sparse(self) -> "SparseBatchedQPDataHost":
        """Build a ``SparseBatchedQPData`` view: the master CSR pattern is
        the UNION of every batch member's nonzero pattern (see
        ``_extract_sparse_batch``), per-batch values gathered by direct dense
        indexing."""
        return SparseBatchedQPDataHost(
            P=self._extract_sparse_batch(self.P),
            c=self.c,
            A=self._extract_sparse_batch(self.A) if self.A is not None else None,
            b=self.b,
            G=self._extract_sparse_batch(self.G) if self.G is not None else None,
            h_l=self.h_l, h_u=self.h_u,
            x_l=self.x_l, x_u=self.x_u,
        )
    
    @staticmethod
    def _extract_sparse_batch(arr_3d: np.ndarray) -> UniformBatchedCsrMatrixHost:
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
        template = sp.csr_matrix(
            (np.zeros(len(cols), dtype=arr_3d.dtype), indices, indptr),
            shape=(m, n),
        )
        values = arr_3d[:, rows, cols]   # (B, nnz)
        return UniformBatchedCsrMatrixHost(pattern=template, values=values)


@dataclass
class SparseBatchedQPDataHost:
    """Batched QP data with sparse matrix storage (shared sparsity per matrix).

    ``P``, ``A``, ``G`` are ``SparseMatBatch`` (pattern + per-batch values).
    Vectors stay dense — they have no useful sparsity.
    """
    P: UniformBatchedCsrMatrixHost                          # (n, n) pattern + (B, nnz) values
    c: np.ndarray                              # (B, n)
    A: Optional[UniformBatchedCsrMatrixHost] = None         # (p, n) pattern + (B, A_nnz) values
    b: Optional[np.ndarray] = None             # (B, p)
    G: Optional[UniformBatchedCsrMatrixHost] = None         # (m, n) pattern + (B, G_nnz) values
    h_l: Optional[np.ndarray] = None           # (B, m)
    h_u: Optional[np.ndarray] = None           # (B, m)
    x_l: Optional[np.ndarray] = None           # (B, n)
    x_u: Optional[np.ndarray] = None           # (B, n)

    @property
    def B(self) -> int:
        return self.P.batch_size

    @property
    def n(self) -> int:
        return self.P.shape[1]

    @property
    def p(self) -> int:
        return self.A.shape[0] if self.A is not None else 0

    @property
    def m(self) -> int:
        return self.G.shape[0] if self.G is not None else 0

    def to_dense(self) -> "DenseBatchedQPDataHost":
        """Materialize ``(B, m, n)`` dense ndarrays by scattering values
        back into zero-initialized buffers at the master CSR positions."""
        return DenseBatchedQPDataHost(
            P=self.P.to_dense(),
            c=self.c,
            A=self.A.to_dense() if self.A is not None else None,
            b=self.b,
            G=self.G.to_dense() if self.G is not None else None,
            h_l=self.h_l, h_u=self.h_u,
            x_l=self.x_l, x_u=self.x_u,
        )


BatchedQPData = Union[DenseBatchedQPDataHost, SparseBatchedQPDataHost]


@dataclass
class BatchedQPResult:
    """Unified result from a batched QP solve.

    The primal solution ``x`` is always present. The dual (Lagrange
    multiplier) and slack solutions are optional, since not every solver
    reports them; they are left as None when unavailable. When present they
    follow the two-sided constraint layout of the input problem
    (``DenseBatchedQPDataHost``): equalities ``A x = b``, general inequalities
    ``h_l <= G x <= h_u``, and box bounds ``x_l <= x <= x_u``. Each inequality
    side gets its own nonnegative multiplier and slack block.
    """

    x: np.ndarray            # (B, n) primal solution
    setup_time_ms: float     # median wall-clock time for setup in ms
    solve_time_ms: float     # median wall-clock time for solve in ms
    solve_times_all: np.ndarray   # (n_repeats,) per-repeat solve times in ms (excluding warmup)
    n_optimal: int           # problems with an acceptable primal optimum; -1 if unavailable
    n_terminated: int        # problems with any recognized terminal status; -1 if unavailable
    total: int               # total number of problems
    index_nonoptimal: np.ndarray   # int indices of problems without an acceptable primal optimum
    index_unterminated: np.ndarray # int indices of problems with no recognized terminal status
    solver_name: str         # name of the solver
    n_iter_max: int = -1     # max iteration count over the batch; -1 if solver does not expose it
    n_iter_per_qp: Optional[np.ndarray] = None  # (total,) per-QP iteration counts; None if not exposed
    update_time_ms: float = 0.0  # mean per-chunk update_data() time (pool/chunk benchmark); 0 otherwise
    chunk_stats: Optional[list] = None  # per-chunk records (pool/chunk benchmark); None otherwise

    # Dual / slack solutions, one block per constraint side; None when the
    # solver does not expose them. Dims: p equalities, m general-ineq rows, n vars.
    y: Optional[np.ndarray] = None     # (B, p)  multipliers for  A x = b
    z_u: Optional[np.ndarray] = None   # (B, m)  multipliers for  G x <= h_u   (>= 0)
    z_l: Optional[np.ndarray] = None   # (B, m)  multipliers for  h_l <= G x   (>= 0)
    z_xu: Optional[np.ndarray] = None  # (B, n)  multipliers for  x <= x_u      (>= 0)
    z_xl: Optional[np.ndarray] = None  # (B, n)  multipliers for  x_l <= x      (>= 0)
    s_u: Optional[np.ndarray] = None   # (B, m)  slack  h_u - G x  of  G x <= h_u  (>= 0)
    s_l: Optional[np.ndarray] = None   # (B, m)  slack  G x - h_l  of  h_l <= G x  (>= 0)
    s_xu: Optional[np.ndarray] = None  # (B, n)  slack  x_u - x    of  x <= x_u     (>= 0)
    s_xl: Optional[np.ndarray] = None  # (B, n)  slack  x - x_l    of  x_l <= x     (>= 0)


    primal_residual: Optional[np.ndarray] = None          # constraint violation
    dual_residual: Optional[np.ndarray] = None            # stationarity + multiplier sign
    compl_residual: Optional[np.ndarray] = None           # ||multiplier .* slack||
    duality_gap: Optional[np.ndarray] = None              # relative primal-dual objective gap

    def __post_init__(self):
        # Normalize these to numpy arrays no matter which solver built the
        # result (several pass plain Python lists). benchmark() reassigns
        # solve_times_all after construction, also as an array.
        self.solve_times_all = np.asarray(self.solve_times_all, dtype=float)
        self.index_nonoptimal = np.asarray(self.index_nonoptimal, dtype=int)
        self.index_unterminated = np.asarray(self.index_unterminated, dtype=int)

    @property
    def solve_time_std(self) -> float:
        """Standard deviation of solve times in ms."""
        return float(np.std(self.solve_times_all)) if len(self.solve_times_all) else 0.0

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
    def index_unsolved(self) -> np.ndarray:
        """Backward-compatible alias for problems without a primal optimum."""
        return self.index_nonoptimal


# ---------------------------------------------------------------------------
# Batched optimal-control QP description (consumed by the OCP-structured
# solver wrappers: cupiqp-ocp, hpipm). The flat stacked QP view of the same
# batch lives in SparseBatchedQPDataHost; this spec carries the per-stage
# structure those wrappers exploit.
# ---------------------------------------------------------------------------

@dataclass
class OcpBatchSpec:
    """Per-stage OCP data for the batch, with per-element weights and ``x0``.

    The dynamics (``Ad, Bd``), the terminal cost ``QN``, and the box magnitudes
    are shared by every problem in the batch. The stage cost weights ``Q, R``
    and the initial state ``x0`` vary per batch element: each is randomly
    perturbed at generation time (see ``generate_batched_chain_mass``), so the
    batch is a family of nearby -- rather than identical -- optimal-control
    problems. ``Q`` and ``R`` are therefore batched arrays (leading axis ``B``),
    constant across the stages of a given problem. The OCP and HPIPM solver
    wrappers consume this directly. Stages run ``k = 0 .. N`` with stage
    variables ``y_k = [x_k; u_k]``; the cost uses ``Q, R`` for ``k < N`` and the
    terminal ``QN`` at ``k = N``. There is no state-input cross term (``S = 0``)
    and no general inequality (box bounds only).
    """

    N: int                 # horizon (number of dynamics steps); N+1 stages
    nx: int                # state dimension (= 2 * M)
    nu: int                # input dimension (= M - 1)
    Ad: np.ndarray         # (nx, nx) discrete state transition
    Bd: np.ndarray         # (nx, nu) discrete input matrix
    Q: np.ndarray          # (B, nx, nx) per-element stage state cost
    R: np.ndarray          # (B, nu, nu) per-element stage input cost
    QN: np.ndarray         # (nx, nx) terminal state cost (shared across the batch)
    nx_max: float          # state box magnitude (|x| <= nx_max for stages 1..N)
    nu_max: float          # input box magnitude (|u| <= nu_max)
    x0: np.ndarray         # (B, nx) per-element initial state

    @property
    def B(self) -> int:
        return self.x0.shape[0]

    @property
    def dim(self) -> int:
        """Flat stacked dimension D = N * (nx + nu) + nx."""
        return self.N * (self.nx + self.nu) + self.nx

