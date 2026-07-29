"""cuPIQP batched solver interfaces (GPU, natively batched).

``CupiqpDenseBatchedSolver`` / ``CupiqpSparseBatchedSolver`` solve the batch
natively (one interior-point trajectory per QP);
``CupiqpSparseStackedBatchedSolver`` solves the batch as one block-diagonal
stacked mega-QP for the native-vs-stacked comparison.
"""

from typing import Union
import time

import numpy as np
import scipy.sparse as sp
import cupy as cp
import nvtx

from typedef import (
    OcpBatchSpec,
    SparseBatchedQPDataHost,
    DenseBatchedQPDataHost,
    UniformBatchedCsrMatrixHost,
    BatchedQPData,
    BatchedQPResult,
)
from abc import abstractmethod

from .base import BatchedQPSolver, SOLVER_COLORS, _CUPIQP_AVAILABLE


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




# ---------------------------------------------------------------------------
# cuPIQP OCP (multistage) solver: the structure-exploiting optimal-control
# backend with a native batch axis. Constructed with an OcpBatchSpec (from
# typedef); the flat QP data passed to benchmark() is used only for layout
# metadata and validation.
# ---------------------------------------------------------------------------

class CupiqpOcpBatchedSolver(BatchedQPSolver):
    """cuPIQP OCP (multistage) solver, batched over ``batch_size = B``.

    Construct it with the :class:`OcpBatchSpec` produced by
    ``generate_batched_chain_mass``; the flat QP data passed to ``benchmark`` is
    used only for layout metadata and validation, not to rebuild the OCP.
    """

    def __init__(self, spec: OcpBatchSpec, tol_abs: float = 1e-6,
                 tol_rel: float = 1e-12, max_iter: int = 300,
                 dtype: str = "float64"):
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel,
                         max_iter=max_iter, dtype=dtype)
        self._spec = spec

    @property
    def name(self) -> str:
        return "cupiqp-ocp"

    def _prepare_data(self, data) -> None:
        # Keep the flat data for shape/layout metadata and validation.
        self._data = data
        spec = self._spec
        # Dynamics and the terminal cost are shared across the batch -> unbatched
        # cupy arrays (broadcast inside OcpSolver). The stage costs Q, R and the
        # initial state x0 are per-element -> leading batch axis of size B.
        self._Ad = cp.asarray(spec.Ad)
        self._Bd = cp.asarray(spec.Bd)
        self._Q = cp.asarray(spec.Q)      # (B, nx, nx)
        self._R = cp.asarray(spec.R)      # (B, nu, nu)
        self._QN = cp.asarray(spec.QN)    # (nx, nx), shared
        self._x0 = cp.asarray(spec.x0)    # (B, nx)
        nx, nu = spec.nx, spec.nu
        self._lbx = cp.full(nx, -spec.nx_max)
        self._ubx = cp.full(nx, spec.nx_max)
        self._lbu = cp.full(nu, -spec.nu_max)
        self._ubu = cp.full(nu, spec.nu_max)

    @nvtx.annotate("cupiqp-ocp::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        import cupiqp
        spec = self._spec
        N, nx, nu = spec.N, spec.nx, spec.nu

        s = cupiqp.OcpSolver(dtype=self.dtype)
        s.settings.max_iter = self.max_iter
        s.settings.eps_abs = self.tol_abs
        s.settings.eps_rel = self.tol_rel
        s.settings.verbose = False
        s.setup(N=N, nx=nx, nu=nu, ng=0,
                idxbx=list(range(nx)), idxbu=list(range(nu)),
                batch_size=spec.B)

        # Per-stage dynamics and box bounds are broadcast across the batch; the
        # stage costs Q, R are batched (B, nx, nx) / (B, nu, nu) so each problem
        # gets its own perturbed weights (same across its stages).
        for k in range(N):
            s.set("A", k, self._Ad)
            s.set("B", k, self._Bd)
            s.set("Q", k, self._Q)
            s.set("R", k, self._R)
            s.set("lbu", k, self._lbu)
            s.set("ubu", k, self._ubu)
            # State box: same +/-nx_max at every stage, including stage 0. The
            # stage-0 state is pinned by the initial-condition equality (set via
            # "x0" below), so this box is non-binding there; using the same
            # well-scaled bound as the other stages -- rather than a huge value
            # -- keeps the interior-point start near the central path.
            s.set("lbx", k, self._lbx)
            s.set("ubx", k, self._ubx)
        # Terminal stage N: terminal cost and state box.
        s.set("Q", N, self._QN)
        s.set("lbx", N, self._lbx)
        s.set("ubx", N, self._ubx)

        # Per-element initial state.
        s.set("x0", 0, self._x0)
        self._solver = s

    @nvtx.annotate("cupiqp-ocp::solve", color=SOLVER_COLORS["cupiqp"])
    def solve(self) -> None:
        self._solver.solve()
        cp.cuda.Device(0).synchronize()

    def _collect_result(self) -> BatchedQPResult:
        from cupiqp import Status as CupiqpStatus
        spec = self._spec
        N, nx, nu = spec.N, spec.nx, spec.nu
        blk = nx + nu
        B = spec.B
        D = spec.dim

        x_traj = cp.asnumpy(self._solver.x_traj)   # (B, N+1, nx)
        u_traj = cp.asnumpy(self._solver.u_traj)   # (B, N,   nu)

        # Interleave into the flat order z = [x_0; u_0; ...; x_{N-1}; u_{N-1}; x_N].
        x_flat = np.empty((B, D), dtype=np.float64)
        for k in range(N):
            x_flat[:, k * blk:k * blk + nx] = x_traj[:, k, :]
            x_flat[:, k * blk + nx:(k + 1) * blk] = u_traj[:, k, :]
        x_flat[:, N * blk:N * blk + nx] = x_traj[:, N, :]

        info = self._solver.result.info
        status_np = cp.asnumpy(info.status_value)
        optimal = CupiqpStatus.CUPIQP_SOLVED.value
        terminal = {
            optimal,
            CupiqpStatus.CUPIQP_PRIMAL_INFEASIBLE.value,
            CupiqpStatus.CUPIQP_DUAL_INFEASIBLE.value,
        }
        idx_nonoptimal = [i for i, st in enumerate(status_np) if st != optimal]
        idx_unterminated = [i for i, st in enumerate(status_np) if st not in terminal]
        n_iter_max = int(np.asarray(cp.asnumpy(info.iter)).max())

        return BatchedQPResult(
            x=x_flat,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B - len(idx_nonoptimal),
            n_terminated=B - len(idx_unterminated),
            total=B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal,
            index_unterminated=idx_unterminated,
            n_iter_max=n_iter_max,
        )
