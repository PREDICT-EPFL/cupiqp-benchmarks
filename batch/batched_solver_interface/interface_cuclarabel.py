"""cuClarabel batched solver interface (GPU, Clarabel.jl via juliacall;
solves the batch as one block-diagonal stacked mega-QP).
"""

import importlib.util as _importlib_util

import numpy as np
import scipy.sparse as sp
import cupy as cp
from cupyx.scipy.sparse import csr_matrix as gpu_csr_matrix
import nvtx

from typedef import BatchedQPData, BatchedQPResult
from .base import BatchedQPSolver, SOLVER_COLORS
from .interface_piqp import _piqp_native_data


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

