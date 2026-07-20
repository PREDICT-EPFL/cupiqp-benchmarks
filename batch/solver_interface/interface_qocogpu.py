"""qoco-gpu batched solver interface (GPU, cuDSS 0.7; solves the batch as
one block-diagonal stacked mega-QP, reusing the cuClarabel row stacking).
"""

import numpy as np
import scipy.sparse as sp
import cupy as cp
import nvtx

from typedef import BatchedQPData, BatchedQPResult
from .base import BatchedQPSolver, SOLVER_COLORS, _QOCO_AVAILABLE
from .interface_cuclarabel import _clarabel_member_stack
from .interface_piqp import _piqp_native_data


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
