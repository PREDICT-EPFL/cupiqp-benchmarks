"""qpax batched solver interface (GPU, JAX, natively batched via vmap)."""

from functools import partial

import numpy as np
import nvtx
import jax
import jax.numpy as jnp

from typedef import DenseBatchedQPDataHost, BatchedQPResult
from utils import ensure_jax_float64
from .base import BatchedQPSolver, SOLVER_COLORS, _QPAX_AVAILABLE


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


