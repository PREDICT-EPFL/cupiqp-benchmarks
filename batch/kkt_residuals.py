"""Batched KKT residual check for batched-QP benchmark results.

A speed comparison across solvers is only meaningful if every solver reaches
the same accuracy. This module provides an independent, solver-agnostic
measure of solution quality: given a batch of solutions to the canonical QP

    min  0.5 x^T P x + c^T x
    s.t. A x = b
         h_l <= G x <= h_u
         x_l <= x <= x_u

It returns, for every problem in the batch at once, four relative optimality
residuals (all dimensionless, smaller is better; each denominator carries a
``1 +`` floor so it degrades gracefully to an absolute measure as the data
scale vanishes):

    primal_residual   max of the relative equality and inequality residuals
                          ||A x - b|| / (1 + max(||A x||, ||b||))
                          ||G x - h + s|| / (1 + max(||G x||, ||h||))
    dual_residual     stationarity
                          ||P x + c + A^T y + G^T z|| /
                              (1 + max(||P x||, ||c||, ||A^T y||, ||G^T z||))
    complementarity   ||s .* z|| / (1 + ||s|| ||z||)
    duality_gap       |x^T P x + c^T x + b^T y + h^T z| /
                          (1 + max(|x^T P x|, |c^T x|, |b^T y|, |h^T z|))

The two-sided constraints h_l <= G x <= h_u and the box x_l <= x <= x_u are
folded into one nonnegative cone ``G x + s = h``, ``s, z >= 0``, by stacking
every finite-bound side (``G x <= h_u``; ``-G x <= -h_l``; ``x <= x_u``;
``-x <= -x_l``) into a single ``(G, h, s, z)`` block. So ``s`` is the slack and
``z >= 0`` the multiplier of that stacked cone; ``G^T z`` reduces to
``G^T (z_u - z_l) + (z_xu - z_xl)`` and ``h^T z`` to
``h_u^T z_u - h_l^T z_l + x_u^T z_xu - x_l^T z_xl``.

This module computes all four residuals; the pass/fail verdict (in the solver
harness) takes ``max`` of primal, dual, and gap and calls a solution valid when
that is below the prescribed tolerance. Complementarity is reported but
excluded from the verdict -- its product normalization is too strict on
degenerate / ill-conditioned active sets. To keep the audit
solver-agnostic, the slack is reconstructed from ``x`` by cone projection
``s = max(h - G x, 0)`` -- the same source for every solver, regardless of
whether it reports slacks -- so ``r_prim`` is exactly the constraint violation
and only ``x`` and the duals are trusted. (A returned slack may be passed
explicitly to audit the affine residual ``||G x - h + s||`` instead; this is
off by default.) The dual-dependent residuals are ``nan`` when no duals are
supplied. Everything is vectorized over the leading batch axis.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

# NOTE: this module imports only numpy and duck-types its inputs (it reads
# data.P/c/A/b/G/h_l/h_u/x_l/x_u and the solution arrays), so analysis and
# plotting scripts can use it without pulling in cupy / torch / jax.


@dataclass
class BatchedKKTResidual:
    """The four optimality residuals for a batch of QP solutions.

    Each field is a ``(B,)`` array, one entry per problem. ``primal_residual``
    is always computed; the other three need the dual variables and are filled
    with ``nan`` when no duals were supplied.

    Attributes
    ----------
    primal_residual : np.ndarray
        Worst relative constraint violation (equality, inequality, box).
    dual_residual : np.ndarray
        Stationarity residual combined with any multiplier-sign violation
        (both are dual-feasibility conditions). ``nan`` without duals.
    complementarity_residual : np.ndarray
        Relative complementary-slackness residual. ``nan`` without duals.
    duality_gap : np.ndarray
        Relative gap between the primal and dual objective. ``nan`` without
        duals.
    """
    primal_residual: np.ndarray
    dual_residual: np.ndarray
    complementarity_residual: np.ndarray
    duality_gap: np.ndarray

    @property
    def B(self) -> int:
        """Number of problems in the batch."""
        return int(self.primal_residual.shape[0])

    def as_dict(self) -> dict:
        """JSON-serializable view: each per-problem residual array as a list."""
        return dict(
            primal_residual=self.primal_residual.tolist(),
            dual_residual=self.dual_residual.tolist(),
            complementarity_residual=self.complementarity_residual.tolist(),
            duality_gap=self.duality_gap.tolist(),
        )


def _is_sparse_host(M) -> bool:
    """True for a UniformBatchedCsrMatrixHost (shared-pattern batched CSR)."""
    return (hasattr(M, "values") and hasattr(M, "indptr")
            and hasattr(M, "indices"))


def _rows(M) -> int:
    """Number of rows ``k`` of a batched matrix, dense ``(B, k, n)`` or sparse."""
    return M.shape[0] if _is_sparse_host(M) else M.shape[1]


def _cols(M) -> int:
    """Number of columns ``n`` of a batched matrix, dense ``(B, k, n)`` or sparse."""
    return M.shape[1] if _is_sparse_host(M) else M.shape[2]


def _bmv(M, v: np.ndarray) -> np.ndarray:
    """Batched matrix-vector product ``M @ v``: ``(B, k, n) @ (B, n) -> (B, k)``.

    Works on a dense ``(B, k, n)`` ndarray or a shared-pattern batched CSR
    (UniformBatchedCsrMatrixHost); the sparse case uses its own batched matvec
    so no ``(B, k, n)`` dense array is ever built.
    """
    if _is_sparse_host(M):
        return np.asarray(M @ v, dtype=np.float64)
    return np.einsum('bkn,bn->bk', np.asarray(M, dtype=np.float64), v)


def _btmv(M, v: np.ndarray) -> np.ndarray:
    """Batched transposed matvec ``M^T @ v``: ``(B, k, n)^T @ (B, k) -> (B, n)``.

    Dense or shared-pattern batched CSR. The sparse case scatter-adds each
    stored nonzero's contribution ``value * v[row]`` into its column, so it
    never densifies.
    """
    if _is_sparse_host(M):
        m, n = M.shape
        rows = np.repeat(np.arange(m), np.diff(M.indptr))   # (nnz,) row of each nnz
        contrib = M.values * v[:, rows]                     # (B, nnz)
        outT = np.zeros((n, v.shape[0]), dtype=np.float64)  # (n, B)
        np.add.at(outT, M.indices, contrib.T)               # scatter into columns
        return outT.T                                       # (B, n)
    return np.einsum('bkn,bk->bn', np.asarray(M, dtype=np.float64), v)


def _binf(v: np.ndarray) -> np.ndarray:
    """Per-problem infinity norm of a ``(B, k)`` array -> ``(B,)``.

    A width-0 constraint block contributes 0 for every problem.
    """
    if v.shape[1] == 0:
        return np.zeros(v.shape[0])
    return np.max(np.abs(v), axis=1)


def batched_kkt_residuals(
    data,
    x: np.ndarray,
    y: Optional[np.ndarray] = None,
    z_u: Optional[np.ndarray] = None,
    z_l: Optional[np.ndarray] = None,
    z_xu: Optional[np.ndarray] = None,
    z_xl: Optional[np.ndarray] = None,
    s_u: Optional[np.ndarray] = None,
    s_l: Optional[np.ndarray] = None,
    s_xu: Optional[np.ndarray] = None,
    s_xl: Optional[np.ndarray] = None,
) -> BatchedKKTResidual:
    """Compute the four relative optimality residuals for a batch of QP solutions.

    The two-sided inequalities ``h_l <= G x <= h_u`` and the box
    ``x_l <= x <= x_u`` are folded into one nonnegative cone ``G x + s = h``,
    ``s, z >= 0``, by stacking every finite-bound side (``G x <= h_u``;
    ``-G x <= -h_l``; ``x <= x_u``; ``-x <= -x_l``). The residuals are then

        primal = max( ||A x - b|| / (1 + max(||A x||, ||b||)),
                      ||G x - h + s|| / (1 + max(||G x||, ||h||)) )
        dual   = ||P x + c + A^T y + G^T z|| /
                     (1 + max(||P x||, ||c||, ||A^T y||, ||G^T z||))
        comp   = ||s .* z|| / (1 + ||s|| ||z||)
        gap    = |x^T P x + c^T x + b^T y + h^T z| /
                     (1 + max(|x^T P x|, |c^T x|, |b^T y|, |h^T z|))

    Parameters
    ----------
    data : DenseBatchedQPDataHost
        The batched problem in canonical form. Matrices are ``(B, *, n)``
        (dense, or a UniformBatchedCsrMatrixHost); +/-inf bounds are treated
        as absent on the rows where they appear.
    x : np.ndarray
        Primal solutions, shape ``(B, n)``.
    y : np.ndarray, optional
        Equality multipliers, shape ``(B, p)``.
    z_u, z_l, z_xu, z_xl : np.ndarray, optional
        Nonnegative multipliers of the stacked cone, for ``G x <= h_u``,
        ``h_l <= G x``, ``x <= x_u``, ``x_l <= x`` respectively.
    s_u, s_l, s_xu, s_xl : np.ndarray, optional
        The matching nonnegative slacks. When a side's slack is not supplied it
        is taken as the cone projection ``max(bound - side, 0)``, so the primal
        residual reduces to the plain constraint violation there.

    Returns
    -------
    BatchedKKTResidual
        ``primal_residual`` is always populated; ``dual_residual``,
        ``complementarity_residual`` and ``duality_gap`` need the duals and are
        ``nan`` when no dual block is supplied.
    """
    x = np.asarray(x, dtype=np.float64)
    B, n = x.shape
    # Matrices are left in their native storage (dense ndarray or shared-pattern
    # batched CSR); _bmv / _btmv dispatch on the type, so a sparse problem is
    # never densified into a (B, m, n) array.
    P = data.P
    c = np.asarray(data.c, dtype=np.float64)

    # ---- Equality residual (no slack) ----
    A = data.A if (data.A is not None and data.b is not None) else None
    r_eq = np.zeros(B)
    if A is not None:
        b = np.asarray(data.b, dtype=np.float64)
        Ax = _bmv(A, x)
        r_eq = _binf(Ax - b) / (1.0 + np.maximum(_binf(Ax), _binf(b)))

    # ---- Assemble the stacked nonnegative cone  G x + s = h,  s,z >= 0 ----
    # Each present, finite-bound side contributes a block (side value applied to
    # x, its bound, its multiplier z, its slack s). Infinite-bound rows carry
    # z = s = 0 and a zeroed affine row, so they drop out of every norm.
    Gx = _bmv(data.G, x) if data.G is not None else None
    gbar_parts, hbar_parts, z_parts, s_parts = [], [], [], []

    def _push(side, bound, z_side, s_side):
        if bound is None:
            return
        bound = np.asarray(bound, dtype=np.float64)
        fin = np.isfinite(bound)
        side = np.where(fin, side, 0.0)
        bnd = np.where(fin, bound, 0.0)
        z_arr = (np.zeros_like(bnd) if z_side is None
                 else np.where(fin, np.asarray(z_side, dtype=np.float64), 0.0))
        # Slack: use the solver's if given, else project onto the cone so the
        # affine residual reduces to the constraint violation max(side - bound, 0).
        s_arr = (np.maximum(bnd - side, 0.0) if s_side is None
                 else np.where(fin, np.asarray(s_side, dtype=np.float64), 0.0))
        gbar_parts.append(side)
        hbar_parts.append(bnd)
        z_parts.append(z_arr)
        s_parts.append(s_arr)

    if Gx is not None:
        _push(Gx, data.h_u, z_u, s_u)
        _push(-Gx, None if data.h_l is None else -np.asarray(data.h_l, dtype=np.float64),
              z_l, s_l)
    _push(x, data.x_u, z_xu, s_xu)
    _push(-x, None if data.x_l is None else -np.asarray(data.x_l, dtype=np.float64),
          z_xl, s_xl)

    if gbar_parts:
        Gbarx = np.concatenate(gbar_parts, axis=1)   # (B, K)  stacked G x
        hbar = np.concatenate(hbar_parts, axis=1)    # (B, K)  stacked bounds h
        zbar = np.concatenate(z_parts, axis=1)       # (B, K)  stacked dual  z >= 0
        sbar = np.concatenate(s_parts, axis=1)       # (B, K)  stacked slack s >= 0
        r_ineq = _binf(Gbarx + sbar - hbar) / (1.0 + np.maximum(_binf(Gbarx), _binf(hbar)))
    else:
        Gbarx = hbar = zbar = sbar = np.zeros((B, 0))
        r_ineq = np.zeros(B)

    primal_residual = np.maximum(r_eq, r_ineq)

    # ---- Dual-dependent residuals ----
    if all(v is None for v in (y, z_u, z_l, z_xu, z_xl)):
        nan = np.full(B, np.nan)
        return BatchedKKTResidual(
            primal_residual=primal_residual,
            dual_residual=nan.copy(),
            complementarity_residual=nan.copy(),
            duality_gap=nan.copy())

    Px = _bmv(P, x)

    # Stationarity  P x + c + A^T y + G^T z, where the stacked  G^T z  is
    # G^T (z_u - z_l) + (z_xu - z_xl) (the box block's operator is the identity).
    grad = Px + c
    scale_terms = [_binf(Px), _binf(c)]
    if y is not None and A is not None:
        y = np.asarray(y, dtype=np.float64)
        Aty = _btmv(A, y)
        grad = grad + Aty
        scale_terms.append(_binf(Aty))
    Gtz = np.zeros((B, n))
    if data.G is not None and (z_u is not None or z_l is not None):
        m = _rows(data.G)
        zu = np.asarray(z_u, dtype=np.float64) if z_u is not None else np.zeros((B, m))
        zl = np.asarray(z_l, dtype=np.float64) if z_l is not None else np.zeros((B, m))
        Gtz = Gtz + _btmv(data.G, zu - zl)
    if z_xu is not None or z_xl is not None:
        zxu = np.asarray(z_xu, dtype=np.float64) if z_xu is not None else np.zeros((B, n))
        zxl = np.asarray(z_xl, dtype=np.float64) if z_xl is not None else np.zeros((B, n))
        Gtz = Gtz + (zxu - zxl)
    grad = grad + Gtz
    scale_terms.append(_binf(Gtz))
    dual_residual = _binf(grad) / (1.0 + np.maximum.reduce(scale_terms))

    # Multiplier-sign violation: the stacked inequality multipliers must be
    # nonnegative (PIQP-native contract), and stationarity alone can still
    # look good with a negative multiplier. Fold the worst violation into the
    # dual residual so dual feasibility is actually enforced, as documented.
    if zbar.shape[1]:
        sign_violation = _binf(np.minimum(zbar, 0.0)) / (1.0 + _binf(zbar))
        dual_residual = np.maximum(dual_residual, sign_violation)

    # Complementarity  ||s .* z|| / (1 + ||s|| ||z||)  over the stacked cone.
    complementarity_residual = _binf(sbar * zbar) / (1.0 + _binf(sbar) * _binf(zbar))

    # Duality gap  |x'Px + c'x + b'y + h'z| / (1 + max(|x'Px|, |c'x|, |b'y|, |h'z|)),
    # with the stacked  h^T z = h_u^T z_u - h_l^T z_l + x_u^T z_xu - x_l^T z_xl
    # (infinite-bound rows already zeroed in hbar / zbar).
    xPx = np.einsum('bn,bn->b', x, Px)
    cx = np.einsum('bn,bn->b', c, x)
    by = (np.einsum('bp,bp->b', np.asarray(data.b, dtype=np.float64), y)
          if (y is not None and A is not None) else np.zeros(B))
    hz = np.einsum('bk,bk->b', hbar, zbar) if hbar.shape[1] else np.zeros(B)
    gap = np.abs(xPx + cx + by + hz)
    gap_scale = np.maximum.reduce([np.abs(xPx), np.abs(cx), np.abs(by), np.abs(hz)])
    duality_gap = gap / (1.0 + gap_scale)

    return BatchedKKTResidual(
        primal_residual=primal_residual,
        dual_residual=dual_residual,
        complementarity_residual=complementarity_residual,
        duality_gap=duality_gap)


def kkt_residuals_from_result(data, result) -> BatchedKKTResidual:
    """Convenience wrapper: pull ``x`` and the split duals from a BatchedQPResult.

    The slacks are deliberately NOT taken from the result: they are
    reconstructed from ``x`` by cone projection inside
    :func:`batched_kkt_residuals`, so every solver is audited on the same
    source of slack data regardless of whether (or how) it reports slacks --
    only ``x`` and the duals are trusted. A fully dual-less result yields
    ``primal_residual`` only.
    """
    return batched_kkt_residuals(
        data, result.x,
        y=result.y,
        z_u=result.z_u, z_l=result.z_l,
        z_xu=result.z_xu, z_xl=result.z_xl,
    )
