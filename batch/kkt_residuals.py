"""Batched KKT residual check for batched-QP benchmark results.

A speed comparison across solvers is only meaningful if every solver reaches
the same accuracy. This module provides an independent, solver-agnostic
measure of solution quality: given a batch of solutions to the canonical QP

    min  0.5 x^T P x + c^T x
    s.t. A x = b
         h_l <= G x <= h_u
         x_l <= x <= x_u

it returns, for every problem in the batch at once, the four standard
optimality residuals (all dimensionless / relative, smaller is better):

    primal_residual          constraint violation (equality, inequality, box)
    dual_residual            stationarity + multiplier-sign (dual feasibility)
    complementarity_residual  ||multiplier .* constraint slack||
    duality_gap              relative gap between the primal and dual objective

Only the primal solution ``x`` is required for ``primal_residual``; the other
three need the dual variables (equality multiplier ``y`` plus the per-side
nonnegative inequality / box multipliers that BatchedQPResult exposes) and are
``nan`` when no duals are supplied.

Everything is vectorized over the leading batch axis, so a single QP is simply
the ``B = 1`` case: build a DenseBatchedQPDataHost holding one problem and pass
length-1 solution batches.

Dual convention (matches BatchedQPResult)
    Multipliers are split per active side and are all nonnegative:
        z_u  >= 0   for   G x <= h_u
        z_l  >= 0   for   h_l <= G x
        z_xu >= 0   for   x <= x_u
        z_xl >= 0   for   x_l <= x
    Stationarity is then
        P x + c + A^T y + G^T (z_u - z_l) + (z_xu - z_xl) = 0,
    and the duality gap is
        x^T P x + c^T x + b^T y + h_u^T z_u - h_l^T z_l
                                + x_u^T z_xu - x_l^T z_xl.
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


def _dense(M) -> np.ndarray:
    """Return a dense ``(B, k, n)`` float array.

    Accepts a dense batched ndarray directly, or a UniformBatchedCsrMatrixHost
    (anything exposing ``to_dense()``), so either storage works.
    """
    if hasattr(M, "to_dense"):
        return np.asarray(M.to_dense(), dtype=np.float64)
    return np.asarray(M, dtype=np.float64)


def _bmv(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Batched matrix-vector product: ``(B, k, n) @ (B, n) -> (B, k)``."""
    return np.einsum('bkn,bn->bk', M, v)


def _btmv(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Batched transposed matvec: ``(B, k, n)^T @ (B, k) -> (B, n)``."""
    return np.einsum('bkn,bk->bn', M, v)


def _binf(v: np.ndarray) -> np.ndarray:
    """Per-problem infinity norm of a ``(B, k)`` array -> ``(B,)``.

    A width-0 constraint block contributes 0 for every problem.
    """
    if v.shape[1] == 0:
        return np.zeros(v.shape[0])
    return np.max(np.abs(v), axis=1)


def _finite_dot(bound: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-problem ``sum_j bound_j * z_j`` over rows with a finite bound.

    Rows with a +/-inf bound (an absent one-sided constraint) carry ``z = 0``
    by dual feasibility; they are dropped here so ``inf * 0`` never appears.
    """
    safe = np.where(np.isfinite(bound), bound, 0.0)
    return np.sum(safe * z, axis=1)


def batched_kkt_residuals(
    data,
    x: np.ndarray,
    y: Optional[np.ndarray] = None,
    z_u: Optional[np.ndarray] = None,
    z_l: Optional[np.ndarray] = None,
    z_xu: Optional[np.ndarray] = None,
    z_xl: Optional[np.ndarray] = None,
) -> BatchedKKTResidual:
    """Compute the four optimality residuals for a batch of QP solutions.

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
    z_u, z_l : np.ndarray, optional
        Nonnegative multipliers for ``G x <= h_u`` and ``h_l <= G x``, each
        shape ``(B, m)``.
    z_xu, z_xl : np.ndarray, optional
        Nonnegative multipliers for ``x <= x_u`` and ``x_l <= x``, each shape
        ``(B, n)``.

    Returns
    -------
    BatchedKKTResidual
        ``primal_residual`` is always populated; ``dual_residual``,
        ``complementarity_residual`` and ``duality_gap`` are populated only
        when at least one dual block is supplied (else ``nan``).
    """
    x = np.asarray(x, dtype=np.float64)
    B, n = x.shape
    P = _dense(data.P)
    c = np.asarray(data.c, dtype=np.float64)

    # ---- Primal feasibility (needs only x) ----
    A = None
    r_eq = np.zeros(B)
    if data.A is not None and data.b is not None:
        A = _dense(data.A)
        b = np.asarray(data.b, dtype=np.float64)
        Ax = _bmv(A, x)
        r_eq = _binf(Ax - b) / (1.0 + np.maximum(_binf(Ax), _binf(b)))

    G = None
    Gx = None
    r_ineq = np.zeros(B)
    if data.G is not None:
        G = _dense(data.G)
        Gx = _bmv(G, x)
        viol = np.zeros_like(Gx)
        if data.h_u is not None:
            hu = np.asarray(data.h_u, dtype=np.float64)
            fin = np.isfinite(hu)
            viol = np.where(fin, np.maximum(viol, Gx - hu), viol)
        if data.h_l is not None:
            hl = np.asarray(data.h_l, dtype=np.float64)
            fin = np.isfinite(hl)
            viol = np.where(fin, np.maximum(viol, hl - Gx), viol)
        r_ineq = _binf(viol) / (1.0 + _binf(Gx))

    box_viol = np.zeros((B, n))
    if data.x_u is not None:
        xu = np.asarray(data.x_u, dtype=np.float64)
        fin = np.isfinite(xu)
        box_viol = np.where(fin, np.maximum(box_viol, x - xu), box_viol)
    if data.x_l is not None:
        xl = np.asarray(data.x_l, dtype=np.float64)
        fin = np.isfinite(xl)
        box_viol = np.where(fin, np.maximum(box_viol, xl - x), box_viol)
    r_box = _binf(box_viol) / (1.0 + _binf(x))

    primal_residual = np.maximum.reduce([r_eq, r_ineq, r_box])

    # ---- Dual-dependent residuals ----
    if all(v is None for v in (y, z_u, z_l, z_xu, z_xl)):
        nan = np.full(B, np.nan)
        return BatchedKKTResidual(
            primal_residual=primal_residual,
            dual_residual=nan.copy(),
            complementarity_residual=nan.copy(),
            duality_gap=nan.copy())

    Px = _bmv(P, x)

    # Stationarity grad = P x + c + A^T y + G^T (z_u - z_l) + (z_xu - z_xl).
    grad = Px + c
    scale_terms = [_binf(Px), _binf(c)]
    if y is not None and A is not None:
        y = np.asarray(y, dtype=np.float64)
        Aty = _btmv(A, y)
        grad = grad + Aty
        scale_terms.append(_binf(Aty))
    if G is not None and (z_u is not None or z_l is not None):
        m = G.shape[1]
        zu = np.asarray(z_u, dtype=np.float64) if z_u is not None else np.zeros((B, m))
        zl = np.asarray(z_l, dtype=np.float64) if z_l is not None else np.zeros((B, m))
        Gtl = _btmv(G, zu - zl)
        grad = grad + Gtl
        scale_terms.append(_binf(Gtl))
    if z_xu is not None or z_xl is not None:
        mxu = np.asarray(z_xu, dtype=np.float64) if z_xu is not None else np.zeros((B, n))
        mxl = np.asarray(z_xl, dtype=np.float64) if z_xl is not None else np.zeros((B, n))
        grad = grad + (mxu - mxl)
        scale_terms.append(_binf(mxu - mxl))
    r_stat = _binf(grad) / (1.0 + np.maximum.reduce(scale_terms))

    # Complementarity ||z .* slack|| and multiplier-sign violations.
    obj = 0.5 * np.einsum('bn,bn->b', x, Px) + np.einsum('bn,bn->b', c, x)
    obj_scale = 1.0 + np.abs(obj)
    comp = np.zeros(B)
    sign = np.zeros(B)
    dual_norms = [np.zeros(B)]

    def _accumulate(z, slack, finite_mask):
        # z, slack: (B, k); finite_mask marks rows whose bound exists.
        nonlocal comp, sign
        dual_norms.append(_binf(z))
        comp = np.maximum(comp, _binf(np.where(finite_mask, z * slack, 0.0)))
        sign = np.maximum(sign, _binf(np.maximum(-z, 0.0)))             # z >= 0
        sign = np.maximum(sign, _binf(np.where(~finite_mask, z, 0.0)))  # z = 0 if no bound

    if G is not None and Gx is not None:
        if z_u is not None:
            hu = (np.asarray(data.h_u, dtype=np.float64) if data.h_u is not None
                  else np.full((B, G.shape[1]), np.inf))
            fin = np.isfinite(hu)
            _accumulate(np.asarray(z_u, dtype=np.float64),
                        np.where(fin, hu - Gx, 0.0), fin)
        if z_l is not None:
            hl = (np.asarray(data.h_l, dtype=np.float64) if data.h_l is not None
                  else np.full((B, G.shape[1]), -np.inf))
            fin = np.isfinite(hl)
            _accumulate(np.asarray(z_l, dtype=np.float64),
                        np.where(fin, Gx - hl, 0.0), fin)
    if z_xu is not None:
        xu = (np.asarray(data.x_u, dtype=np.float64) if data.x_u is not None
              else np.full((B, n), np.inf))
        fin = np.isfinite(xu)
        _accumulate(np.asarray(z_xu, dtype=np.float64),
                    np.where(fin, xu - x, 0.0), fin)
    if z_xl is not None:
        xl = (np.asarray(data.x_l, dtype=np.float64) if data.x_l is not None
              else np.full((B, n), -np.inf))
        fin = np.isfinite(xl)
        _accumulate(np.asarray(z_xl, dtype=np.float64),
                    np.where(fin, x - xl, 0.0), fin)

    complementarity_residual = comp / obj_scale
    dual_residual = np.maximum(r_stat, sign / (1.0 + np.maximum.reduce(dual_norms)))

    # ---- Duality gap (relative primal-dual objective gap) ----
    # gap = primal_obj - dual_obj
    #     = x'Px + c'x + b'y + h_u'z_u - h_l'z_l + x_u'z_xu - x_l'z_xl,
    # with bound dot-products taken over finite-bound rows only.
    primal_obj = obj
    gap = np.einsum('bn,bn->b', x, Px) + np.einsum('bn,bn->b', c, x)
    if y is not None and data.A is not None and data.b is not None:
        gap = gap + np.einsum('bp,bp->b', np.asarray(data.b, dtype=np.float64), y)
    if z_u is not None and data.h_u is not None:
        gap = gap + _finite_dot(np.asarray(data.h_u, dtype=np.float64),
                                np.asarray(z_u, dtype=np.float64))
    if z_l is not None and data.h_l is not None:
        gap = gap - _finite_dot(np.asarray(data.h_l, dtype=np.float64),
                                np.asarray(z_l, dtype=np.float64))
    if z_xu is not None and data.x_u is not None:
        gap = gap + _finite_dot(np.asarray(data.x_u, dtype=np.float64),
                                np.asarray(z_xu, dtype=np.float64))
    if z_xl is not None and data.x_l is not None:
        gap = gap - _finite_dot(np.asarray(data.x_l, dtype=np.float64),
                                np.asarray(z_xl, dtype=np.float64))
    dual_obj = primal_obj - gap
    duality_gap = np.abs(gap) / (1.0 + np.abs(primal_obj) + np.abs(dual_obj))

    return BatchedKKTResidual(
        primal_residual=primal_residual,
        dual_residual=dual_residual,
        complementarity_residual=complementarity_residual,
        duality_gap=duality_gap)


def kkt_residuals_from_result(data, result) -> BatchedKKTResidual:
    """Convenience wrapper: pull ``x`` and the split duals from a BatchedQPResult.

    Equivalent to calling :func:`batched_kkt_residuals` with the result's
    primal and dual fields. Dual blocks the solver did not report are None and
    are simply skipped, so a primal-only result yields ``primal_residual`` only.
    """
    return batched_kkt_residuals(
        data, result.x,
        y=result.y,
        z_u=result.z_u, z_l=result.z_l,
        z_xu=result.z_xu, z_xl=result.z_xl,
    )
