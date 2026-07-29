"""Solution-quality check for single-QP benchmark results.

A speed benchmark is only meaningful if every solver reaches the same
accuracy. Each solver in this suite is told to solve to ``tol_abs``, but
that number means different things across solver families (interior-point
duality gap vs ADMM primal/dual residual vs augmented-Lagrangian
tolerance), and the harness otherwise trusts each solver's self-reported
"solved" flag. This module provides an independent, solver-agnostic check
so that timing comparisons can be restricted to solves that actually
converged.

Given a solution to the canonical QP

    min  0.5 x^T P x + c^T x
    s.t. A x = b
         h_l <= G x <= h_u
         x_l <= x <= x_u

the function :func:`kkt_residuals` returns normalized (relative) residuals
for the KKT conditions. Only the primal solution ``x`` is required; if the
dual variables are also supplied (equality multiplier ``y``, signed
inequality multiplier ``lam``, signed bound multiplier ``mu``) the
stationarity, complementarity, and dual-sign residuals are computed too.

Sign convention for the multipliers
    Stationarity is  P x + c + A^T y + G^T lam + mu = 0.
    ``lam`` and ``mu`` are *signed* two-sided multipliers: a row is
    positive when its upper bound is active, negative when its lower bound
    is active, and zero when inactive. This matches the OSQP/QPALM/cuPIQP
    convention directly; conic solvers (Clarabel, qoco, ...) split each
    two-sided row into two non-negative rows and must recombine them as
    ``lam_i = lam_upper_i - lam_lower_i`` before calling this function.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp

# NOTE: this module deliberately does NOT import single_solver_interface
# (and therefore not cupy/torch). kkt_residuals only duck-types the data
# object (it reads .P/.A/.b/.G/.h_l/.h_u/.x_l/.x_u/.n), and the plotting
# scripts import the quality gate below without needing a GPU stack.


@dataclass
class KKTResidual:
    """Relative KKT residuals for one QP solution.

    Each field is a dimensionless relative residual (smaller is better).
    Fields that need dual variables are ``nan`` when no duals were given.

    Attributes
    ----------
    r_stat : float
        Stationarity residual ``||P x + c + A^T y + G^T lam + mu||`` over a
        scale factor. ``nan`` without duals.
    r_eq, r_ineq, r_box : float
        Primal-feasibility residuals for the equality, inequality, and box
        constraints. Computed from ``x`` alone.
    r_comp : float
        Complementary-slackness residual. ``nan`` without duals.
    r_dual_sign : float
        Dual-feasibility (multiplier sign) residual. ``nan`` without duals.
    has_duals : bool
        Whether dual-dependent residuals were computed.
    """
    r_stat: float = float('nan')
    r_eq: float = 0.0
    r_ineq: float = 0.0
    r_box: float = 0.0
    r_comp: float = float('nan')
    r_dual_sign: float = float('nan')
    has_duals: bool = False

    @property
    def r_primal(self) -> float:
        """Worst primal-feasibility residual (equality, inequality, box)."""
        return max(self.r_eq, self.r_ineq, self.r_box)

    @property
    def r_kkt(self) -> float:
        """Worst residual across every component that was computed.

        Components that need duals but weren't supplied (``nan``) are
        ignored, so this reduces to the primal residual for a primal-only
        check.
        """
        vals = [self.r_eq, self.r_ineq, self.r_box,
                self.r_stat, self.r_comp, self.r_dual_sign]
        finite = [v for v in vals if np.isfinite(v)]
        return max(finite) if finite else float('nan')

    def valid(self, tol: float) -> bool:
        """True if the worst computed residual is at or below ``tol``."""
        r = self.r_kkt
        return bool(np.isfinite(r) and r <= tol)

    def as_dict(self) -> dict:
        """Plain-dict view with JSON-serializable floats, for result rows."""
        return dict(
            r_stat=float(self.r_stat),
            r_eq=float(self.r_eq),
            r_ineq=float(self.r_ineq),
            r_box=float(self.r_box),
            r_comp=float(self.r_comp),
            r_dual_sign=float(self.r_dual_sign),
            r_primal=float(self.r_primal),
            r_kkt=float(self.r_kkt),
            has_duals=bool(self.has_duals),
        )


def _inf_norm(v: Optional[np.ndarray]) -> float:
    """Infinity norm of a vector, treating None/empty as 0."""
    if v is None:
        return 0.0
    v = np.asarray(v)
    return float(np.max(np.abs(v))) if v.size else 0.0


def _matvec(M, v) -> np.ndarray:
    """``M @ v`` as a flat float array; handles scipy-sparse and dense M."""
    out = M @ v
    return np.asarray(out).ravel()


def kkt_residuals(
    data,
    x: np.ndarray,
    y: Optional[np.ndarray] = None,
    lam: Optional[np.ndarray] = None,
    mu: Optional[np.ndarray] = None,
) -> KKTResidual:
    """Compute relative KKT residuals for a QP solution.

    Parameters
    ----------
    data : SingleQPData
        The original problem (canonical form). Matrices may be sparse or
        dense; +/-inf bounds are skipped where they appear.
    x : np.ndarray
        Primal solution, length ``data.n``.
    y : np.ndarray, optional
        Equality-constraint multipliers, length ``data.p``.
    lam : np.ndarray, optional
        Signed inequality multipliers, length ``data.m`` (see module
        docstring for the sign convention).
    mu : np.ndarray, optional
        Signed bound multipliers, length ``data.n``.

    Returns
    -------
    KKTResidual
        Primal residuals are always populated; stationarity,
        complementarity, and dual-sign residuals are populated only when
        the corresponding duals are supplied.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = data.n
    res = KKTResidual()

    # ---- Primal feasibility (needs only x) ----
    if data.A is not None and data.b is not None:
        Ax = _matvec(data.A, x)
        b = np.asarray(data.b, dtype=np.float64).ravel()
        res.r_eq = _inf_norm(Ax - b) / (1.0 + max(_inf_norm(Ax), _inf_norm(b)))

    Gx = None
    if data.G is not None:
        Gx = _matvec(data.G, x)
        viol = np.zeros_like(Gx)
        if data.h_u is not None:
            hu = np.asarray(data.h_u, dtype=np.float64).ravel()
            fin = np.isfinite(hu)
            viol[fin] = np.maximum(viol[fin], Gx[fin] - hu[fin])
        if data.h_l is not None:
            hl = np.asarray(data.h_l, dtype=np.float64).ravel()
            fin = np.isfinite(hl)
            viol[fin] = np.maximum(viol[fin], hl[fin] - Gx[fin])
        res.r_ineq = _inf_norm(viol) / (1.0 + _inf_norm(Gx))

    box_viol = np.zeros(n)
    if data.x_u is not None:
        xu = np.asarray(data.x_u, dtype=np.float64).ravel()
        fin = np.isfinite(xu)
        box_viol[fin] = np.maximum(box_viol[fin], x[fin] - xu[fin])
    if data.x_l is not None:
        xl = np.asarray(data.x_l, dtype=np.float64).ravel()
        fin = np.isfinite(xl)
        box_viol[fin] = np.maximum(box_viol[fin], xl[fin] - x[fin])
    res.r_box = _inf_norm(box_viol) / (1.0 + _inf_norm(x))

    # ---- Dual-dependent residuals ----
    # Computed only if at least one multiplier block is supplied. A block
    # that is absent contributes nothing to stationarity (treated as zero).
    if y is None and lam is None and mu is None:
        return res

    res.has_duals = True

    Px = _matvec(data.P, x)
    c = np.asarray(data.c, dtype=np.float64).ravel()
    grad = Px + c
    scale_terms = [_inf_norm(Px), _inf_norm(c)]

    if y is not None and data.A is not None:
        y = np.asarray(y, dtype=np.float64).ravel()
        Aty = _matvec(data.A.T if sp.issparse(data.A) else np.asarray(data.A).T, y)
        grad = grad + Aty
        scale_terms.append(_inf_norm(Aty))

    if lam is not None and data.G is not None:
        lam = np.asarray(lam, dtype=np.float64).ravel()
        Gtl = _matvec(data.G.T if sp.issparse(data.G) else np.asarray(data.G).T, lam)
        grad = grad + Gtl
        scale_terms.append(_inf_norm(Gtl))

    if mu is not None:
        mu = np.asarray(mu, dtype=np.float64).ravel()
        grad = grad + mu
        scale_terms.append(_inf_norm(mu))

    res.r_stat = _inf_norm(grad) / (1.0 + max(scale_terms))

    # Objective scale, used to normalize complementarity (a product of
    # multiplier and constraint slack has objective-like units).
    obj = float(0.5 * np.dot(x, Px) + np.dot(c, x))
    obj_scale = 1.0 + abs(obj)

    comp = 0.0
    sign_viol = 0.0

    if lam is not None and data.G is not None and Gx is not None:
        lam_p = np.maximum(lam, 0.0)   # upper-active part
        lam_m = np.maximum(-lam, 0.0)  # lower-active part
        if data.h_u is not None:
            hu = np.asarray(data.h_u, dtype=np.float64).ravel()
            fin = np.isfinite(hu)
            comp = max(comp, _inf_norm(lam_p[fin] * (hu[fin] - Gx[fin])))
            # A positive multiplier on a row with no finite upper bound is
            # a dual-feasibility violation.
            sign_viol = max(sign_viol, _inf_norm(lam_p[~fin]))
        else:
            sign_viol = max(sign_viol, _inf_norm(lam_p))
        if data.h_l is not None:
            hl = np.asarray(data.h_l, dtype=np.float64).ravel()
            fin = np.isfinite(hl)
            comp = max(comp, _inf_norm(lam_m[fin] * (Gx[fin] - hl[fin])))
            sign_viol = max(sign_viol, _inf_norm(lam_m[~fin]))
        else:
            sign_viol = max(sign_viol, _inf_norm(lam_m))

    if mu is not None:
        mu_p = np.maximum(mu, 0.0)
        mu_m = np.maximum(-mu, 0.0)
        if data.x_u is not None:
            xu = np.asarray(data.x_u, dtype=np.float64).ravel()
            fin = np.isfinite(xu)
            comp = max(comp, _inf_norm(mu_p[fin] * (xu[fin] - x[fin])))
            sign_viol = max(sign_viol, _inf_norm(mu_p[~fin]))
        else:
            sign_viol = max(sign_viol, _inf_norm(mu_p))
        if data.x_l is not None:
            xl = np.asarray(data.x_l, dtype=np.float64).ravel()
            fin = np.isfinite(xl)
            comp = max(comp, _inf_norm(mu_m[fin] * (x[fin] - xl[fin])))
            sign_viol = max(sign_viol, _inf_norm(mu_m[~fin]))
        else:
            sign_viol = max(sign_viol, _inf_norm(mu_m))

    lam_scale = 1.0 + max(_inf_norm(lam), _inf_norm(mu))
    res.r_comp = comp / obj_scale
    res.r_dual_sign = sign_viol / lam_scale
    return res


# ============================================================================
# Cross-solver quality gate (operates on the benchmark result rows)
# ============================================================================
#
# The functions below work purely on the list of result dicts written by the
# workers (each row carries a ``kkt`` sub-dict from KKTResidual.as_dict, an
# ``obj``, a ``finite`` flag, an ``N`` size, and a ratio field). They import
# nothing heavy, so plotting scripts can apply the gate without a GPU stack.


def _cell_key(row):
    """Identify the problem instance a row belongs to (size + aspect ratio).

    Within one benchmark sweep the total size ``N`` is monotonic in the
    swept dimension, so ``(N, ratio)`` uniquely identifies a cell shared by
    every solver. The ratio field is named differently per problem family.
    """
    ratio = row.get('m_n_ratio', row.get('k_n_ratio', None))
    return (row.get('N'), ratio)


def annotate_quality(results, tol_check: float = 1e-4):
    """Tag each benchmark row with an objective gap and a validity flag.

    A solve is considered *valid* when it is finite, its KKT residual is at
    or below ``tol_check``, and its objective matches the best
    primal-feasible objective for the same problem cell (to within
    ``tol_check``). The per-cell reference objective is the smallest
    objective among the primal-feasible solves of that cell, so no extra
    solve is needed -- the check reuses the values already in the JSON.

    Restricting the speed comparison to valid solves is what makes the
    benchmark fair: a solver that quits early (loose accuracy, wrong
    optimum, or an infeasible point) is excluded from the timing plot
    instead of looking artificially fast.

    Adds ``obj_gap`` (relative objective gap, ``nan`` if no reference) and
    ``valid`` (bool) to every row in place, and returns ``results``.
    """
    from collections import defaultdict

    pool = defaultdict(list)
    for r in results:
        if not r.get('finite'):
            continue
        rprim = (r.get('kkt') or {}).get('r_primal', float('nan'))
        obj = r.get('obj', float('nan'))
        if (np.isfinite(rprim) and rprim <= tol_check
                and obj is not None and np.isfinite(obj)):
            pool[_cell_key(r)].append(float(obj))
    fstar = {cell: min(vals) for cell, vals in pool.items() if vals}

    for r in results:
        rkkt = (r.get('kkt') or {}).get('r_kkt', float('nan'))
        obj = r.get('obj', float('nan'))
        f = fstar.get(_cell_key(r))
        if f is not None and obj is not None and np.isfinite(obj):
            gap = abs(float(obj) - f) / (1.0 + abs(f))
        else:
            gap = float('nan')
        r['obj_gap'] = float(gap)
        r['valid'] = bool(
            r.get('finite') and np.isfinite(rkkt) and rkkt <= tol_check
            and np.isfinite(gap) and gap <= tol_check)
    return results


def summarize_quality(results) -> None:
    """Print a per-solver tally of valid / KKT-failed / solver-failed cells.

    Makes the gate's effect explicit on the console: how many cells each
    solver actually passed, versus produced a low-quality solution, versus
    failed outright. Run :func:`annotate_quality` first.
    """
    from collections import defaultdict

    tally = defaultdict(lambda: [0, 0, 0])  # [valid, kkt_failed, failed]
    for r in results:
        name = r.get('solver_name', '?')
        if not r.get('finite'):
            tally[name][2] += 1
        elif r.get('valid'):
            tally[name][0] += 1
        else:
            tally[name][1] += 1

    print("\nSolution-quality gate  (valid / KKT-failed / solver-failed):")
    for name in sorted(tally):
        v, kf, f = tally[name]
        print(f"  {name:18s} {v:3d} valid   {kf:3d} KKT-failed   {f:3d} failed")
