"""Solver-independent checks of QP solutions, computed from the raw problem data."""

import numpy as np


def objective(data, x):
    """Objective value 0.5 x^T P x + c^T x of every problem, shape (B,)."""
    return 0.5 * np.einsum("bi,bij,bj->b", x, data.P, x) + np.einsum("bi,bi->b", data.c, x)


def max_violation(data, x) -> float:
    """Largest violation of any constraint over the whole batch (0 if feasible)."""
    viol = np.zeros(x.shape[0])
    if data.A is not None:
        viol = np.maximum(viol, np.abs(np.einsum("bpn,bn->bp", data.A, x) - data.b).max(axis=1))
    if data.G is not None:
        g = np.einsum("bmn,bn->bm", data.G, x)
        if data.h_u is not None:
            viol = np.maximum(viol, (g - data.h_u).max(axis=1))
        if data.h_l is not None:
            viol = np.maximum(viol, (data.h_l - g).max(axis=1))
    if data.x_u is not None:
        viol = np.maximum(viol, (x - data.x_u).max(axis=1))
    if data.x_l is not None:
        viol = np.maximum(viol, (data.x_l - x).max(axis=1))
    return float(viol.max())
