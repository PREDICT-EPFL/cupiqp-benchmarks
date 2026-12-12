"""Batched PIQP, dense backend, with OpenMP (numpy interface)."""

import ctypes

import numpy as np

from . import _ffi
from ._common import BatchedBase


class DenseBatchedSolver(BatchedBase):
    """Solve a batch of dense QPs with one PIQP ``DenseSolver`` per OpenMP thread.

    All problems of a batch share their dimensions and which blocks exist;
    values differ. Every array has the batch index first and is converted to
    C-contiguous float64 if needed (a copy only when it is not already):

        P (B, n, n) symmetric, c (B, n), A (B, p, n), b (B, p),
        G (B, m, n), h_l (B, m), h_u (B, m), x_l (B, n), x_u (B, n)

    Absent blocks are ``None``; infinite bounds are ``+-inf``. With
    ``dtype="float32"`` the whole solve runs in single precision (use a
    tolerance of about 1e-4 or looser).

    Example::

        solver = DenseBatchedSolver(num_threads=8, eps_abs=1e-5)
        solver.setup(P, c, x_l=x_l, x_u=x_u)
        result = solver.solve()          # result.x, result.status, result.iter
        solver.update(c=new_c)           # new values of the same structure
        result = solver.solve()

    Parameters
    ----------
    num_threads : number of OpenMP threads (one solver each). Ignored if
        ``cpus`` is given.
    cpus : optional list of core ids; thread ``k`` is pinned to ``cpus[k]``.
    eps_abs, eps_rel, eps_duality_gap_abs, eps_duality_gap_rel, max_iter :
        PIQP stopping settings (PIQP defaults; the gap tolerances default to
        the residual ones' values if left ``None``).
    dtype : "float64" (default) or "float32".
    dynamic_schedule, dynamic_chunk : use a dynamic OpenMP loop schedule with
        the given chunk size instead of static contiguous chunks.
    """

    _kind = "dense"
    _FIELDS = ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u")

    def setup(self, P, c, A=None, b=None, G=None, h_l=None, h_u=None, x_l=None, x_u=None):
        """Store the data and build the solvers (on problem 0). Call once."""
        P = np.ascontiguousarray(P, dtype=self.dtype)
        if P.ndim != 3 or P.shape[1] != P.shape[2]:
            raise ValueError(f"P must have shape (B, n, n), got {P.shape}")
        B, n, _ = P.shape
        p = 0 if A is None else np.shape(A)[1]
        m = 0 if G is None else np.shape(G)[1]
        if (A is None) != (b is None):
            raise ValueError("A and b must be given together")
        if G is not None and h_l is None and h_u is None:
            raise ValueError("G needs h_l and/or h_u")
        if G is None and (h_l is not None or h_u is not None):
            raise ValueError("h_l / h_u need G")
        self.B, self.n, self.p, self.m = B, n, p, m
        self._data = dict(
            P=P, c=self._vec("c", c, (B, n)), A=self._vec("A", A, (B, p, n)), b=self._vec("b", b, (B, p)),
            G=self._vec("G", G, (B, m, n)), h_l=self._vec("h_l", h_l, (B, m)),
            h_u=self._vec("h_u", h_u, (B, m)), x_l=self._vec("x_l", x_l, (B, n)),
            x_u=self._vec("x_u", x_u, (B, n)))
        self._check_symmetric()
        self._make_result()
        self._check(_ffi.lib().piqp_dense_setup(self._handle, self._batch()))
        self._is_setup = True

    def update(self, **arrays):
        """Replace the values of some arrays (same shapes and blocks as in ``setup``)."""
        if not self._is_setup:
            raise RuntimeError("call setup() first")
        shapes = dict(P=(self.B, self.n, self.n), c=(self.B, self.n), A=(self.B, self.p, self.n),
                      b=(self.B, self.p), G=(self.B, self.m, self.n), h_l=(self.B, self.m),
                      h_u=(self.B, self.m), x_l=(self.B, self.n), x_u=(self.B, self.n))
        for name, value in arrays.items():
            if name not in self._FIELDS:
                raise TypeError(f"unknown field {name!r}")
            if self._data[name] is None:
                raise ValueError(f"{name} was not given to setup(), it cannot be added later")
            self._data[name] = self._vec(name, value, shapes[name])
        if "P" in arrays:
            self._check_symmetric()

    def solve(self):
        """Solve every problem of the batch in parallel; returns a ``BatchedResult``."""
        if not self._is_setup:
            raise RuntimeError("call setup() first")
        r = self.result
        self._check(_ffi.lib().piqp_dense_solve(
            self._handle, self._batch(), _ffi.ptr(r.x), _ffi.ptr(r.status, ctypes.c_int),
            _ffi.ptr(r.iter, ctypes.c_int)))
        return r

    def _check_symmetric(self):
        P = self._data["P"]
        if not np.allclose(P, P.transpose(0, 2, 1), rtol=0.0, atol=(1e-12 if self.dtype == np.float64 else 1e-5) * max(1.0, float(np.abs(P).max()))):
            raise ValueError("P must be symmetric (PIQP reads its upper triangle)")

    def _batch(self):
        d = self._data
        return ctypes.byref(_ffi.DenseBatch(
            B=self.B, n=self.n, p=self.p, m=self.m,
            **{k: _ffi.ptr(d[k]) for k in self._FIELDS}))
