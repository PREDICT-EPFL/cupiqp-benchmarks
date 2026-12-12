"""Batched PIQP, sparse backend, with OpenMP (numpy interface)."""

import ctypes

import numpy as np

from . import _ffi
from ._common import BatchedBase, vec


def csr_from_dense(mats, upper: bool = False):
    """Shared-pattern CSR of a batch of dense matrices ``(B, r, n)``.

    The pattern is the union over the batch of the nonzero positions (so a
    value that is zero in one problem but not in another is kept); with
    ``upper=True`` only the upper triangle (``col >= row``) is kept, which is
    all PIQP reads of ``P``. Returns ``(indptr, indices, values)`` with int32
    index arrays and values of shape ``(B, nnz)``.
    """
    mats = np.asarray(mats)
    mask = np.any(mats != 0.0, axis=0)
    if upper:
        mask = np.triu(mask)
    rows, cols = np.nonzero(mask)                       # row-major == CSR order, columns sorted
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=mask.shape[0]))])
    return (indptr.astype(np.int32), cols.astype(np.int32),
            np.ascontiguousarray(mats[:, rows, cols], dtype=np.float64))


class _Csr:
    """A shared-pattern CSR batch checked and converted for the C interface."""

    def __init__(self, name, csr, B, rows, cols, dtype):
        indptr, indices, values = csr
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.nnz = int(self.indices.shape[0])
        if self.indptr.shape != (rows + 1,) or self.indptr[0] != 0 or self.indptr[-1] != self.nnz:
            raise ValueError(f"{name}: indptr must have length {rows + 1} and end at nnz = {self.nnz}")
        if self.nnz and (self.indices.min() < 0 or self.indices.max() >= cols):
            raise ValueError(f"{name}: column index out of range")
        self.dtype = dtype
        self.values = vec(f"{name} values", values, (B, self.nnz), dtype)

    def replace_values(self, name, values, B):
        self.values = vec(f"{name} values", values, (B, self.nnz), self.dtype)


class SparseBatchedSolver(BatchedBase):
    """Solve a batch of sparse QPs with one PIQP ``SparseSolver`` per OpenMP thread.

    Every array has the batch index first (see ``DenseBatchedSolver``). The
    matrices ``P`` (n x n), ``A`` (p x n) and ``G`` (m x n) are passed as
    ``(indptr, indices, values)``: one CSR sparsity pattern shared by all
    problems (column indices sorted within each row) and per-problem values of
    shape ``(B, nnz)``. For ``P`` the pattern may be the full matrix or its
    upper triangle; the upper triangle is enough and cheaper. ``csr_from_dense``
    builds such a tuple from dense ``(B, r, n)`` arrays.

    Example::

        solver = SparseBatchedSolver(num_threads=8, eps_abs=1e-5)
        solver.setup(csr_from_dense(P, upper=True), c, x_l=x_l, x_u=x_u)
        result = solver.solve()
        solver.update(P=P_values, c=new_c)       # values (B, nnz) of the same pattern

    Threading and settings parameters are those of ``DenseBatchedSolver``. ``dtype="float32"``
    is accepted, but in our tests PIQP's sparse backend did not converge in single
    precision (the dense backend does), so use float64 here.
    """

    _kind = "sparse"

    def setup(self, P, c, A=None, b=None, G=None, h_l=None, h_u=None, x_l=None, x_u=None):
        """Store the data and build the solvers (on problem 0). Call once."""
        c = np.ascontiguousarray(c, dtype=self.dtype)
        if c.ndim != 2:
            raise ValueError(f"c must have shape (B, n), got {c.shape}")
        B, n = c.shape
        p = 0 if A is None else int(len(A[0]) - 1)
        m = 0 if G is None else int(len(G[0]) - 1)
        if (A is None) != (b is None):
            raise ValueError("A and b must be given together")
        if G is not None and h_l is None and h_u is None:
            raise ValueError("G needs h_l and/or h_u")
        if G is None and (h_l is not None or h_u is not None):
            raise ValueError("h_l / h_u need G")
        self.B, self.n, self.p, self.m = B, n, p, m
        self._P = _Csr("P", P, B, n, n, self.dtype)
        self._A = _Csr("A", A, B, p, n, self.dtype) if A is not None else None
        self._G = _Csr("G", G, B, m, n, self.dtype) if G is not None else None
        self._vectors = dict(c=c, b=self._vec("b", b, (B, p)), h_l=self._vec("h_l", h_l, (B, m)),
                             h_u=self._vec("h_u", h_u, (B, m)), x_l=self._vec("x_l", x_l, (B, n)),
                             x_u=self._vec("x_u", x_u, (B, n)))
        self._make_result()
        self._check(_ffi.lib().piqp_sparse_setup(self._handle, self._batch()))
        self._is_setup = True

    def update(self, P=None, A=None, G=None, **vectors):
        """Replace values: ``P``, ``A``, ``G`` as ``(B, nnz)`` values of the setup pattern, and
        any of ``c, b, h_l, h_u, x_l, x_u`` as ``(B, .)`` arrays."""
        if not self._is_setup:
            raise RuntimeError("call setup() first")
        for name, values, mat in (("P", P, self._P), ("A", A, self._A), ("G", G, self._G)):
            if values is not None:
                if mat is None:
                    raise ValueError(f"{name} was not given to setup(), it cannot be added later")
                mat.replace_values(name, values, self.B)
        shapes = dict(c=(self.B, self.n), b=(self.B, self.p), h_l=(self.B, self.m),
                      h_u=(self.B, self.m), x_l=(self.B, self.n), x_u=(self.B, self.n))
        for name, value in vectors.items():
            if name not in shapes:
                raise TypeError(f"unknown field {name!r}")
            if self._vectors[name] is None:
                raise ValueError(f"{name} was not given to setup(), it cannot be added later")
            self._vectors[name] = self._vec(name, value, shapes[name])

    def solve(self):
        """Solve every problem of the batch in parallel; returns a ``BatchedResult``."""
        if not self._is_setup:
            raise RuntimeError("call setup() first")
        r = self.result
        self._check(_ffi.lib().piqp_sparse_solve(
            self._handle, self._batch(), _ffi.ptr(r.x), _ffi.ptr(r.status, ctypes.c_int),
            _ffi.ptr(r.iter, ctypes.c_int)))
        return r

    def _batch(self):
        v = self._vectors

        def mat(csr):
            if csr is None:
                return dict(indptr=None, indices=None, nnz=0, values=None)
            return dict(indptr=_ffi.ptr(csr.indptr, ctypes.c_int), indices=_ffi.ptr(csr.indices, ctypes.c_int),
                        nnz=csr.nnz, values=_ffi.ptr(csr.values))

        P, A, G = mat(self._P), mat(self._A), mat(self._G)
        return ctypes.byref(_ffi.SparseBatch(
            B=self.B, n=self.n, p=self.p, m=self.m,
            P_indptr=P["indptr"], P_indices=P["indices"], P_nnz=P["nnz"], P_values=P["values"],
            A_indptr=A["indptr"], A_indices=A["indices"], A_nnz=A["nnz"], A_values=A["values"],
            G_indptr=G["indptr"], G_indices=G["indices"], G_nnz=G["nnz"], G_values=G["values"],
            **{k: _ffi.ptr(v[k]) for k in ("c", "b", "h_l", "h_u", "x_l", "x_u")}))
