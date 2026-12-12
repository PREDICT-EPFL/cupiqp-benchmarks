"""Convert a ``GeneralOcpDataHost`` into the equivalent flat ``SparseQPDataHost`` (stacked variable order).

The variables are ``z = [x_0; u_0; x_1; u_1; ...; x_{N-1}; u_{N-1}; x_N]``, so the solution of a flat sparse solver is
directly comparable with the flat solution of the multistage solvers. The rows are

* ``A z = b``: the stage dynamics ``A_k x_k + B_k u_k - x_{k+1} = -b_k`` (``k < N``), then the initial state ``x_0 = x0``;
* ``lg <= G z <= ug``: the general inequalities ``C_k x_k + D_k u_k`` of the stages ``k < N`` (the terminal rows act on ``x_N``
  only, must be identically zero and are dropped);
* ``x_l <= z <= x_u``: the input bounds (and the state bounds, if any); other entries are unbounded.

Cost cross terms ``S_k`` (if any) fill the blocks ``P[u_k, x_k]`` and ``P[x_k, u_k]``.

The sparsity pattern of every matrix is the union over the batch of the nonzero positions of its blocks, so that one pattern
serves all problems; the values are stored per problem in CSR order.
"""
import numpy as np
import scipy.sparse as sp

from .base import GeneralOcpDataHost, SparseQPDataHost


def _stage(d: GeneralOcpDataHost, name: str, k: int):
    """Block ``k`` of ``name`` as ``(B, ...)`` (shared fields are broadcast), or ``None`` for an absent field."""
    a = getattr(d, name)
    if a is None:
        return None
    a = np.asarray(a)
    if a.shape == d.stage_shape(name):
        return np.broadcast_to(a[k], (d.B_size,) + a.shape[1:])
    return a[:, k]


class _Coo:
    """Blocks of a matrix collected as (row, col, values (B, m)) and sorted into shared-pattern CSR."""

    def __init__(self, shape):
        self.shape, self.rows, self.cols, self.vals = shape, [], [], []

    def add(self, r0, c0, block):
        """``block`` (B, r, c) at the offset ``(r0, c0)``; only the positions nonzero for some problem are kept."""
        mask = np.any(block != 0.0, axis=0)
        r, c = np.nonzero(mask)
        if len(r):
            self.rows.append(r0 + r); self.cols.append(c0 + c); self.vals.append(block[:, r, c])

    def csr(self):
        rows, cols = np.concatenate(self.rows), np.concatenate(self.cols)
        vals = np.concatenate(self.vals, axis=1)
        order = np.lexsort((cols, rows))
        rows, cols, vals = rows[order], cols[order], vals[:, order]
        assert not np.any((np.diff(rows) == 0) & (np.diff(cols) == 0)), "overlapping blocks"
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=self.shape[0]))]).astype(np.int32)
        pattern = sp.csr_matrix((np.ones(len(cols)), cols.astype(np.int32), indptr), shape=self.shape)
        return pattern, np.ascontiguousarray(vals)


def general_ocp_to_sparse(d: GeneralOcpDataHost) -> SparseQPDataHost:
    """The flat sparse QP of the OCP ``d``; see the module docstring."""
    B, N, nx, nu, ng = d.B_size, d.N, d.nx, d.nu, d.ng
    blk = nx + nu
    n = N * blk + nx
    eye = np.broadcast_to(np.eye(nx), (B, nx, nx))

    P = _Coo((n, n)); A = _Coo((N * nx + nx, n)); G = _Coo((N * ng, n))
    c = np.zeros((B, n)); b = np.zeros((B, N * nx + nx))
    for k in range(N):
        P.add(k * blk, k * blk, _stage(d, "Q", k))
        P.add(k * blk + nx, k * blk + nx, _stage(d, "R", k))
        if d.S is not None:                                     # cross term: P[u_k, x_k] = S_k, P[x_k, u_k] = S_k^T
            S_k = _stage(d, "S", k)
            P.add(k * blk + nx, k * blk, S_k)
            P.add(k * blk, k * blk + nx, np.swapaxes(S_k, -1, -2))
        A.add(k * nx, k * blk, _stage(d, "A", k))
        A.add(k * nx, k * blk + nx, _stage(d, "B", k))
        A.add(k * nx, (k + 1) * blk, -eye)
        if d.b is not None:
            b[:, k * nx:(k + 1) * nx] = -_stage(d, "b", k)
        if d.q is not None:
            c[:, k * blk:k * blk + nx] = _stage(d, "q", k)
        if d.r is not None:
            c[:, k * blk + nx:(k + 1) * blk] = _stage(d, "r", k)
        if ng:
            if d.C is not None:
                G.add(k * ng, k * blk, _stage(d, "C", k))
            G.add(k * ng, k * blk + nx, _stage(d, "D", k))
    P.add(N * blk, N * blk, _stage(d, "Q", N))
    if d.q is not None:
        c[:, N * blk:] = _stage(d, "q", N)
    A.add(N * nx, 0, eye)
    b[:, N * nx:] = d.x0
    if ng and d.C is not None:
        assert not np.any(_stage(d, "C", N)), "nonzero terminal general constraints are not supported"

    x_l = np.full((B, n), -np.inf); x_u = np.full((B, n), np.inf)
    for k in range(N + 1):
        for j, col in enumerate(d.idxbx or []):
            x_l[:, k * blk + col] = _stage(d, "lbx", k)[:, j]; x_u[:, k * blk + col] = _stage(d, "ubx", k)[:, j]
    for k in range(N):
        for j, col in enumerate(d.idxbu or []):
            x_l[:, k * blk + nx + col] = _stage(d, "lbu", k)[:, j]; x_u[:, k * blk + nx + col] = _stage(d, "ubu", k)[:, j]

    P_pat, P_val = P.csr(); A_pat, A_val = A.csr()
    out = dict(P=P_pat, P_values=P_val, c=c, A=A_pat, A_values=A_val, b=b, x_l=x_l, x_u=x_u)
    if ng:
        G_pat, G_val = G.csr()
        lg = np.stack([_stage(d, "lg", k) for k in range(N)], 1).reshape(B, N * ng) if d.lg is not None else None
        ug = np.stack([_stage(d, "ug", k) for k in range(N)], 1).reshape(B, N * ng) if d.ug is not None else None
        out.update(G=G_pat, G_values=G_val, h_l=lg, h_u=ug)
    return SparseQPDataHost(**out)
