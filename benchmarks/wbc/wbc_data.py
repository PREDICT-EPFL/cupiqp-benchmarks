"""Load the generated WBC QPs (see ``generate_wbc_problems.py``) as batches for the solver interfaces.

All contact modes share one unified QP structure (n = 76, 47 equality rows, 20 inequality rows), so a batch can mix modes.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))                                   # repository root
import scipy.sparse as sp

from solver_interface import QPDataHost, SparseQPDataHost
from solver_interface.base import union_csr

MODES = ("left_support", "right_support", "flight", "double_support")
DATA_DIR = os.environ.get("WBC_DATA_DIR", os.path.join(HERE, "data"))


def load_wbc_qps(batch_size: int = None, mode: str = None):
    """Return ``(QPDataHost, z_ref, contact_mode)`` of ``batch_size`` QPs, evenly spread over the generated frames.

    With ``mode`` (one of ``MODES``) only the QPs of that contact mode are used; otherwise all modes are mixed in
    the batch. ``z_ref`` (B, n) is the float64 reference solution and ``contact_mode`` (B,) the index into ``MODES``. The QP is
    ``min 1/2 z^T P z + p^T z`` with ``A z = b``, ``G z <= h`` and the variable bounds ``x_l <= z <= x_u`` (``+-inf`` where unbounded).
    """
    path = os.path.join(DATA_DIR, "unified.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run download_lafan1.py and generate_wbc_problems.py")
    d = np.load(path)
    pool = np.arange(d["p"].shape[0]) if mode is None else np.flatnonzero(d["contact_mode"] == MODES.index(mode))
    T = len(pool)
    B = batch_size or T
    if B > T:
        raise ValueError(f"only {T} distinct QPs{'' if mode is None else ' of mode ' + mode}, asked for {B}")
    idx = pool if B == T else pool[np.linspace(0, T - 1, B).astype(int)]
    data = QPDataHost(P=d["P"][idx], c=d["p"][idx], A=d["A"][idx], b=d["b"][idx], G=d["G"][idx], h_u=d["h"][idx],
                      x_l=d["x_l"][idx], x_u=d["x_u"][idx])
    return data, d["z_ref"][idx], d["contact_mode"][idx]


def as_sparse(data: QPDataHost) -> SparseQPDataHost:
    """The same batch with the union (over the batch) sparsity patterns of ``P``, ``A`` and ``G`` as shared-pattern CSR.

    For solvers that take a sparse description (Moreau); cuPIQP sparse and PIQP build the same patterns from the dense data.
    """
    def csr(mats):
        indptr, indices, values = union_csr(mats)
        pattern = sp.csr_matrix((np.ones(len(indices)), indices, indptr), shape=mats.shape[1:])
        return pattern, values
    P, Pv = csr(data.P); A, Av = csr(data.A); G, Gv = csr(data.G)
    return SparseQPDataHost(P=P, P_values=Pv, c=data.c, A=A, A_values=Av, b=data.b, x_l=data.x_l, x_u=data.x_u,
                            G=G, G_values=Gv, h_l=None, h_u=data.h_u)
