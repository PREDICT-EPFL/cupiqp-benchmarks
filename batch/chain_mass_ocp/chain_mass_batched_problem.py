"""
Batched chain-of-mass OCP-QP problem generator.

This builds a batch of B optimal-control quadratic programs (OCP-QPs) for the
linearized chain-of-mass (mass-spring-damper) system. Every problem in the
batch shares the same dynamics, costs, and bounds; they differ only in the
initial state ``x0`` (drawn at random per batch element). The batch is therefore
a stress test for solving many identically-structured OCPs at once.

Two representations of the same batch are returned:

* a flat sparse QP (:class:`SparseBatchedQPDataHost`) in the stacked variable
  order ``z = [x_0; u_0; x_1; u_1; ...; x_N]`` for the generic sparse solver and
  for solution validation, and
* an :class:`OcpBatchSpec` carrying the per-stage matrices and the batched
  ``x0`` for cuPIQP's OCP solver and for HPIPM.

The chain-of-mass dynamics, costs, and bound magnitudes are reused verbatim from
``single_large_scale/chain_mass_ocp`` via :class:`ChainMassSystem`.
"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp

# typedef lives in the batch/ package root (one level up from this folder).
_batch_dir = str(Path(__file__).resolve().parent.parent)
if _batch_dir not in sys.path:
    sys.path.insert(0, _batch_dir)

# ChainMassSystem provides the discretized dynamics, costs, and bound magnitudes.
_chain_mass_dir = str(
    Path(__file__).resolve().parent.parent.parent
    / "single_large_scale" / "chain_mass_ocp" / "chain_mass_problem"
)
if _chain_mass_dir not in sys.path:
    sys.path.insert(0, _chain_mass_dir)

from typedef import SparseBatchedQPDataHost, UniformBatchedCsrMatrixHost  # noqa: E402
from chain_mass_system import ChainMassSystem  # noqa: E402


@dataclass
class OcpBatchSpec:
    """Per-stage OCP data shared across the batch, plus the per-element ``x0``.

    The dynamics, cost, and bound data are identical for every problem in the
    batch; only the initial state ``x0`` (shape ``(B, nx)``) varies. The OCP and
    HPIPM solver wrappers consume this directly. Stages run ``k = 0 .. N`` with
    stage variables ``y_k = [x_k; u_k]``; the cost uses ``Q, R`` for ``k < N``
    and the terminal ``QN`` at ``k = N``. There is no state-input cross term
    (``S = 0``) and no general inequality (box bounds only).
    """

    N: int                 # horizon (number of dynamics steps); N+1 stages
    nx: int                # state dimension (= 2 * M)
    nu: int                # input dimension (= M - 1)
    Ad: np.ndarray         # (nx, nx) discrete state transition
    Bd: np.ndarray         # (nx, nu) discrete input matrix
    Q: np.ndarray          # (nx, nx) stage state cost
    R: np.ndarray          # (nu, nu) stage input cost
    QN: np.ndarray         # (nx, nx) terminal state cost
    nx_max: float          # state box magnitude (|x| <= nx_max for stages 1..N)
    nu_max: float          # input box magnitude (|u| <= nu_max)
    x0: np.ndarray         # (B, nx) per-element initial state

    @property
    def B(self) -> int:
        return self.x0.shape[0]

    @property
    def dim(self) -> int:
        """Flat stacked dimension D = N * (nx + nu) + nx."""
        return self.N * (self.nx + self.nu) + self.nx


def _build_flat_pattern(spec: OcpBatchSpec):
    """Build the shared (single-problem) sparse ``P`` and ``A`` for the flat QP.

    Returns scipy CSR matrices ``(P_csr, A_csr)`` in the stacked variable order
    ``z = [x_0; u_0; ...; x_{N-1}; u_{N-1}; x_N]``. Both are identical across the
    batch, so the caller tiles their values over the batch axis.
    """
    N, nx, nu = spec.N, spec.nx, spec.nu
    blk = nx + nu
    D = spec.dim

    # P: block diagonal -- Q on each state block, R on each input block, QN at
    # the terminal state block. No cross terms.
    p_blocks = []
    for _ in range(N):
        p_blocks.append(spec.Q)
        p_blocks.append(spec.R)
    p_blocks.append(spec.QN)
    P_csr = sp.block_diag(p_blocks, format="csr")

    # A: dynamics equalities x_{k+1} = Ad x_k + Bd u_k, written as
    # Ad x_k + Bd u_k - x_{k+1} = 0. N * nx rows, b = 0.
    A_lil = sp.lil_matrix((N * nx, D))
    for k in range(N):
        r0 = k * nx
        c0 = k * blk
        A_lil[r0:r0 + nx, c0:c0 + nx] = spec.Ad
        A_lil[r0:r0 + nx, c0 + nx:c0 + blk] = spec.Bd
        A_lil[r0:r0 + nx, (k + 1) * blk:(k + 1) * blk + nx] = -np.eye(nx)
    A_csr = A_lil.tocsr()
    return P_csr, A_csr


def _build_box_template(spec: OcpBatchSpec):
    """Build the per-variable box bound template (single problem, no x0).

    Returns ``(x_l, x_u)`` of shape ``(D,)``. The first ``nx`` entries (stage-0
    state) are left at 0 here; the caller overwrites them per batch element with
    that element's ``x0``. Inputs are bounded by ``+/-nu_max`` and states at
    stages ``1..N`` by ``+/-nx_max``.
    """
    N, nx, nu = spec.N, spec.nx, spec.nu
    blk = nx + nu
    D = spec.dim

    x_l = np.zeros(D)
    x_u = np.zeros(D)
    for k in range(N):
        c0 = k * blk
        # input block u_k
        x_l[c0 + nx:c0 + blk] = -spec.nu_max
        x_u[c0 + nx:c0 + blk] = spec.nu_max
        # state block x_{k+1}
        x_l[(k + 1) * blk:(k + 1) * blk + nx] = -spec.nx_max
        x_u[(k + 1) * blk:(k + 1) * blk + nx] = spec.nx_max
    return x_l, x_u


def generate_batched_chain_mass(M: int, N: int, B: int, seed: int = 0):
    """Generate a batch of B chain-of-mass OCP-QPs differing only in ``x0``.

    Parameters
    ----------
    M : int
        Number of masses. State dimension is ``nx = 2 * M``, input dimension is
        ``nu = M - 1``.
    N : int
        Horizon (number of dynamics steps); the OCP has ``N + 1`` stages.
    B : int
        Batch size (number of OCPs).
    seed : int, default 0
        Seed for the random per-element initial states.

    Returns
    -------
    (data, spec) : (SparseBatchedQPDataHost, OcpBatchSpec)
        ``data`` is the flat stacked sparse QP (shared sparsity pattern, per-
        element values) used by the generic sparse solver and for validation;
        ``spec`` carries the per-stage OCP matrices and the batched ``x0`` used
        by the OCP solver and HPIPM.
    """
    system = ChainMassSystem(M, N)
    nx, nu = system.nx, system.nu

    rng = np.random.default_rng(seed)
    # Per-element initial state, following the single-problem randomize_x0 style:
    # a per-element bound in [0.5, 1.5], then x0 ~ U(-bound, bound)^nx.
    x0_bound = rng.uniform(0.5, 1.5, size=(B, 1))
    x0 = rng.uniform(-1.0, 1.0, size=(B, nx)) * x0_bound

    spec = OcpBatchSpec(
        N=N, nx=nx, nu=nu,
        Ad=np.ascontiguousarray(system.Ad),
        Bd=np.ascontiguousarray(system.Bd),
        Q=np.ascontiguousarray(system.Q),
        R=np.ascontiguousarray(system.R),
        QN=np.ascontiguousarray(system.P),
        nx_max=float(system.nx_max),
        nu_max=float(system.nu_max),
        x0=x0,
    )

    P_csr, A_csr = _build_flat_pattern(spec)
    x_l_tpl, x_u_tpl = _build_box_template(spec)
    D = spec.dim

    # Shared sparsity pattern, identical values tiled over the batch.
    P_batched = UniformBatchedCsrMatrixHost(
        pattern=P_csr, values=np.tile(P_csr.data, (B, 1)),
    )
    A_batched = UniformBatchedCsrMatrixHost(
        pattern=A_csr, values=np.tile(A_csr.data, (B, 1)),
    )

    # Box bounds: broadcast the template, then pin the stage-0 state to x0.
    x_l = np.tile(x_l_tpl, (B, 1))
    x_u = np.tile(x_u_tpl, (B, 1))
    x_l[:, :nx] = x0
    x_u[:, :nx] = x0

    data = SparseBatchedQPDataHost(
        P=P_batched,
        c=np.zeros((B, D)),
        A=A_batched,
        b=np.zeros((B, N * nx)),
        G=None, h_l=None, h_u=None,
        x_l=x_l, x_u=x_u,
    )
    return data, spec
