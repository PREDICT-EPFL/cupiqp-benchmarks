"""
Batched chain-of-mass OCP-QP problem generator.

This builds a batch of B optimal-control quadratic programs (OCP-QPs) for the
linearized chain-of-mass (mass-spring-damper) system. Every problem in the
batch shares the same dynamics, terminal cost, and bounds. The stage cost
weights ``Q, R`` and the initial state ``x0`` are perturbed per batch element
(within a clipped range; see ``generate_batched_chain_mass``), so the batch is a
family of nearby -- rather than identical -- OCPs. The batch is a stress test for
solving many similarly-structured OCPs at once.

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
    """Per-stage OCP data for the batch, with per-element weights and ``x0``.

    The dynamics (``Ad, Bd``), the terminal cost ``QN``, and the box magnitudes
    are shared by every problem in the batch. The stage cost weights ``Q, R``
    and the initial state ``x0`` vary per batch element: each is randomly
    perturbed at generation time (see ``generate_batched_chain_mass``), so the
    batch is a family of nearby -- rather than identical -- optimal-control
    problems. ``Q`` and ``R`` are therefore batched arrays (leading axis ``B``),
    constant across the stages of a given problem. The OCP and HPIPM solver
    wrappers consume this directly. Stages run ``k = 0 .. N`` with stage
    variables ``y_k = [x_k; u_k]``; the cost uses ``Q, R`` for ``k < N`` and the
    terminal ``QN`` at ``k = N``. There is no state-input cross term (``S = 0``)
    and no general inequality (box bounds only).
    """

    N: int                 # horizon (number of dynamics steps); N+1 stages
    nx: int                # state dimension (= 2 * M)
    nu: int                # input dimension (= M - 1)
    Ad: np.ndarray         # (nx, nx) discrete state transition
    Bd: np.ndarray         # (nx, nu) discrete input matrix
    Q: np.ndarray          # (B, nx, nx) per-element stage state cost
    R: np.ndarray          # (B, nu, nu) per-element stage input cost
    QN: np.ndarray         # (nx, nx) terminal state cost (shared across the batch)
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


def _build_flat_pattern(N, nx, nu, Ad, Bd, q_diag, r_diag, QN):
    """Build the shared sparse ``P`` and ``A`` for the flat QP.

    ``q_diag, r_diag`` are the *nominal* stage-cost diagonals and ``QN`` the
    terminal cost; together they fix the sparsity pattern of ``P``. ``Ad, Bd``
    are the shared dynamics. Returns scipy CSR matrices ``(P_csr, A_csr)`` in the
    stacked variable order ``z = [x_0; u_0; ...; x_{N-1}; u_{N-1}; x_N]``. ``A``
    is identical across the batch (its values are tiled by the caller); ``P``
    shares its pattern but the caller supplies per-element values (perturbed
    ``Q, R``) over the batch axis.

    The stage cost blocks are built as *sparse diagonal* matrices so ``P`` stores
    no explicit off-diagonal zeros: the sparse solvers then factor exactly the
    problem's true nonzero pattern (a diagonal Q/R stored densely would give them
    a fatter, unfair pattern). Only the dense terminal block ``QN`` contributes
    off-diagonal entries.
    """
    blk = nx + nu
    D = N * blk + nx

    # P: block diagonal -- diagonal Q on each state block, diagonal R on each
    # input block, dense QN at the terminal state block. No cross terms.
    Q_blk = sp.diags(q_diag, format="csr")
    R_blk = sp.diags(r_diag, format="csr")
    QN_blk = sp.csr_matrix(QN)
    p_blocks = []
    for _ in range(N):
        p_blocks.append(Q_blk)
        p_blocks.append(R_blk)
    p_blocks.append(QN_blk)
    P_csr = sp.block_diag(p_blocks, format="csr")

    # A: dynamics equalities x_{k+1} = Ad x_k + Bd u_k, written as
    # Ad x_k + Bd u_k - x_{k+1} = 0. N * nx rows, b = 0.
    A_lil = sp.lil_matrix((N * nx, D))
    for k in range(N):
        r0 = k * nx
        c0 = k * blk
        A_lil[r0:r0 + nx, c0:c0 + nx] = Ad
        A_lil[r0:r0 + nx, c0 + nx:c0 + blk] = Bd
        A_lil[r0:r0 + nx, (k + 1) * blk:(k + 1) * blk + nx] = -np.eye(nx)
    A_csr = A_lil.tocsr()
    return P_csr, A_csr


def _build_box_template(N, nx, nu, nx_max, nu_max):
    """Build the per-variable box bound template (single problem, no x0).

    Returns ``(x_l, x_u)`` of shape ``(D,)``. The first ``nx`` entries (stage-0
    state) are left at 0 here; the caller overwrites them per batch element with
    that element's ``x0``. Inputs are bounded by ``+/-nu_max`` and states at
    stages ``1..N`` by ``+/-nx_max``.
    """
    blk = nx + nu
    D = N * blk + nx

    x_l = np.zeros(D)
    x_u = np.zeros(D)
    for k in range(N):
        c0 = k * blk
        # input block u_k
        x_l[c0 + nx:c0 + blk] = -nu_max
        x_u[c0 + nx:c0 + blk] = nu_max
        # state block x_{k+1}
        x_l[(k + 1) * blk:(k + 1) * blk + nx] = -nx_max
        x_u[(k + 1) * blk:(k + 1) * blk + nx] = nx_max
    return x_l, x_u


def _clipped_gaussian(rng, shape, max_range):
    """Zero-mean Gaussian noise clipped to ``[-max_range, max_range]``.

    The standard deviation is half the max range, so most samples land inside
    the range and only the tails are clipped. Returns all-zeros when
    ``max_range <= 0`` (perturbation disabled).
    """
    if max_range <= 0.0:
        return np.zeros(shape)
    noise = rng.normal(0.0, 0.5 * max_range, size=shape)
    return np.clip(noise, -max_range, max_range)


def generate_batched_chain_mass(M: int, N: int, B: int, seed: int = 0,
                                weight_perturb: float = 0.2,
                                x0_bound_lo: float = 0.5,
                                x0_bound_hi: float = 1.5):
    """Generate a batch of B chain-of-mass OCP-QPs with per-element perturbation.

    Every problem shares the same dynamics, terminal cost, and box bounds. The
    stage cost weights ``Q, R`` and the initial state ``x0`` are perturbed per
    batch element, so the batch is a family of nearby optimal-control problems
    rather than exact copies differing only in ``x0``.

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
        Seed for the random per-element weights and initial states.
    weight_perturb : float, default 0.2
        Maximum relative perturbation of the stage cost weights. For each batch
        element, every diagonal entry of ``Q`` and ``R`` is scaled by
        ``1 + eps``, where ``eps`` is Gaussian noise clipped to
        ``[-weight_perturb, weight_perturb]`` (so, at 0.2, weights vary by up to
        +/-20%). The scaling is constant across the stages of a given problem;
        the terminal cost ``QN`` is left at its nominal value. Set to 0 to
        disable (identical weights for every problem).
    x0_bound_lo, x0_bound_hi : float, default 0.5, 1.5
        Range of the per-element initial-state magnitude. For each batch element
        a scalar bound is drawn ``~ U(x0_bound_lo, x0_bound_hi)`` and the initial
        state is ``x0 ~ U(-bound, bound)^nx`` (this matches the single-problem
        chain-mass generator and the PIQP multistage benchmarks). Widen the range
        (e.g. raise ``x0_bound_hi``) for initial states spread over a larger set.

    Returns
    -------
    (data, spec) : (SparseBatchedQPDataHost, OcpBatchSpec)
        ``data`` is the flat stacked sparse QP (shared sparsity pattern, per-
        element values) used by the generic sparse solver and for validation;
        ``spec`` carries the per-stage OCP matrices, the per-element weights, and
        the per-element ``x0`` used by the OCP solver and HPIPM. Both encode the
        same per-element problems.
    """
    # weight_perturb < 1 keeps the multiplicative factor 1 + eps strictly
    # positive, so the perturbed weights stay positive definite.
    if not (0.0 <= weight_perturb < 1.0):
        raise ValueError(
            f"weight_perturb must be in [0, 1); got {weight_perturb}")
    if not (0.0 <= x0_bound_lo <= x0_bound_hi):
        raise ValueError(
            f"require 0 <= x0_bound_lo <= x0_bound_hi; got "
            f"x0_bound_lo={x0_bound_lo}, x0_bound_hi={x0_bound_hi}")

    system = ChainMassSystem(M, N)
    nx, nu = system.nx, system.nu
    Ad = np.ascontiguousarray(system.Ad)
    Bd = np.ascontiguousarray(system.Bd)
    Q_nom = np.ascontiguousarray(system.Q)
    R_nom = np.ascontiguousarray(system.R)
    QN = np.ascontiguousarray(system.P)
    nx_max, nu_max = float(system.nx_max), float(system.nu_max)

    # The perturbation preserves the cost sparsity pattern by scaling only the
    # existing diagonal entries, so Q and R must be diagonal (they are for the
    # chain-of-mass system: Q = 1e3 I, R = 1e-1 I).
    q_diag = np.diag(Q_nom).copy()
    r_diag = np.diag(R_nom).copy()
    assert np.allclose(Q_nom, np.diag(q_diag)) and np.allclose(R_nom, np.diag(r_diag)), (
        "weight perturbation assumes diagonal Q and R")

    rng = np.random.default_rng(seed)
    blk = nx + nu

    # Per-element initial state: a per-element magnitude bound in
    # [x0_bound_lo, x0_bound_hi], then x0 ~ U(-bound, bound)^nx. This matches the
    # single-problem chain-mass generator / the PIQP multistage benchmarks.
    x0_bound = rng.uniform(x0_bound_lo, x0_bound_hi, size=(B, 1))
    x0 = rng.uniform(-1.0, 1.0, size=(B, nx)) * x0_bound

    # Per-element multiplicative weight scales, constant across the stages of a
    # given problem. Scale > 0 keeps the perturbed weights positive definite.
    q_scale = 1.0 + _clipped_gaussian(rng, (B, nx), weight_perturb)   # (B, nx)
    r_scale = 1.0 + _clipped_gaussian(rng, (B, nu), weight_perturb)   # (B, nu)
    q_diag_b = q_diag[None, :] * q_scale
    r_diag_b = r_diag[None, :] * r_scale

    # Batched (B, nx, nx) / (B, nu, nu) cost matrices for the OCP / HPIPM solvers.
    Q_batched = np.zeros((B, nx, nx))
    Q_batched[:, np.arange(nx), np.arange(nx)] = q_diag_b
    R_batched = np.zeros((B, nu, nu))
    R_batched[:, np.arange(nu), np.arange(nu)] = r_diag_b

    spec = OcpBatchSpec(
        N=N, nx=nx, nu=nu, Ad=Ad, Bd=Bd,
        Q=Q_batched, R=R_batched, QN=QN,
        nx_max=nx_max, nu_max=nu_max, x0=x0,
    )
    D = spec.dim

    # Shared pattern from the nominal cost blocks; A values are shared, P values
    # carry the per-element perturbed weights.
    P_csr, A_csr = _build_flat_pattern(N, nx, nu, Ad, Bd, q_diag, r_diag, QN)
    x_l_tpl, x_u_tpl = _build_box_template(N, nx, nu, nx_max, nu_max)

    # Per-element flat P values. The stage Q/R blocks are stored diagonal, so
    # their only entries are the diagonal ones, perturbed multiplicatively; the
    # dense terminal QN block keeps its nominal value. Locate each stored entry's
    # (row, col) from the shared CSR structure, then build a per-element
    # multiplier so the pattern is preserved exactly.
    rows = np.repeat(np.arange(D), np.diff(P_csr.indptr))   # (nnz,) row of each stored entry
    cols = P_csr.indices                                    # (nnz,) col of each stored entry
    on_diag = rows == cols
    in_stage = rows < N * blk                               # excludes the terminal QN block
    local = rows % blk                                      # position within a stage block
    is_state = on_diag & in_stage & (local < nx)            # stage state (-> Q diagonal)
    is_input = on_diag & in_stage & (local >= nx)           # stage input (-> R diagonal)

    fac = np.ones((B, P_csr.data.size))
    fac[:, is_state] = q_scale[:, local[is_state]]          # component = local (0..nx-1)
    fac[:, is_input] = r_scale[:, local[is_input] - nx]     # component = local-nx (0..nu-1)
    P_values = P_csr.data[None, :] * fac                    # (B, nnz_P)

    P_batched = UniformBatchedCsrMatrixHost(pattern=P_csr, values=P_values)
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


# ----------------------------------------------------------------------
# Dataset (.npz) loading. Generation lives in generate_chain_mass_dataset.py,
# which saves the fields read back here; keeping the two in one repo means the
# expensive batch is built once and reused (see benchmark_chain_mass_batched.py).
# ----------------------------------------------------------------------

def load_chain_mass_dataset(path) -> dict:
    """Load a chain-of-mass dataset written by ``generate_chain_mass_dataset``.

    Rebuilds the shared CSR patterns for the flat ``P`` and ``A`` once and keeps
    the per-element value blocks and the OCP-spec arrays; slicing to a batch size
    is a cheap prefix view (see :func:`build_batched_chain_mass_data`).
    """
    with np.load(path) as z:
        def _pattern(prefix):
            indices = z[prefix + "_indices"]
            return sp.csr_matrix(
                (np.zeros(indices.shape[0]), indices, z[prefix + "_indptr"]),
                shape=tuple(int(v) for v in z[prefix + "_shape"]))

        meta_keys = ("M", "N", "nx", "nu", "B_max", "seed", "weight_perturb",
                     "x0_bound_lo", "x0_bound_hi", "nx_max", "nu_max")
        meta = {k: z[k].item() for k in meta_keys if k in z.files}
        return {
            "P_pattern": _pattern("P"), "P_values": z["P_values"],
            "A_pattern": _pattern("A"), "A_values": z["A_values"],
            "Ad": z["Ad"], "Bd": z["Bd"], "QN": z["QN"],
            "Q_diag": z["Q_diag"], "R_diag": z["R_diag"], "x0": z["x0"],
            "meta": meta,
        }


def build_batched_chain_mass_data(ds: dict, B: int):
    """Slice the leading ``B`` problems of a loaded dataset into ``(data, spec)``.

    Returns the same ``(SparseBatchedQPDataHost, OcpBatchSpec)`` pair as
    :func:`generate_batched_chain_mass`, reconstructed from the stored arrays:
    the flat ``P``/``A`` share the loaded patterns (``P`` values are per element,
    ``A`` values shared), the batched ``Q``/``R`` are rebuilt from the stored
    diagonals, and the box bounds are rebuilt from the shared template with the
    stage-0 state pinned to each element's ``x0``. ``c`` and ``b`` are zero.
    """
    meta = ds["meta"]
    N, nx, nu = int(meta["N"]), int(meta["nx"]), int(meta["nu"])
    nx_max, nu_max = float(meta["nx_max"]), float(meta["nu_max"])
    B_max = ds["x0"].shape[0]
    if B > B_max:
        raise ValueError(f"B={B} exceeds dataset B_max={B_max}; regenerate the "
                         f"dataset with a larger --B-max.")
    blk = nx + nu
    D = N * blk + nx

    # OCP spec: rebuild the batched diagonal cost matrices from the stored diags.
    Q = np.zeros((B, nx, nx))
    Q[:, np.arange(nx), np.arange(nx)] = ds["Q_diag"][:B]
    R = np.zeros((B, nu, nu))
    R[:, np.arange(nu), np.arange(nu)] = ds["R_diag"][:B]
    x0 = ds["x0"][:B]
    spec = OcpBatchSpec(
        N=N, nx=nx, nu=nu, Ad=ds["Ad"], Bd=ds["Bd"],
        Q=Q, R=R, QN=ds["QN"], nx_max=nx_max, nu_max=nu_max, x0=x0,
    )

    # Flat QP: shared patterns, per-element P values, shared (tiled) A values.
    P = UniformBatchedCsrMatrixHost(pattern=ds["P_pattern"], values=ds["P_values"][:B])
    A = UniformBatchedCsrMatrixHost(pattern=ds["A_pattern"],
                                    values=np.tile(ds["A_values"], (B, 1)))

    x_l_tpl, x_u_tpl = _build_box_template(N, nx, nu, nx_max, nu_max)
    x_l = np.tile(x_l_tpl, (B, 1))
    x_u = np.tile(x_u_tpl, (B, 1))
    x_l[:, :nx] = x0
    x_u[:, :nx] = x0

    data = SparseBatchedQPDataHost(
        P=P, c=np.zeros((B, D)), A=A, b=np.zeros((B, N * nx)),
        G=None, h_l=None, h_u=None, x_l=x_l, x_u=x_u,
    )
    return data, spec
