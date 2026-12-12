"""Shared core of the batched QP solver interfaces.

Mirrors the lifecycle of ``batched_solver_interface`` of the cupiqp-benchmarks
repo: ``_prepare_data`` (numpy -> native arrays, not timed), ``setup`` (build
the solver, not timed), ``solve`` (the timed batched solve, ending in a sync)
and ``_collect_result`` (copy the solution to the host, after the timed
window). The only timing reported is the total wall time of one ``solve()``
call, which solves every problem of the batch.

The interfaces are grouped by the KKT structure they exploit:

* ``dense/``  : dense backends (cuPIQP dense, qpax, PIQP dense on the CPU with OpenMP).
* ``sparse/`` : sparse backends (cuPIQP sparse, Moreau, PIQP sparse on the CPU: C++ OpenMP).
* ``multistage/`` : optimal control backends (cuPIQP multistage, HPIPM), fed an ``OcpDataHost``.

All solvers accept the same QP formulation:

    min  0.5 x^T P x + c^T x
    s.t. A x = b
         h_l <= G x <= h_u
         x_l <= x <= x_u

with batched numpy data of shapes P (B, n, n), c (B, n), A (B, p, n), b (B, p),
G (B, m, n), h_l / h_u (B, m), x_l / x_u (B, n); absent blocks are ``None`` and
infinite bounds are ``+-inf``.

Use ``load_solver("name")`` to get a solver class without importing the
libraries of every other solver.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import importlib
import importlib.util as _importlib_util
import time

import numpy as np

_CUPIQP_AVAILABLE = _importlib_util.find_spec("cupiqp") is not None
_MOREAU_AVAILABLE = _importlib_util.find_spec("moreau") is not None
_QPAX_AVAILABLE = _importlib_util.find_spec("qpax") is not None

SOLVER_COLORS = {
    "cupiqp": "blue",
    "moreau": "yellow",
    "qpax":   "green",
    "piqp":   "orange",
    "hpipm":  "green",
}

# name -> (module, class); modules are imported on demand by ``load_solver``.
SOLVERS = {
    "cupiqp-dense":  ("solver_interface.dense.interface_cupiqp_dense", "CupiqpDenseSolver"),
    "qpax":          ("solver_interface.dense.interface_qpax", "QpaxSolver"),
    "piqp-omp-dense": ("solver_interface.dense.interface_piqp_omp", "PiqpOmpDenseSolver"),
    "cupiqp-sparse": ("solver_interface.sparse.interface_cupiqp_sparse", "CupiqpSparseSolver"),
    "moreau":        ("solver_interface.sparse.interface_moreau", "MoreauCudssSolver"),
    "moreau-auto":   ("solver_interface.sparse.interface_moreau", "MoreauAutoSolver"),
    "piqp-omp-sparse": ("solver_interface.sparse.interface_piqp_omp", "PiqpOmpSparseSolver"),
    "cupiqp-multistage": ("solver_interface.multistage.interface_cupiqp_multistage", "CupiqpMultistageSolver"),
    "hpipm":         ("solver_interface.multistage.interface_hpipm", "HpipmSolver"),
    "hpipm-omp":     ("solver_interface.multistage.interface_hpipm_omp", "HpipmOmpSolver"),
}


def load_solver(name: str):
    """Return the solver class registered under ``name`` (imports only its module)."""
    if name not in SOLVERS:
        raise KeyError(f"unknown solver {name!r}; available: {sorted(SOLVERS)}")
    module, cls = SOLVERS[name]
    return getattr(importlib.import_module(module), cls)


@dataclass
class QPDataHost:
    """A batch of QPs with dense numpy storage (same fields as cupiqp-benchmarks)."""
    P: np.ndarray
    c: np.ndarray
    A: Optional[np.ndarray] = None
    b: Optional[np.ndarray] = None
    G: Optional[np.ndarray] = None
    h_l: Optional[np.ndarray] = None
    h_u: Optional[np.ndarray] = None
    x_l: Optional[np.ndarray] = None
    x_u: Optional[np.ndarray] = None

    @property
    def B(self) -> int:
        return self.P.shape[0]

    @property
    def n(self) -> int:
        return self.P.shape[1]

    @property
    def p(self) -> int:
        return self.A.shape[1] if self.A is not None else 0

    @property
    def m(self) -> int:
        return self.G.shape[1] if self.G is not None else 0


@dataclass
class QPResult:
    """Outcome of one benchmark run of one solver."""
    solver_name: str
    x: np.ndarray                   # (B, n) solutions of the last timed run
    total_time_ms: float            # median total wall time of one solve() call
    total_times_all: np.ndarray     # every timed call, ms
    n_solved: int                   # problems the solver reports as solved
    total: int                      # B
    n_iter_max: int = -1
    iters: Optional[np.ndarray] = None  # (B,) iterations of every problem (None if the solver does not report them)
    tol_used: float = float("nan")  # differs from the request only for the qpax fallback
    info: str = ""                  # e.g. the number of CPU workers
    n_solved_min: int = -1          # fewest problems solved by any timed solve (-1: not tracked)


@dataclass
class SparseQPDataHost:
    """A batch of sparse QPs sharing one sparsity pattern.

        min  0.5 x^T P x + c^T x
        s.t. A x = b,   h_l <= G x <= h_u,   x_l <= x <= x_u

    ``P``, ``A`` and ``G`` are scipy CSR matrices that hold only the shared
    sparsity pattern (their ``data`` is ignored); ``P_values`` (B, nnz(P)),
    ``A_values`` (B, nnz(A)) and ``G_values`` (B, nnz(G)) hold the per-problem
    values in the CSR order of those patterns. The inequality block ``G`` with
    ``h_l`` and / or ``h_u`` (B, m) is optional; ``h_l`` / ``h_u`` may be
    ``None`` for a one-sided constraint. Use it where the dense ``QPDataHost``
    would not fit in memory.
    """
    P: "object"
    P_values: np.ndarray
    c: np.ndarray
    A: "object"
    A_values: np.ndarray
    b: np.ndarray
    x_l: np.ndarray
    x_u: np.ndarray
    G: "object" = None
    G_values: np.ndarray = None
    h_l: np.ndarray = None
    h_u: np.ndarray = None

    @property
    def B(self) -> int:
        return self.c.shape[0]

    @property
    def n(self) -> int:
        return self.c.shape[1]

    @property
    def p(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.G.shape[0] if self.G is not None else 0


@dataclass
class OcpDataHost:
    """A batch of box-constrained optimal control QPs (input of the multistage solvers).

    Stages run k = 0..N with stage variables [x_k; u_k]. The dynamics
    ``x_{k+1} = Ad x_k + Bd u_k``, the terminal cost ``QN`` and the box
    magnitudes are shared by the batch; the stage costs ``Q``, ``R`` (constant
    over the stages of a problem) and the initial state ``x0`` are per problem::

        min  sum_{k<N} 0.5 x_k^T Q x_k + 0.5 u_k^T R u_k + 0.5 x_N^T QN x_N
        s.t. x_0 = x0,  x_{k+1} = Ad x_k + Bd u_k,
             |x_k| <= nx_max (k = 1..N),  |u_k| <= nu_max (k = 0..N-1)

    The solution is reported flat in the order [x_0; u_0; ...; x_{N-1}; u_{N-1}; x_N].
    """
    N: int
    nx: int
    nu: int
    Ad: np.ndarray          # (nx, nx)
    Bd: np.ndarray          # (nx, nu)
    Q: np.ndarray           # (B, nx, nx)
    R: np.ndarray           # (B, nu, nu)
    QN: np.ndarray          # (nx, nx)
    nx_max: float
    nu_max: float
    x0: np.ndarray          # (B, nx)

    @property
    def B(self) -> int:
        return self.x0.shape[0]

    @property
    def n(self) -> int:
        """Length of the flat solution vector, N * (nx + nu) + nx."""
        return self.N * (self.nx + self.nu) + self.nx


@dataclass
class GeneralOcpDataHost:
    """A batch of OCPs with stage-varying data and general inequalities (input of the multistage solvers).

    Stages k = 0..N with the problem of ``cupiqp.OcpSolver``::

        min  sum_{k<N} 0.5 [x_k; u_k]^T [[Q_k, S_k^T], [S_k, R_k]] [x_k; u_k] + q_k^T x_k + r_k^T u_k + 0.5 x_N^T Q_N x_N + q_N^T x_N
        s.t. x_0 = x0,  x_{k+1} = A_k x_k + B_k u_k + b_k,
             lg_k <= C_k x_k + D_k u_k <= ug_k   (k < N),   lg_N <= C_N x_N <= ug_N,
             lbx_k <= x_k[idxbx] <= ubx_k,   lbu_k <= u_k[idxbu] <= ubu_k

    Every array is stored with its stage axis and may carry an optional leading batch axis: an array without it is shared
    by the whole batch. Shapes without the batch axis: ``A (N, nx, nx)``, ``B (N, nx, nu)``, ``b (N, nx)``,
    ``Q (N+1, nx, nx)``, ``R (N, nu, nu)``, ``q (N+1, nx)``, ``r (N, nu)``, ``C (N+1, ng, nx)``, ``D (N, ng, nu)``,
    ``lg / ug (N+1, ng)``, ``lbx / ubx (N+1, len(idxbx))``, ``lbu / ubu (N, len(idxbu))``, ``x0 (nx,)``. Absent fields
    (``None``) keep the solver defaults (zero blocks, no bound); an unset ``lg`` / ``ug`` leaves that side of the rows
    unbounded. ``x0`` always carries the batch axis, which fixes the batch size.

    The solution is reported flat in the order [x_0; u_0; ...; x_{N-1}; u_{N-1}; x_N].
    """
    N: int
    nx: int
    nu: int
    ng: int
    x0: np.ndarray
    A: np.ndarray
    B: np.ndarray
    b: Optional[np.ndarray] = None
    Q: Optional[np.ndarray] = None
    R: Optional[np.ndarray] = None
    S: Optional[np.ndarray] = None
    q: Optional[np.ndarray] = None
    r: Optional[np.ndarray] = None
    C: Optional[np.ndarray] = None
    D: Optional[np.ndarray] = None
    lg: Optional[np.ndarray] = None
    ug: Optional[np.ndarray] = None
    idxbx: Optional[list] = None
    idxbu: Optional[list] = None
    lbx: Optional[np.ndarray] = None
    ubx: Optional[np.ndarray] = None
    lbu: Optional[np.ndarray] = None
    ubu: Optional[np.ndarray] = None

    @property
    def B_size(self) -> int:
        return self.x0.shape[0]

    @property
    def n(self) -> int:
        """Length of the flat solution vector, N * (nx + nu) + nx."""
        return self.N * (self.nx + self.nu) + self.nx

    def stage_shape(self, field: str) -> tuple:
        """Shape of ``field`` without the batch axis."""
        N, nx, nu, ng = self.N, self.nx, self.nu, self.ng
        return {"A": (N, nx, nx), "B": (N, nx, nu), "b": (N, nx), "Q": (N + 1, nx, nx), "R": (N, nu, nu), "S": (N, nu, nx),
                "q": (N + 1, nx), "r": (N, nu), "C": (N + 1, ng, nx), "D": (N, ng, nu), "lg": (N + 1, ng), "ug": (N + 1, ng),
                "lbx": (N + 1, len(self.idxbx or [])), "ubx": (N + 1, len(self.idxbx or [])),
                "lbu": (N, len(self.idxbu or [])), "ubu": (N, len(self.idxbu or []))}[field]


def union_csr(mats: np.ndarray):
    """Shared-pattern CSR of a batch of dense matrices ``(B, r, n)``.

    The pattern is the union over the batch of the nonzero positions, so a
    value that is zero in one problem but not in another is kept. Returns
    ``(indptr, indices, values)`` with int32 index arrays and values ``(B, nnz)``.
    """
    return csr_with_mask(mats, np.any(mats != 0.0, axis=0))


def csr_with_mask(mats: np.ndarray, mask: np.ndarray):
    """Shared-pattern CSR of ``mats`` (B, r, n) on the positions of ``mask`` (r, n)."""
    rows, cols = np.nonzero(mask)                       # row-major == CSR order
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=mask.shape[0]))])
    return (indptr.astype(np.int32), cols.astype(np.int32),
            np.ascontiguousarray(mats[:, rows, cols]))


class QPSolverInterface(ABC):
    """Base class of the batched solver interfaces.

    Subclasses implement ``name``, ``_prepare_data``, ``setup``, ``solve`` and
    ``_collect_result``; ``teardown`` is optional.
    """

    def __init__(self, tol_abs: float = 1e-5, tol_rel: float = 1e-12,
                 max_iter: int = 300, dtype: str = "float64"):
        if dtype not in ("float32", "float64"):
            raise ValueError(f"Unsupported solver dtype {dtype!r}; expected float32 or float64.")
        self.tol_abs = tol_abs
        self.tol_rel = tol_rel
        self.max_iter = max_iter
        self.dtype = dtype

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def _prepare_data(self, data: QPDataHost) -> None:
        """Convert the numpy data to the solver's native arrays (not timed)."""

    @abstractmethod
    def setup(self) -> None:
        """Build the solver from the prepared data (not timed)."""

    @abstractmethod
    def solve(self) -> None:
        """Solve all problems of the batch; ends with a device sync.

        Must not copy data to the host or build a result object.
        """

    @abstractmethod
    def _collect_result(self) -> QPResult:
        """Copy the solutions to the host and count the solved problems."""

    def solved_count(self):
        """Number of problems the last ``solve()`` reported as solved, or ``None`` if unsupported.

        Called between timed solves (outside the timed window) when ``benchmark`` is asked
        to track it; it may copy the solver status to the host.
        """
        return None

    def teardown(self) -> None:
        """Release what ``setup()`` allocated. Safe to call twice."""

    def benchmark(self, data: QPDataHost, n_repeats: int = 20, warmup_ms: float = 300.0,
                  min_time_ms: float = 100.0, max_repeats: int = 2000, track_solved: bool = False) -> QPResult:
        """Time the total wall time of solving all problems of ``data``.

        ``_prepare_data`` and ``setup`` run first and are not timed. The solver
        is then warmed up by solving repeatedly for at least ``warmup_ms``
        (a single warm-up solve is not enough for solves of a millisecond or
        less: the CPU cores and the GPU are still at their idle clocks, which
        inflates and scatters the first timings). Then ``n_repeats`` solves are
        timed, and more are added until they add up to ``min_time_ms`` (at most
        ``max_repeats``), so very fast solves are averaged over many calls. The
        median total time of one solve is reported. With ``track_solved`` the
        number of solved problems is read after every timed solve (outside the
        timed window) and the smallest value is stored in ``n_solved_min``, so that
        an occasional failure of a solver that is not deterministic is not hidden
        by the state of the last solve.
        """
        self._prepare_data(data)
        try:
            self.setup()
            self.solve()                                # first call: compilation, graph capture
            t_start = time.perf_counter()
            while (time.perf_counter() - t_start) * 1000 < warmup_ms:
                self.solve()
            times, solved_min = [], None
            while len(times) < n_repeats or (sum(times) < min_time_ms and len(times) < max_repeats):
                t0 = time.perf_counter()
                self.solve()
                times.append((time.perf_counter() - t0) * 1000)
                if track_solved:
                    c = self.solved_count()
                    if c is not None:
                        solved_min = c if solved_min is None else min(solved_min, c)
            result = self._collect_result()
            if solved_min is not None:
                result.n_solved_min = solved_min
        finally:
            self.teardown()
        result.total_time_ms = float(np.median(times))
        result.total_times_all = np.asarray(times, dtype=float)
        return result
