"""HPIPM interface (CPU, C++ with OpenMP).

Wraps ``hpipm_batched.OcpBatchedSolver`` (see ``solver_interface/cpu_solvers/hpipm_batched``): one persistent HPIPM solver per OpenMP thread and a
single parallel loop over the problems of the batch in shared memory, the same design as the batched PIQP baseline. Takes a
``GeneralOcpDataHost`` (input bounds on all inputs, optional cross terms and state bounds, general constraints with an optional
state part but none at the terminal stage, initial state at stage 0).

The timed ``solve()`` is the wall time of ``num_threads`` cores working in parallel. With ``cpus`` (a list of core ids) thread ``k``
is pinned to ``cpus[k]`` and the number of threads is ``len(cpus)``. With one thread it is the single-core HPIPM baseline without
any Python call overhead in the loop.
"""

import nvtx
import numpy as np

from ..base import QPSolverInterface, GeneralOcpDataHost, QPResult, SOLVER_COLORS

DEFAULT_NUM_THREADS = 8


class HpipmOmpSolver(QPSolverInterface):
    """HPIPM on ``num_threads`` OpenMP threads (default 8)."""

    def __init__(self, tol_abs: float = 1e-5, tol_rel: float = 1e-12, max_iter: int = 300, dtype: str = "float64",
                 num_threads: int = None, cpus: list = None, mode: str = "balance", dynamic_schedule: bool = True):
        if dtype != "float64":
            raise ValueError("the OpenMP HPIPM wrapper supports float64 only")
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel, max_iter=max_iter, dtype=dtype)
        self.cpus = list(cpus) if cpus else None
        self.num_threads = len(self.cpus) if self.cpus else (num_threads or DEFAULT_NUM_THREADS)
        self.mode, self.dynamic_schedule = mode, dynamic_schedule

    @property
    def name(self) -> str:
        return "hpipm-omp"

    def _prepare_data(self, data: GeneralOcpDataHost) -> None:
        if not isinstance(data, GeneralOcpDataHost):
            raise TypeError("HpipmOmpSolver needs a GeneralOcpDataHost")
        if data.idxbu != list(range(data.nu)):
            raise ValueError("supported: input bounds on all inputs")
        if data.C is not None and np.any(np.asarray(data.C)[..., -1, :, :]):
            raise ValueError("supported: no general constraints on the terminal stage (C_N = 0)")
        self._data = data
        self._fields = dict(A=data.A, Bm=data.B, b=data.b, Q=data.Q, R=data.R, q=data.q, r=data.r, D=data.D,
                            lg=data.lg, ug=data.ug, lbu=data.lbu, ubu=data.ubu)
        if data.S is not None:
            self._fields["S"] = data.S
        if data.C is not None and np.any(data.C):
            self._fields["C"] = data.C
        self._idxbx = list(data.idxbx) if data.idxbx else None
        if self._idxbx:                                     # stage 0 is fixed by x0: the bounds of the stages 1..N
            self._fields["lbx"] = np.asarray(data.lbx)[..., 1:, :]
            self._fields["ubx"] = np.asarray(data.ubx)[..., 1:, :]

    @nvtx.annotate("hpipm-omp::setup", color=SOLVER_COLORS["hpipm"])
    def setup(self) -> None:
        from ..cpu_solvers.hpipm_batched import OcpBatchedSolver
        d = self._data
        self._solver = OcpBatchedSolver(num_threads=self.num_threads, cpus=self.cpus, tol=self.tol_abs, max_iter=self.max_iter,
                                        mode=self.mode, dynamic_schedule=self.dynamic_schedule)
        self._solver.setup(N=d.N, nx=d.nx, nu=d.nu, ng=d.ng, x0=d.x0, idxbx=self._idxbx, **self._fields)

    @nvtx.annotate("hpipm-omp::solve", color=SOLVER_COLORS["hpipm"])
    def solve(self) -> None:
        self._result = self._solver.solve()

    def _collect_result(self) -> QPResult:
        r = self._result
        info = f"{self.num_threads} OpenMP threads" + (f" pinned to cores {self.cpus}" if self.cpus else "") + f", HPIPM {self.mode}"
        return QPResult(solver_name=self.name, x=r.x.copy(), total_time_ms=0.0, total_times_all=np.empty(0), n_solved=r.n_solved,
                        total=self._data.B_size, n_iter_max=int(r.iter.max()), iters=np.array(r.iter, copy=True), tol_used=self.tol_abs, info=info)

    def teardown(self) -> None:
        if getattr(self, "_solver", None) is not None:
            self._solver.close()
            self._solver = None
