"""HPIPM interface (CPU, single-threaded optimal control QP solver).

HPIPM has no batch mode, so the wrapper solves the problems of the batch one
after the other on one CPU core (in double or, with ``dtype="float32"``, single
precision, see ``hpipm_classes``), the way a single HPIPM instance is used in
practice: one QP object, one solution object and one solver workspace are
created in ``setup()``; then for each problem the per-problem data (stage costs
``Q``, ``R`` and the initial state) is written into the QP, the problem is
solved and the solution is copied out. All of this is inside the timed
``solve()``. The process is pinned to a single core while the solver runs,
matching the single-threaded protocol of the other CPU baselines.
"""

import os

import numpy as np
import nvtx

from .hpipm_classes import load_hpipm_classes
from ..base import QPSolverInterface, OcpDataHost, GeneralOcpDataHost, QPResult, SOLVER_COLORS


class HpipmSolver(QPSolverInterface):
    """HPIPM (``hpipm_python``) in ``speed`` mode, run serially over the batch.

    ``cpu`` is the core the process is pinned to (default: the lowest core the
    process is allowed to run on).
    """

    def __init__(self, tol_abs: float = 1e-5, tol_rel: float = 1e-12, max_iter: int = 300,
                 dtype: str = "float64", cpu: int = None, mode: str = "speed"):
        # HPIPM only has absolute tolerances; tol_rel is kept for interface uniformity.
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel, max_iter=max_iter, dtype=dtype)
        self.cpu = cpu
        self.mode = mode                        # HPIPM solver mode: speed_abs, speed, balance or robust
        self._saved_affinity = None

    @property
    def name(self) -> str:
        return "hpipm"

    def _prepare_data(self, data) -> None:
        self._data = data
        self._general = isinstance(data, GeneralOcpDataHost)
        if self._general:
            self._B = data.B_size
            self._fields = {}
            for field in ("A", "B", "b", "Q", "R", "q", "r", "C", "D", "lg", "ug", "lbu", "ubu"):
                value = getattr(data, field)
                if value is None:
                    continue
                value = np.asarray(value, dtype=np.float64 if self.dtype == "float64" else np.float32)
                batched = value.shape == (self._B,) + data.stage_shape(field)
                self._fields[field] = (value, batched)

    @nvtx.annotate("hpipm::setup", color=SOLVER_COLORS["hpipm"])
    def setup(self) -> None:
        (hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol,
         hpipm_ocp_qp_solver_arg, hpipm_ocp_qp_solver) = load_hpipm_classes(self.dtype)
        d = self._data
        N, nx, nu = d.N, d.nx, d.nu
        if self._general:
            self._setup_general(hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol, hpipm_ocp_qp_solver_arg, hpipm_ocp_qp_solver)
            return

        dim = hpipm_ocp_qp_dim(N)
        for k in range(N + 1):
            dim.set("nx", nx, k)
            dim.set("nu", nu if k < N else 0, k)
            dim.set("nbx", nx, k)
            dim.set("nbu", nu if k < N else 0, k)
            dim.set("ng", 0, k)
            dim.set("ns", 0, k)

        Jbx, Jbu = np.eye(nx), np.eye(nu)
        lbx, ubx = np.full(nx, -d.nx_max), np.full(nx, d.nx_max)
        lbu, ubu = np.full(nu, -d.nu_max), np.full(nu, d.nu_max)
        qp = hpipm_ocp_qp(dim)
        for k in range(N):
            qp.set("A", d.Ad, k)
            qp.set("B", d.Bd, k)
        qp.set("Q", d.QN, N)
        for k in range(N + 1):
            qp.set("Jbx", Jbx, k)
            qp.set("lbx", lbx, k)       # stage 0 is overwritten with x0 in solve()
            qp.set("ubx", ubx, k)
            if k < N:
                qp.set("Jbu", Jbu, k)
                qp.set("lbu", lbu, k)
                qp.set("ubu", ubu, k)
        self._qp, self._sol = qp, hpipm_ocp_qp_sol(dim)

        arg = hpipm_ocp_qp_solver_arg(dim, self.mode)
        arg.set("iter_max", self.max_iter)
        for key in ("tol_stat", "tol_eq", "tol_ineq", "tol_comp"):
            arg.set(key, self.tol_abs)
        self._dim, self._arg = dim, arg
        self._solver = hpipm_ocp_qp_solver(dim, arg)
        self._x = np.empty((d.B, d.n))
        self._status = np.zeros(d.B, dtype=np.int64)
        self._n_iter = np.zeros(d.B, dtype=np.int64)

        self._saved_affinity = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {self.cpu if self.cpu is not None else min(self._saved_affinity)})

    def _setup_general(self, hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol, hpipm_ocp_qp_solver_arg, hpipm_ocp_qp_solver):
        """Dimensions, the shared blocks and the solver for a ``GeneralOcpDataHost``; the initial state is a bound at stage 0."""
        d = self._data
        N, nx, nu, ng = d.N, d.nx, d.nu, d.ng
        assert not d.idxbx and d.idxbu == list(range(nu)), "the HPIPM adapter supports input bounds on all inputs only"
        dim = hpipm_ocp_qp_dim(N)
        for k in range(N + 1):
            dim.set("nx", nx, k)
            dim.set("nu", nu if k < N else 0, k)
            dim.set("nbx", nx if k == 0 else 0, k)
            dim.set("nbu", nu if k < N else 0, k)
            dim.set("ng", ng if k < N else 0, k)
            dim.set("ns", 0, k)
        qp = hpipm_ocp_qp(dim)
        qp.set("Jbx", np.eye(nx), 0)
        for k in range(N):
            qp.set("Jbu", np.eye(nu), k)
        self._qp, self._sol = qp, hpipm_ocp_qp_sol(dim)
        for field, (value, batched) in self._fields.items():           # shared blocks, set once
            if not batched:
                for k in self._hpipm_stages(field, value):
                    qp.set(field, value[k], k)
        arg = hpipm_ocp_qp_solver_arg(dim, self.mode)
        arg.set("iter_max", self.max_iter)
        for key in ("tol_stat", "tol_eq", "tol_ineq", "tol_comp"):
            arg.set(key, self.tol_abs)
        self._dim, self._arg = dim, arg
        self._solver = hpipm_ocp_qp_solver(dim, arg)
        self._x = np.empty((self._B, d.n))
        self._status = np.zeros(self._B, dtype=np.int64)
        self._n_iter = np.zeros(self._B, dtype=np.int64)
        self._solver_ms = 0.0
        self._saved_affinity = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {self.cpu if self.cpu is not None else min(self._saved_affinity)})

    def _hpipm_stages(self, field, value):
        """Stages of ``field`` that HPIPM has: the terminal constraint rows do not exist (the dimension ``ng`` is 0 there)."""
        n = value.shape[1] if self._fields[field][1] else value.shape[0]
        return range(n - 1 if field in ("C", "lg", "ug") else n)

    def _solve_general(self) -> None:
        d, solver, qp, sol = self._data, self._solver, self._qp, self._sol
        N, nx, blk = d.N, d.nx, d.nx + d.nu
        x, status, n_iter = self._x, self._status, self._n_iter
        per_problem = [(f, v, list(self._hpipm_stages(f, v))) for f, (v, batched) in self._fields.items() if batched]
        x0 = np.asarray(d.x0, dtype=self._fields["A"][0].dtype)
        solver_s = 0.0
        for i in range(self._B):
            for field, value, stages in per_problem:
                for k in stages:
                    qp.set(field, value[i, k], k)
            qp.set("lbx", x0[i], 0)
            qp.set("ubx", x0[i], 0)
            solver.solve(qp, sol)
            status[i] = solver.get("status")
            n_iter[i] = solver.get("iter")
            try:
                solver_s += float(solver.get("time_ext"))
            except Exception:
                pass
            for k in range(N):
                x[i, k * blk:k * blk + nx] = sol.get("x", k).ravel()
                x[i, k * blk + nx:(k + 1) * blk] = sol.get("u", k).ravel()
            x[i, N * blk:] = sol.get("x", N).ravel()
        self._solver_ms = 1e3 * solver_s

    @nvtx.annotate("hpipm::solve", color=SOLVER_COLORS["hpipm"])
    def solve(self) -> None:
        if self._general:
            self._solve_general()
            return
        d, solver, qp, sol = self._data, self._solver, self._qp, self._sol
        N, nx, blk = d.N, d.nx, d.nx + d.nu
        x, status, n_iter = self._x, self._status, self._n_iter
        for i in range(d.B):
            for k in range(N):
                qp.set("Q", d.Q[i], k)
                qp.set("R", d.R[i], k)
            qp.set("lbx", d.x0[i], 0)
            qp.set("ubx", d.x0[i], 0)
            solver.solve(qp, sol)
            status[i] = solver.get("status")
            n_iter[i] = solver.get("iter")
            for k in range(N):
                x[i, k * blk:k * blk + nx] = sol.get("x", k).ravel()
                x[i, k * blk + nx:(k + 1) * blk] = sol.get("u", k).ravel()
            x[i, N * blk:] = sol.get("x", N).ravel()

    def _collect_result(self) -> QPResult:
        # HPIPM status 0 = converged, 1 = max_iter, 2 = NaN, 3 = stop-criterion failure.
        return QPResult(solver_name=self.name, x=self._x.copy(), total_time_ms=0.0,
                        total_times_all=np.empty(0), n_solved=int((self._status == 0).sum()),
                        total=self._B if self._general else self._data.B, n_iter_max=int(self._n_iter.max()),
                        tol_used=self.tol_abs, info="1 CPU core" + (f"; HPIPM solver time {self._solver_ms:.1f} ms" if self._general else ""))

    def teardown(self) -> None:
        if self._saved_affinity is not None:
            os.sched_setaffinity(0, self._saved_affinity)
            self._saved_affinity = None
        self._qp = self._sol = self._solver = None
