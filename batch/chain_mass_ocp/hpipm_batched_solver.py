"""
HPIPM reference solver for the batched chain-of-mass benchmark.

HPIPM is a CPU optimal-control QP solver. It has no batch mode, so this wrapper
runs it serially over the batch: it allocates the OCP workspace once, then loops
over the B problems, re-setting the per-element stage costs ``Q, R`` and the
stage-0 state bounds (the initial state ``x0``) before each solve. It is included
as a trusted correctness reference, not as a parallel batched competitor; expect
its time to scale roughly linearly in B.

The wrapper subclasses the shared :class:`BatchedQPSolver` so it shares the exact
timing methodology with the GPU solvers, and returns the flat stacked primal
solution ``z = [x_0; u_0; ...; x_N]``.
"""

from pathlib import Path
import sys

import numpy as np
import nvtx

_batch_dir = str(Path(__file__).resolve().parent.parent)
if _batch_dir not in sys.path:
    sys.path.insert(0, _batch_dir)
_repo_root = str(Path(__file__).resolve().parent.parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from batched_solver_interface import BatchedQPSolver  # noqa: E402
from typedef import BatchedQPResult  # noqa: E402
from chain_mass_batched_problem import OcpBatchSpec  # noqa: E402

try:
    from hpipm_python import (
        hpipm_ocp_qp_dim,
        hpipm_ocp_qp,
        hpipm_ocp_qp_sol,
        hpipm_ocp_qp_solver,
        hpipm_ocp_qp_solver_arg,
    )
    _HPIPM_AVAILABLE = True
except ImportError:
    _HPIPM_AVAILABLE = False

_HPIPM_COLOR = "green"


class HpipmOcpBatchedSolver(BatchedQPSolver):
    """HPIPM (CPU) run serially over the batch; trusted correctness reference.

    Construct it with the :class:`OcpBatchSpec` produced by
    ``generate_batched_chain_mass``; the flat QP data passed to ``benchmark`` is
    used only for layout metadata.
    """

    def __init__(self, spec: OcpBatchSpec, tol_abs: float = 1e-6,
                 tol_rel: float = 1e-12, max_iter: int = 300,
                 dtype: str = "float64"):
        # HPIPM uses absolute tolerances only (tol_stat/eq/ineq/comp); tol_rel is
        # accepted for interface uniformity with the other batched solvers but is
        # not used by the HPIPM solver arguments.
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel,
                         max_iter=max_iter, dtype=dtype)
        self._spec = spec

    @property
    def name(self) -> str:
        return "hpipm"

    def _prepare_data(self, data) -> None:
        if not _HPIPM_AVAILABLE:
            raise ImportError("hpipm_python is not installed")
        self._data = data

    @nvtx.annotate("hpipm::setup", color=_HPIPM_COLOR)
    def setup(self) -> None:
        spec = self._spec
        N, nx, nu = spec.N, spec.nx, spec.nu

        dim = hpipm_ocp_qp_dim(N)
        for k in range(N + 1):
            dim.set("nx", nx, k)
            dim.set("nu", nu if k < N else 0, k)
            dim.set("nbx", nx, k)
            dim.set("nbu", nu if k < N else 0, k)
            dim.set("ng", 0, k)
            dim.set("ns", 0, k)

        qp = hpipm_ocp_qp(dim)
        for k in range(N):
            qp.set("A", spec.Ad, k)
            qp.set("B", spec.Bd, k)
        # Stage costs Q, R are per-element (set inside solve()); only the shared
        # dynamics and terminal cost are set here, once.
        qp.set("Q", spec.QN, N)

        Jbx = np.eye(nx)
        Jbu = np.eye(nu)
        lbx = -spec.nx_max * np.ones(nx)
        ubx = spec.nx_max * np.ones(nx)
        lbu = -spec.nu_max * np.ones(nu)
        ubu = spec.nu_max * np.ones(nu)
        for k in range(N + 1):
            qp.set("Jbx", Jbx, k)
            if k == 0:
                # Pinned by x0 (overwritten per problem in solve()); placeholder here.
                qp.set("lbx", spec.x0[0], k)
                qp.set("ubx", spec.x0[0], k)
            else:
                qp.set("lbx", lbx, k)
                qp.set("ubx", ubx, k)
            if k < N:
                qp.set("Jbu", Jbu, k)
                qp.set("lbu", lbu, k)
                qp.set("ubu", ubu, k)

        arg = hpipm_ocp_qp_solver_arg(dim, "speed")
        arg.set("iter_max", self.max_iter)
        arg.set("tol_stat", self.tol_abs)
        arg.set("tol_eq", self.tol_abs)
        arg.set("tol_ineq", self.tol_abs)
        arg.set("tol_comp", self.tol_abs)

        self._dim = dim
        self._qp = qp
        self._sol = hpipm_ocp_qp_sol(dim)
        self._solver = hpipm_ocp_qp_solver(dim, arg)

    @nvtx.annotate("hpipm::solve", color=_HPIPM_COLOR)
    def solve(self) -> None:
        spec = self._spec
        N, nx, nu = spec.N, spec.nx, spec.nu
        blk = nx + nu
        B = spec.B
        D = spec.dim

        x_flat = np.empty((B, D), dtype=np.float64)
        status = np.empty(B, dtype=np.int64)
        n_iter = np.zeros(B, dtype=np.int64)
        qp, sol, solver = self._qp, self._sol, self._solver

        for i in range(B):
            # Per-element stage costs and initial state.
            Qi, Ri = spec.Q[i], spec.R[i]
            for k in range(N):
                qp.set("Q", Qi, k)
                qp.set("R", Ri, k)
            x0_i = spec.x0[i]
            qp.set("lbx", x0_i, 0)
            qp.set("ubx", x0_i, 0)
            solver.solve(qp, sol)
            status[i] = int(solver.get("status"))
            try:
                n_iter[i] = int(solver.get("iter"))
            except Exception:
                n_iter[i] = -1
            for k in range(N):
                x_flat[i, k * blk:k * blk + nx] = np.asarray(sol.get("x", k)).ravel()
                x_flat[i, k * blk + nx:(k + 1) * blk] = np.asarray(sol.get("u", k)).ravel()
            x_flat[i, N * blk:N * blk + nx] = np.asarray(sol.get("x", N)).ravel()

        self._x_flat = x_flat
        self._status = status
        self._n_iter = n_iter

    def _collect_result(self) -> BatchedQPResult:
        spec = self._spec
        B = spec.B
        status = self._status
        # HPIPM status: 0 = converged, 1 = max_iter, 2 = NaN, 3 = stop-crit fail.
        idx_nonoptimal = [i for i in range(B) if status[i] != 0]
        idx_unterminated = [i for i in range(B) if status[i] not in (0, 1, 2, 3)]
        n_iter_max = int(self._n_iter.max()) if (self._n_iter >= 0).all() else -1

        return BatchedQPResult(
            x=self._x_flat,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B - len(idx_nonoptimal),
            n_terminated=B - len(idx_unterminated),
            total=B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal,
            index_unterminated=idx_unterminated,
            n_iter_max=n_iter_max,
        )
