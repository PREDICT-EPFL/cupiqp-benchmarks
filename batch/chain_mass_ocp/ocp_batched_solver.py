"""
cuPIQP OCP-solver wrapper for the batched chain-of-mass benchmark.

:class:`CupiqpOcpBatchedSolver` drives ``cupiqp.OcpSolver`` -- the structure-
exploiting optimal-control backend -- with a native batch axis (``batch_size =
B``). It declares the OCP dimensions once, fills in the shared dynamics and
terminal cost (broadcast across the batch) together with the per-element stage
weights ``Q, R`` and initial states, solves, and reconstructs the flat stacked
primal solution ``z = [x_0; u_0; ...; x_N]`` so it can be compared against the
other solvers and against HPIPM.

It subclasses the shared :class:`BatchedQPSolver` so it reuses the exact same
timing methodology (setup once, warm-up, ``n_repeats`` timed solves).
"""

from pathlib import Path
import sys

import numpy as np
import nvtx
import cupy as cp

_batch_dir = str(Path(__file__).resolve().parent.parent)
if _batch_dir not in sys.path:
    sys.path.insert(0, _batch_dir)
_repo_root = str(Path(__file__).resolve().parent.parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from batched_solver_interface import BatchedQPSolver, SOLVER_COLORS  # noqa: E402
from typedef import BatchedQPResult  # noqa: E402
from chain_mass_batched_problem import OcpBatchSpec  # noqa: E402

# Large finite bound used to leave the stage-0 state effectively unconstrained:
# x_0 is pinned by the initial-condition equality, so its box must not bind.
_FREE_BOUND = 1e8


class CupiqpOcpBatchedSolver(BatchedQPSolver):
    """cuPIQP OCP (multistage) solver, batched over ``batch_size = B``.

    Construct it with the :class:`OcpBatchSpec` produced by
    ``generate_batched_chain_mass``; the flat QP data passed to ``benchmark`` is
    used only for layout metadata and validation, not to rebuild the OCP.
    """

    def __init__(self, spec: OcpBatchSpec, tol_abs: float = 1e-6,
                 max_iter: int = 300, dtype: str = "float64"):
        super().__init__(tol_abs=tol_abs, max_iter=max_iter, dtype=dtype)
        self._spec = spec

    @property
    def name(self) -> str:
        return "cupiqp-ocp"

    def _prepare_data(self, data) -> None:
        # Keep the flat data for shape/layout metadata and validation.
        self._data = data
        spec = self._spec
        # Dynamics and the terminal cost are shared across the batch -> unbatched
        # cupy arrays (broadcast inside OcpSolver). The stage costs Q, R and the
        # initial state x0 are per-element -> leading batch axis of size B.
        self._Ad = cp.asarray(spec.Ad)
        self._Bd = cp.asarray(spec.Bd)
        self._Q = cp.asarray(spec.Q)      # (B, nx, nx)
        self._R = cp.asarray(spec.R)      # (B, nu, nu)
        self._QN = cp.asarray(spec.QN)    # (nx, nx), shared
        self._x0 = cp.asarray(spec.x0)    # (B, nx)
        nx, nu = spec.nx, spec.nu
        self._lbx = cp.full(nx, -spec.nx_max)
        self._ubx = cp.full(nx, spec.nx_max)
        self._lbu = cp.full(nu, -spec.nu_max)
        self._ubu = cp.full(nu, spec.nu_max)
        self._lbx0 = cp.full(nx, -_FREE_BOUND)
        self._ubx0 = cp.full(nx, _FREE_BOUND)

    @nvtx.annotate("cupiqp-ocp::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        import cupiqp
        spec = self._spec
        N, nx, nu = spec.N, spec.nx, spec.nu

        s = cupiqp.OcpSolver(dtype=self.dtype)
        s.settings.max_iter = self.max_iter
        s.settings.eps_abs = self.tol_abs
        s.settings.eps_rel = 1e-10
        s.settings.verbose = False
        s.setup(N=N, nx=nx, nu=nu, ng=0,
                idxbx=list(range(nx)), idxbu=list(range(nu)),
                batch_size=spec.B)

        # Per-stage dynamics and box bounds are broadcast across the batch; the
        # stage costs Q, R are batched (B, nx, nx) / (B, nu, nu) so each problem
        # gets its own perturbed weights (same across its stages).
        for k in range(N):
            s.set("A", k, self._Ad)
            s.set("B", k, self._Bd)
            s.set("Q", k, self._Q)
            s.set("R", k, self._R)
            s.set("lbu", k, self._lbu)
            s.set("ubu", k, self._ubu)
            # State bounds: stage 0 left free (x_0 pinned by x0), stages >=1 boxed.
            if k == 0:
                s.set("lbx", k, self._lbx0)
                s.set("ubx", k, self._ubx0)
            else:
                s.set("lbx", k, self._lbx)
                s.set("ubx", k, self._ubx)
        # Terminal stage N: terminal cost and state box.
        s.set("Q", N, self._QN)
        s.set("lbx", N, self._lbx)
        s.set("ubx", N, self._ubx)

        # Per-element initial state.
        s.set("x0", 0, self._x0)
        self._solver = s

    @nvtx.annotate("cupiqp-ocp::solve", color=SOLVER_COLORS["cupiqp"])
    def solve(self) -> None:
        self._solver.solve()
        cp.cuda.Device(0).synchronize()

    def _collect_result(self) -> BatchedQPResult:
        from cupiqp import Status as CupiqpStatus
        spec = self._spec
        N, nx, nu = spec.N, spec.nx, spec.nu
        blk = nx + nu
        B = spec.B
        D = spec.dim

        x_traj = cp.asnumpy(self._solver.x_traj)   # (B, N+1, nx)
        u_traj = cp.asnumpy(self._solver.u_traj)   # (B, N,   nu)

        # Interleave into the flat order z = [x_0; u_0; ...; x_{N-1}; u_{N-1}; x_N].
        x_flat = np.empty((B, D), dtype=np.float64)
        for k in range(N):
            x_flat[:, k * blk:k * blk + nx] = x_traj[:, k, :]
            x_flat[:, k * blk + nx:(k + 1) * blk] = u_traj[:, k, :]
        x_flat[:, N * blk:N * blk + nx] = x_traj[:, N, :]

        info = self._solver.result.info
        status_np = cp.asnumpy(info.status_value)
        optimal = CupiqpStatus.CUPIQP_SOLVED.value
        terminal = {
            optimal,
            CupiqpStatus.CUPIQP_PRIMAL_INFEASIBLE.value,
            CupiqpStatus.CUPIQP_DUAL_INFEASIBLE.value,
        }
        idx_nonoptimal = [i for i, st in enumerate(status_np) if st != optimal]
        idx_unterminated = [i for i, st in enumerate(status_np) if st not in terminal]
        n_iter_max = int(np.asarray(cp.asnumpy(info.iter)).max())

        return BatchedQPResult(
            x=x_flat,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B - len(idx_nonoptimal),
            n_terminated=B - len(idx_unterminated),
            total=B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal,
            index_unterminated=idx_unterminated,
            n_iter_max=n_iter_max,
        )
