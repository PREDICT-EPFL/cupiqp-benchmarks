"""cuPIQP multistage interface (GPU, natively batched, block-tridiagonal KKT).

One ``cupiqp.OcpSolver`` solves the whole batch of box-constrained OCPs. The
dynamics, terminal cost and bounds are shared by the batch (passed unbatched,
broadcast inside the solver); the stage costs ``Q``, ``R`` and the initial state
``x0`` carry a leading batch axis. The data is already on the device when
``solve()`` runs, so nothing is copied in the timed window.
"""

import numpy as np
import nvtx
import warp as wp

from ..base import (QPSolverInterface, OcpDataHost, GeneralOcpDataHost, QPResult, SOLVER_COLORS,
                    _CUPIQP_AVAILABLE)

# OcpSolver field -> attribute of GeneralOcpDataHost, in the order they are set
_GENERAL_FIELDS = ("A", "B", "b", "Q", "R", "S", "q", "r", "C", "D", "lg", "ug", "lbx", "ubx", "lbu", "ubu")
# fields defined at stages 0..N (the others at 0..N-1)
_TERMINAL_FIELDS = ("Q", "q", "C", "lg", "ug", "lbx", "ubx")


def flatten_trajectory(x_traj: np.ndarray, u_traj: np.ndarray) -> np.ndarray:
    """Interleave (B, N+1, nx) states and (B, N, nu) inputs into (B, N*(nx+nu)+nx)."""
    B, N1, nx = x_traj.shape
    N, nu = u_traj.shape[1], u_traj.shape[2]
    blk = nx + nu
    x = np.empty((B, N * blk + nx))
    for k in range(N):
        x[:, k * blk:k * blk + nx] = x_traj[:, k]
        x[:, k * blk + nx:(k + 1) * blk] = u_traj[:, k]
    x[:, N * blk:] = x_traj[:, N]
    return x


class CupiqpMultistageSolver(QPSolverInterface):
    """cuPIQP multistage backend (``cupiqp.OcpSolver``)."""

    @property
    def name(self) -> str:
        return "cupiqp-multistage"

    def _prepare_data(self, data) -> None:
        if not _CUPIQP_AVAILABLE:
            raise ImportError("cupiqp is required for CupiqpMultistageSolver")
        self._data = data
        dt = wp.float32 if self.dtype == "float32" else wp.float64
        self._wp_dtype = dt
        arr = lambda a: wp.array(np.ascontiguousarray(a), dtype=dt, device="cuda")
        if isinstance(data, GeneralOcpDataHost):
            self._prepare_general(data, arr)
            return
        self._Ad, self._Bd, self._QN = arr(data.Ad), arr(data.Bd), arr(data.QN)
        self._Q, self._R, self._x0 = arr(data.Q), arr(data.R), arr(data.x0)
        self._lbx = arr(np.full(data.nx, -data.nx_max))
        self._ubx = arr(np.full(data.nx, data.nx_max))
        self._lbu = arr(np.full(data.nu, -data.nu_max))
        self._ubu = arr(np.full(data.nu, data.nu_max))

    def _prepare_general(self, d: GeneralOcpDataHost, arr) -> None:
        """Upload every stage block of every present field (batched or shared) to the device."""
        self._stage_arrays = {}
        for field in _GENERAL_FIELDS:
            value = getattr(d, field)
            if value is None:
                continue
            value = np.asarray(value)
            base = d.stage_shape(field)
            if value.shape == base:
                batched = False
            elif value.shape == (d.B_size,) + base:
                batched = True
            else:
                raise ValueError(f"field {field!r} has shape {value.shape}; expected {base} or {(d.B_size,) + base}")
            n_stages = base[0]
            self._stage_arrays[field] = [arr(value[:, k] if batched else value[k]) for k in range(n_stages)]
        self._x0 = arr(d.x0)

    def _setup_general(self) -> None:
        import cupiqp
        d = self._data
        s = cupiqp.OcpSolver(dtype=self._wp_dtype)
        s.settings.max_iter = self.max_iter
        s.settings.eps_abs = self.tol_abs
        s.settings.eps_rel = self.tol_rel
        s.settings.eps_duality_gap_abs = self.tol_abs
        s.settings.eps_duality_gap_rel = self.tol_rel
        s.settings.verbose = False
        s.setup(N=d.N, nx=d.nx, nu=d.nu, ng=d.ng, idxbx=d.idxbx, idxbu=d.idxbu, batch_size=d.B_size)
        for field, blocks in self._stage_arrays.items():
            for k, block in enumerate(blocks):
                s.set(field, k, block)
        s.set("x0", 0, self._x0)
        self._solver = s

    @nvtx.annotate("cupiqp-multistage::setup", color=SOLVER_COLORS["cupiqp"])
    def setup(self) -> None:
        if isinstance(self._data, GeneralOcpDataHost):
            self._setup_general()
            return
        import cupiqp
        d = self._data
        s = cupiqp.OcpSolver(dtype=self._wp_dtype)
        s.settings.max_iter = self.max_iter
        s.settings.eps_abs = self.tol_abs
        s.settings.eps_rel = self.tol_rel
        s.settings.eps_duality_gap_abs = self.tol_abs
        s.settings.eps_duality_gap_rel = self.tol_rel
        s.settings.verbose = False
        s.setup(N=d.N, nx=d.nx, nu=d.nu, ng=0, idxbx=list(range(d.nx)),
                idxbu=list(range(d.nu)), batch_size=d.B)
        for k in range(d.N):
            s.set("A", k, self._Ad)
            s.set("B", k, self._Bd)
            s.set("Q", k, self._Q)
            s.set("R", k, self._R)
            s.set("lbu", k, self._lbu)
            s.set("ubu", k, self._ubu)
            s.set("lbx", k, self._lbx)
            s.set("ubx", k, self._ubx)
        s.set("Q", d.N, self._QN)
        s.set("lbx", d.N, self._lbx)
        s.set("ubx", d.N, self._ubx)
        s.set("x0", 0, self._x0)
        self._solver = s

    @nvtx.annotate("cupiqp-multistage::solve", color=SOLVER_COLORS["cupiqp"])
    def solve(self) -> None:
        self._solver.solve()
        wp.synchronize_device("cuda")

    def _collect_result(self) -> QPResult:
        from cupiqp import Status
        info = self._solver.result.info
        status = info.status.numpy()
        iters = info.iter.numpy().copy()
        x = flatten_trajectory(self._solver.x_traj.numpy(), self._solver.u_traj.numpy())
        return QPResult(solver_name=self.name, x=x, total_time_ms=0.0, total_times_all=np.empty(0),
                        n_solved=int((status == Status.CUPIQP_SOLVED.value).sum()),
                        total=self._data.B_size if isinstance(self._data, GeneralOcpDataHost) else self._data.B, n_iter_max=int(iters.max()),
                        iters=iters, tol_used=self.tol_abs)

    def solved_count(self):
        from cupiqp import Status
        return int((self._solver.result.info.status.numpy() == Status.CUPIQP_SOLVED.value).sum())

    def teardown(self) -> None:
        self._solver = None
