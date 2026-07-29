"""Moreau batched conic solver interface (natively batched, plus a stacked
block-diagonal variant).

Implementation notes. The wrapper drives moreau through its torch frontend
(``moreau.torch.Solver``): unlike ``moreau.CompiledSolver`` -- whose public
``setup``/``solve`` coerce every input through ``np.asarray`` and therefore
only accept HOST arrays -- the torch frontend takes the value tensors on
whatever device they already live on, so no host<->device copy is paid inside
the timed solve. Auto-tuning (device='auto', direct_solve_method='auto')
benchmarks the candidate backends on the first solve of each solver instance;
after that (untimed, warm-up) solve the wrapper relocates its value tensors to
the WINNING device, so every timed solve runs with device-resident inputs
whether the tuner picked CUDA or CPU.

``MoreauBatchedSolver`` solves the batch natively (one interior-point
trajectory per QP); ``MoreauStackedBatchedSolver`` solves the batch as one
block-diagonal stacked mega-QP for the native-vs-stacked comparison.
"""

import numpy as np
import scipy.sparse as sp
import torch
import nvtx

from typedef import (
    SparseBatchedQPDataHost,
    DenseBatchedQPDataHost,
    UniformBatchedCsrMatrixHost,
    BatchedQPData,
    BatchedQPResult,
)
from .base import (
    BatchedQPSolver,
    SOLVER_COLORS,
    _MOREAU_AVAILABLE,
)

# Dense (B, m, n) -> shared-pattern UniformBatchedCsrMatrixHost. Defined on
# the data class; bound here for the conic / sparse builders below.
_extract_sparse_batch = DenseBatchedQPDataHost._extract_sparse_batch


def _build_batched_cone_A_batch(data: BatchedQPData) -> UniformBatchedCsrMatrixHost:
    """Build the shared-pattern conic matrix batch from DENSE input.

    The conic A is the row stack ``[A_eq[i]; G[i]; -G[i]; I; -I]`` per batch
    (with the obvious blocks omitted when the corresponding data field is
    None). The CSR pattern is the union over all batch members, so numerical
    zeros in problem 0 do not discard coefficients required by later problems.
    """
    B, n, p = data.B, data.n, data.p
    parts = []
    if p > 0:
        parts.append(data.A)
    if data.G is not None and data.h_u is not None:
        parts.append(data.G)
    if data.G is not None and data.h_l is not None:
        parts.append(-data.G)
    if data.x_u is not None:
        parts.append(np.broadcast_to(np.eye(n), (B, n, n)))
    if data.x_l is not None:
        parts.append(np.broadcast_to(-np.eye(n), (B, n, n)))
    A_cone = (np.concatenate(parts, axis=1)
              if parts else np.zeros((B, 0, n), dtype=data.P.dtype))
    return _extract_sparse_batch(A_cone)


def _build_batched_cone_A_batch_from_sparse(
        data: SparseBatchedQPDataHost) -> UniformBatchedCsrMatrixHost:
    """Sparse-input counterpart of ``_build_batched_cone_A_batch``.

    Builds the same conic row stack ``[A_eq[i]; G[i]; -G[i]; I; -I]`` directly
    from the shared-pattern CSR blocks, never materializing dense ``(B, m, n)``
    arrays (which for e.g. the chain-mass OCP QPs would run to tens of GB).
    The stacked pattern is the row concatenation of the block patterns, and the
    per-batch values concatenate in the same row order (scipy's CSR vstack
    keeps each block's data layout).
    """
    B, n = data.B, data.n
    dtype = data.P.values.dtype
    pats, vals = [], []

    def _add(pattern, values):
        pats.append(pattern)
        vals.append(np.broadcast_to(values, (B, pattern.nnz)))

    if data.A is not None and data.p > 0:
        _add(data.A.pattern, data.A.values)
    if data.G is not None and data.h_u is not None:
        _add(data.G.pattern, data.G.values)
    if data.G is not None and data.h_l is not None:
        _add(data.G.pattern, -data.G.values)
    if data.x_u is not None or data.x_l is not None:
        eye = sp.identity(n, format="csr", dtype=dtype)
        ones = np.ones((1, n), dtype=dtype)
        if data.x_u is not None:
            _add(eye, ones)
        if data.x_l is not None:
            _add(eye, -ones)

    if not pats:
        return UniformBatchedCsrMatrixHost(
            pattern=sp.csr_matrix((0, n), dtype=dtype),
            values=np.zeros((B, 0), dtype=dtype))
    pattern = sp.vstack(pats, format="csr")
    values = np.concatenate(vals, axis=1)
    return UniformBatchedCsrMatrixHost(pattern=pattern, values=values)


def _moreau_cone_blocks(data: BatchedQPData):
    """Ordered conic row blocks ``(name, width)`` of the stack built by
    ``_build_batched_cone_A_batch``: the zero-cone equality block first, then
    the nonneg-cone blocks. ``name`` is one of 'eq', 'u', 'l', 'xu', 'xl'.
    """
    n, p, m = data.n, data.p, data.m
    blocks = []
    if p > 0:
        blocks.append(("eq", p))
    if data.G is not None and data.h_u is not None:
        blocks.append(("u", m))
    if data.G is not None and data.h_l is not None:
        blocks.append(("l", m))
    if data.x_u is not None:
        blocks.append(("xu", n))
    if data.x_l is not None:
        blocks.append(("xl", n))
    return blocks


def _moreau_split_duals(data: BatchedQPData, z: np.ndarray, s: np.ndarray) -> dict:
    """Split moreau's conic dual ``z`` and slack ``s`` (each ``(B, total)``)
    into BatchedQPResult dual/slack fields.

    moreau solves ``min 0.5 x'Px + q'x s.t. A_cone x + s = b_cone, s in K``
    with KKT ``P x + q + A_cone^T z = 0`` and ``z`` in the dual cone. With the
    row stack ``[A_eq; G; -G; I; -I]`` the dual blocks map straight onto the
    QP multipliers (no sign change) and the slack blocks onto the per-side
    constraint slacks. The equality (zero-cone) slack is ~0 and not reported.
    """
    z = np.asarray(z)
    s = np.asarray(s)
    out = dict(y=None, z_u=None, z_l=None, z_xu=None, z_xl=None,
               s_u=None, s_l=None, s_xu=None, s_xl=None)
    col = 0
    for name, w in _moreau_cone_blocks(data):
        zb = z[:, col:col + w]
        sb = s[:, col:col + w]
        col += w
        if name == "eq":
            out["y"] = zb
        else:
            out["z_" + name] = zb
            out["s_" + name] = sb
    return out


def _iterations_as_numpy(iters):
    """moreau's ``info.iterations`` as a numpy array, whichever backend won
    the auto-tune (list / numpy array / torch tensor)."""
    if torch.is_tensor(iters):
        iters = iters.cpu().numpy()
    return np.asarray(iters)


class MoreauBatchedSolver(BatchedQPSolver):
    """moreau batched conic solver (torch frontend, device-resident values).

    Converts QP to conic form:
        min 0.5 x^T P x + q^T x
        s.t.  A_cone x + s = b_cone,  s in K

    where K = {0}^p x R+^(num_ineq) for equality + inequality constraints.

    The value tensors are handed to moreau on-device (see the module
    docstring): after the first (warm-up, untimed) solve locks the auto-tuned
    backend, the tensors follow the winning device, so timed solves pay no
    host<->device transfer.
    """

    # KKT backend knobs, overridden by the fixed-backend subclasses below.
    _DIRECT_METHOD = "cudss"
    _DEVICE = "auto"
    _AUTO_TUNE = True

    # First-choice placement of the value tensors, before the auto-tuner has
    # picked a device; updated by _follow_tuned_device() after the first solve.
    _target_device = "cuda"

    @property
    def name(self) -> str:
        return "moreau"

    def _torch_dtype(self):
        return torch.float32 if self.dtype == "float32" else torch.float64

    def _prepare_data(self, data: SparseBatchedQPDataHost) -> None:
        if not _MOREAU_AVAILABLE:
            raise ImportError("moreau is required for MoreauBatchedSolver")

        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        native_dtype = self._torch_dtype()
        target = self._target_device

        # Build conic bounds; the shared matrix pattern is packed below.
        # Row blocks: [A_eq; G (upper); -G (lower); I (x_upper); -I (x_lower)]
        b_parts_np = []
        num_zero = 0
        num_nonneg = 0

        if p > 0:
            b_parts_np.append(data.b)  # (B, p)
            num_zero = p

        if data.G is not None and data.h_u is not None:
            b_parts_np.append(data.h_u)
            num_nonneg += m
        if data.G is not None and data.h_l is not None:
            b_parts_np.append(-data.h_l)
            num_nonneg += m
        if data.x_u is not None:
            b_parts_np.append(data.x_u)
            num_nonneg += n
        if data.x_l is not None:
            b_parts_np.append(-data.x_l)
            num_nonneg += n

        # Moreau stores one pattern with per-problem values. Sparse input
        # (shared-pattern CSR blocks) is consumed directly -- densifying e.g.
        # the chain-mass OCP QPs would need tens of GB. Dense input keeps the
        # original path: construct the pattern from the union across the batch.
        if isinstance(data, SparseBatchedQPDataHost):
            P_batch = data.P
            A_batch = _build_batched_cone_A_batch_from_sparse(data)
        else:
            P_batch = _extract_sparse_batch(data.P)
            A_batch = _build_batched_cone_A_batch(data)
        self._P_sp = P_batch.pattern
        self._A_sp = A_batch.pattern
        self._num_zero = num_zero
        self._num_nonneg = num_nonneg

        # Value tensors on the target device (the tuner's winner once known),
        # so the timed solve() passes device-resident inputs -- no per-solve
        # host->device copy inside the timed window.
        self._P_vals = torch.tensor(np.ascontiguousarray(P_batch.values),
                                    dtype=native_dtype, device=target)
        self._A_vals = torch.tensor(np.ascontiguousarray(A_batch.values),
                                    dtype=native_dtype, device=target)
        self._q = torch.tensor(data.c, dtype=native_dtype, device=target)
        if b_parts_np:
            self._b = torch.tensor(np.concatenate(b_parts_np, axis=1),
                                   dtype=native_dtype, device=target)
        else:
            self._b = torch.zeros(B, 0, dtype=native_dtype, device=target)

    @nvtx.annotate("moreau::setup", color=SOLVER_COLORS["moreau"])
    def setup(self) -> None:
        import moreau
        from moreau.torch import Solver as MoreauTorchSolver
        # Derive the moreau batch size and variable count from the PREPARED
        # tensors, not from the input data: for the natively batched wrapper
        # they coincide with (data.B, data.n), while the stacked subclass
        # prepares ONE mega-QP (values (1, ...), n = B * data.n) and reuses
        # this setup unchanged.
        B = int(self._P_vals.shape[0])
        n = int(self._P_sp.shape[1])

        cones = moreau.Cones(num_zero_cones=self._num_zero,
                             num_nonneg_cones=self._num_nonneg)
        
        # KKT backend from the class knobs: the base class pins cudss (GPU);
        # the fixed-backend subclasses select cudss/faer-1t explicitly with
        # tuning disabled, so each variant is measured on exactly one path.
        ipm_settings = moreau.IPMSettings(
            direct_solve_method=self._DIRECT_METHOD,
            tol_feas=self.tol_abs,
            cudss_ir_steps=0,
        )
        settings = moreau.Settings(
            solver='ipm',
            batch_size=B,
            auto_tune=self._AUTO_TUNE,
            max_iter=self.max_iter,
            enable_grad=False,
            ipm_settings=ipm_settings,
            device=self._DEVICE,
        )

        self._solver = MoreauTorchSolver(
            n=n, m=self._A_sp.shape[0],
            P_row_offsets=torch.tensor(self._P_sp.indptr, dtype=torch.int32),
            P_col_indices=torch.tensor(self._P_sp.indices, dtype=torch.int32),
            A_row_offsets=torch.tensor(self._A_sp.indptr, dtype=torch.int32),
            A_col_indices=torch.tensor(self._A_sp.indices, dtype=torch.int32),
            cones=cones,
            settings=settings,
        )

    def update_data(self, data: SparseBatchedQPDataHost) -> None:
        """Value-only chunk swap: rebuild the value tensors and keep the solver.

        moreau's torch frontend takes the value tensors as ``solve()``
        arguments, and the solver object itself depends only on the CSR
        patterns, cones, and batch size -- which successive chunks of one pool
        share by construction. So a chunk swap only re-runs ``_prepare_data``
        (host -> device values, placed on the tuner's winning device) and
        reuses the existing solver, keeping its auto-tuned backend instead of
        re-tuning on every chunk. Falls back to a full re-setup if the
        extracted union pattern happens to differ (an entry numerically zero
        across one whole chunk but not another).
        """
        old_P, old_A = self._P_sp, self._A_sp
        self._prepare_data(data)
        same_pattern = (
            np.array_equal(old_P.indptr, self._P_sp.indptr)
            and np.array_equal(old_P.indices, self._P_sp.indices)
            and np.array_equal(old_A.indptr, self._A_sp.indptr)
            and np.array_equal(old_A.indices, self._A_sp.indices)
        )
        if not same_pattern:
            self.teardown()
            self.setup()

    def _follow_tuned_device(self) -> None:
        """Move the value tensors to the auto-tuner's winning device.

        Runs at the end of every solve(): after the FIRST (warm-up, untimed)
        solve the tuner has locked a device ('cpu' or 'cuda'), and if it is
        not where the tensors live they are relocated once -- every later call
        is a no-op -- so the timed solves pass device-resident inputs and pay
        no transfer, whichever backend won.
        """
        dev = torch.device(str(self._solver.device))
        if self._P_vals.device.type != dev.type:
            self._target_device = str(dev)
            self._P_vals = self._P_vals.to(dev)
            self._A_vals = self._A_vals.to(dev)
            self._q = self._q.to(dev)
            self._b = self._b.to(dev)

    @nvtx.annotate("moreau::solve", color=SOLVER_COLORS["moreau"])
    def solve(self) -> None:
        with torch.no_grad():
            self._last_sol = self._solver.solve(self._P_vals, self._A_vals,
                                                self._q, self._b)
        torch.cuda.synchronize()
        self._follow_tuned_device()

    def _collect_result(self) -> BatchedQPResult:
        import moreau
        optimal_statuses = {
            moreau.SolverStatus.Solved,
            moreau.SolverStatus.AlmostSolved,
        }
        terminal_statuses = {
            *optimal_statuses,
            moreau.SolverStatus.PrimalInfeasible,
            moreau.SolverStatus.DualInfeasible,
            moreau.SolverStatus.AlmostPrimalInfeasible,
            moreau.SolverStatus.AlmostDualInfeasible,
        }
        status = list(self._solver.info.status)
        idx_nonoptimal = [i for i, s in enumerate(status) if s not in optimal_statuses]
        idx_unterminated = [i for i, s in enumerate(status) if s not in terminal_statuses]
        iters = _iterations_as_numpy(self._solver.info.iterations)
        # Split moreau's conic dual / slack into the per-side fields (D2H here
        # is outside the timed window).
        duals = _moreau_split_duals(self._data,
                                    self._last_sol.z.cpu().numpy(),
                                    self._last_sol.s.cpu().numpy())
        return BatchedQPResult(
            x=self._last_sol.x.cpu().numpy(),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=len(status) - len(idx_nonoptimal),
            n_terminated=len(status) - len(idx_unterminated), total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal, index_unterminated=idx_unterminated,
            n_iter_max=int(np.max(iters)),
            n_iter_per_qp=np.asarray(iters, dtype=int),
            **duals,
        )


class MoreauCudssBatchedSolver(MoreauBatchedSolver):
    """Natively batched moreau with the KKT backend PINNED to cuDSS (GPU)."""

    _DIRECT_METHOD = "cudss"
    _DEVICE = "cuda"
    _AUTO_TUNE = False
    _target_device = "cuda"

    @property
    def name(self) -> str:
        return "moreau-cudss"


class MoreauQdldlBatchedSolver(MoreauBatchedSolver):
    """Natively batched moreau with the KKT backend PINNED to qdldl (CPU),
    and the PROCESS pinned to ONE core while this solver is alive.

    moreau parallelizes over batch members with an internal thread pool that
    exposes no size knob and ignores RAYON_NUM_THREADS / OMP_NUM_THREADS
    (measured ~9 busy cores). To make its CPU timing comparable with the
    single-threaded PIQP reference loop, this wrapper restricts the process
    to a single core via CPU affinity for its lifetime: set in
    ``_prepare_data`` (before the pool's threads are spawned) and restored in
    ``teardown`` (which ``benchmark`` always runs in a ``finally``), so other
    solvers in the same process are unaffected.
    """

    _DIRECT_METHOD = "qdldl"
    _DEVICE = "cpu"
    _AUTO_TUNE = False
    _target_device = "cpu"

    _saved_affinity = None

    @property
    def name(self) -> str:
        return "moreau-qdldl"

    def _pin_one_core(self) -> None:
        """Restrict the process to ONE core (kernel-enforced CPU affinity).

        The backend's internal threads still exist but time-share a single
        core, so the timed solve is genuinely single-core. Restored by
        ``teardown`` (which the harness always runs in a ``finally``), so the
        pin never leaks to the next solver in the same process.
        """
        import os
        if self._saved_affinity is None:
            self._saved_affinity = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {min(self._saved_affinity)})

    def _restore_affinity(self) -> None:
        import os
        if self._saved_affinity is not None:
            os.sched_setaffinity(0, self._saved_affinity)
            self._saved_affinity = None

    def _prepare_data(self, data) -> None:
        self._pin_one_core()
        super()._prepare_data(data)

    def setup(self) -> None:
        # Re-pin in case the update_data fallback path ran teardown (which
        # restores affinity) before re-running setup.
        self._pin_one_core()
        super().setup()

    def teardown(self) -> None:
        self._restore_affinity()
        super().teardown()


class MoreauStackedBatchedSolver(MoreauBatchedSolver):
    """Moreau run on a batch by solving ONE stacked block-diagonal mega-QP.

    The B problems are concatenated into a single QP (P = blkdiag(P_i),
    conic rows [blkdiag(A_eq); blkdiag(G); -blkdiag(G); I; -I]) and handed to
    moreau with batch_size=1 -- the same stacked formulation as
    ``CupiqpSparseStackedBatchedSolver`` / cuclarabel / qoco-gpu, so the
    coupling penalty of one shared interior-point trajectory can be measured
    on the SAME algorithm as the natively batched ``MoreauBatchedSolver``.

    Requires sparse input (``SparseBatchedQPDataHost``): the mega-QP is built
    by block-diagonal stacking of the shared-pattern CSR blocks. Solver setup
    and solve are inherited unchanged (they read the prepared tensors); only
    data preparation and result collection differ. Like cuclarabel / qoco-gpu
    it reports ONE status / iteration count for the whole batch, replicated to
    every member; the harness's independent KKT check then recomputes true
    per-problem optimality.
    """

    @property
    def name(self) -> str:
        return "moreau-stacked"

    def _prepare_data(self, data: SparseBatchedQPDataHost) -> None:
        if not _MOREAU_AVAILABLE:
            raise ImportError("moreau is required for MoreauStackedBatchedSolver")
        if not isinstance(data, SparseBatchedQPDataHost):
            raise TypeError("MoreauStackedBatchedSolver requires sparse "
                            "input (SparseBatchedQPDataHost); the mega-QP is "
                            "built from the shared-pattern CSR blocks.")
        from .interface_cupiqp import _stack_block_diag

        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        native_dtype = self._torch_dtype()
        target = self._target_device
        pat_dtype = data.P.values.dtype

        # Conic rows of the mega-QP, member-major within each block. The zero
        # cone (all equality rows) comes first, then the non-negative rows --
        # the same block order as the batched wrapper, just B-fold wide.
        pats, vals, b_parts = [], [], []
        num_zero = 0
        num_nonneg = 0
        if data.A is not None and p > 0:
            Ab = _stack_block_diag(data.A)
            pats.append(Ab.pattern)
            vals.append(Ab.values)
            b_parts.append(data.b.reshape(1, -1))
            num_zero = B * p
        if data.G is not None and data.h_u is not None:
            Gb = _stack_block_diag(data.G)
            pats.append(Gb.pattern)
            vals.append(Gb.values)
            b_parts.append(data.h_u.reshape(1, -1))
            num_nonneg += B * m
        if data.G is not None and data.h_l is not None:
            Gb = _stack_block_diag(data.G)
            pats.append(Gb.pattern)
            vals.append(-Gb.values)
            b_parts.append(-data.h_l.reshape(1, -1))
            num_nonneg += B * m
        if data.x_u is not None or data.x_l is not None:
            eye = sp.identity(B * n, format="csr", dtype=pat_dtype)
            ones = np.ones((1, B * n), dtype=pat_dtype)
            if data.x_u is not None:
                pats.append(eye)
                vals.append(ones)
                b_parts.append(data.x_u.reshape(1, -1))
                num_nonneg += B * n
            if data.x_l is not None:
                pats.append(eye)
                vals.append(-ones)
                b_parts.append(-data.x_l.reshape(1, -1))
                num_nonneg += B * n

        P_big = _stack_block_diag(data.P)
        self._P_sp = P_big.pattern
        if pats:
            self._A_sp = sp.vstack(pats, format="csr")
            A_vals = np.concatenate(vals, axis=1)
        else:
            self._A_sp = sp.csr_matrix((0, B * n), dtype=pat_dtype)
            A_vals = np.zeros((1, 0), dtype=pat_dtype)
        self._num_zero = num_zero
        self._num_nonneg = num_nonneg

        # One mega-problem: every values/vector tensor has leading dim 1, so
        # the inherited setup() builds the moreau solver with batch_size=1.
        self._P_vals = torch.tensor(np.ascontiguousarray(P_big.values),
                                    dtype=native_dtype, device=target)
        self._A_vals = torch.tensor(np.ascontiguousarray(A_vals),
                                    dtype=native_dtype, device=target)
        self._q = torch.tensor(data.c.reshape(1, -1), dtype=native_dtype,
                               device=target)
        if b_parts:
            self._b = torch.tensor(np.concatenate(b_parts, axis=1),
                                   dtype=native_dtype, device=target)
        else:
            self._b = torch.zeros(1, 0, dtype=native_dtype, device=target)

    def _collect_result(self) -> BatchedQPResult:
        import moreau
        optimal_statuses = {
            moreau.SolverStatus.Solved,
            moreau.SolverStatus.AlmostSolved,
        }
        terminal_statuses = {
            *optimal_statuses,
            moreau.SolverStatus.PrimalInfeasible,
            moreau.SolverStatus.DualInfeasible,
            moreau.SolverStatus.AlmostPrimalInfeasible,
            moreau.SolverStatus.AlmostDualInfeasible,
        }
        data = self._data
        B, n = data.B, data.n

        # One mega-solve -> one status / iteration count for the whole batch,
        # reported for every member (the harness's KKT check re-scores each
        # problem independently afterwards).
        status = list(self._solver.info.status)
        ok = status[0] in optimal_statuses
        terminated = status[0] in terminal_statuses
        idx_bad = [] if ok else list(range(B))
        idx_unterm = [] if terminated else list(range(B))
        iters = _iterations_as_numpy(self._solver.info.iterations)

        x = self._last_sol.x.cpu().numpy().reshape(B, n)
        z = self._last_sol.z.cpu().numpy().reshape(-1)
        s = self._last_sol.s.cpu().numpy().reshape(-1)

        # Un-stack the conic dual / slack: each block is member-major, so a
        # (B, w) reshape recovers the per-member fields.
        duals = dict(y=None, z_u=None, z_l=None, z_xu=None, z_xl=None,
                     s_u=None, s_l=None, s_xu=None, s_xl=None)
        col = 0
        for blk, w in _moreau_cone_blocks(data):
            zb = z[col:col + B * w].reshape(B, w)
            sb = s[col:col + B * w].reshape(B, w)
            col += B * w
            if blk == "eq":
                duals["y"] = zb
            else:
                duals["z_" + blk] = zb
                duals["s_" + blk] = sb

        return BatchedQPResult(
            x=x,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B if ok else 0,
            n_terminated=B if terminated else 0, total=B,
            solver_name=self.name,
            index_nonoptimal=idx_bad, index_unterminated=idx_unterm,
            n_iter_max=int(np.max(iters)),
            **duals,
        )
