"""PIQP CPU reference solver interfaces (sparse / dense, batched or
single-process loop), plus the generic sparse/dense host-data
normalization helpers (``_piqp_native_data`` / ``_piqp_dense_data``)
reused by the stacked GPU wrappers (cuclarabel, qoco-gpu).
"""

import os

import nvtx

import numpy as np

from typedef import (
    SparseBatchedQPDataHost,
    DenseBatchedQPDataHost,
    BatchedQPData,
    BatchedQPResult,
)
from .base import BatchedQPSolver, SOLVER_COLORS, _PIQP_AVAILABLE


def _build_piqp_problems(data: SparseBatchedQPDataHost) -> list:
    """Pre-build the per-problem CSC blocks + contiguous vectors PIQP expects.

    ``data`` must be a ``SparseBatchedQPDataHost`` so every problem is
    materialized from the *same* shared sparsity pattern (``to_scipy_csc``).
    This is essential: PIQP's ``update`` requires each problem to have the
    structure ``setup`` was built with. Converting dense matrices to CSC
    independently would give problems with mismatched patterns (numerical
    zeros differ), which PIQP silently rejects -- returning a wrong solution.
    Callers normalize dense input with ``data.to_sparse()`` first.

    Returns a length-B list of dicts with keys P, c, A, b, G, h_l, h_u, x_l,
    x_u (absent blocks left as None). Done once, outside the timed window.
    """
    def _csc(mat, i):
        return mat.to_scipy_csc(i) if mat is not None else None

    def _vec(v, i):
        return np.ascontiguousarray(v[i], dtype=np.float64) if v is not None else None

    probs = []
    for i in range(data.B):
        probs.append(dict(
            P=_csc(data.P, i), c=_vec(data.c, i),
            A=_csc(data.A, i), b=_vec(data.b, i),
            G=_csc(data.G, i), h_l=_vec(data.h_l, i), h_u=_vec(data.h_u, i),
            x_l=_vec(data.x_l, i), x_u=_vec(data.x_u, i),
        ))
    return probs


def _piqp_native_data(data: BatchedQPData) -> SparseBatchedQPDataHost:
    """Shared-pattern sparse view of the batch (one master pattern, per-problem
    values), so all problems are structurally identical for PIQP."""
    return data.to_sparse() if isinstance(data, DenseBatchedQPDataHost) else data


def _build_piqp_dense_problems(data: DenseBatchedQPDataHost) -> list:
    """Pre-build the per-problem dense blocks + contiguous vectors PIQP's
    ``DenseSolver`` expects (plain ndarrays, no sparsity pattern). ``data`` must
    be a ``DenseBatchedQPDataHost``; sparse input is materialized first.

    Returns a length-B list of dicts with keys P, c, A, b, G, h_l, h_u, x_l,
    x_u (absent blocks left as None). Done once, outside the timed window.
    """
    def _arr(v, i):
        return np.ascontiguousarray(v[i], dtype=np.float64) if v is not None else None

    probs = []
    for i in range(data.B):
        probs.append(dict(
            P=_arr(data.P, i), c=_arr(data.c, i),
            A=_arr(data.A, i), b=_arr(data.b, i),
            G=_arr(data.G, i), h_l=_arr(data.h_l, i), h_u=_arr(data.h_u, i),
            x_l=_arr(data.x_l, i), x_u=_arr(data.x_u, i),
        ))
    return probs


def _piqp_dense_data(data: BatchedQPData) -> DenseBatchedQPDataHost:
    """Dense view of the batch for PIQP's DenseSolver (densifies sparse input)."""
    return data.to_dense() if isinstance(data, SparseBatchedQPDataHost) else data


def _alloc_piqp_outputs(data: BatchedQPData) -> dict:
    """Parent-side result buffers, one row per batch problem; None for any
    constraint side absent from the input problem."""
    B, n, m, p = data.B, data.n, data.m, data.p
    has_gu = data.G is not None and data.h_u is not None
    has_gl = data.G is not None and data.h_l is not None
    z = lambda w: np.zeros((B, w), dtype=np.float64)
    return dict(
        x=z(n), status=np.zeros(B, dtype=np.int64), iters=np.zeros(B, dtype=np.int64),
        y=z(p) if p > 0 else None,
        z_u=z(m) if has_gu else None, z_l=z(m) if has_gl else None,
        z_xu=z(n) if data.x_u is not None else None,
        z_xl=z(n) if data.x_l is not None else None,
        s_u=z(m) if has_gu else None, s_l=z(m) if has_gl else None,
        s_xu=z(n) if data.x_u is not None else None,
        s_xl=z(n) if data.x_l is not None else None,
    )


def _piqp_result(name: str, data: BatchedQPData, out: dict) -> BatchedQPResult:
    """Build a BatchedQPResult from the filled output buffers (shared by the
    sequential and parallel PIQP solvers)."""
    import piqp
    B = data.B
    statuses = out["status"]
    optimal_statuses = {int(piqp.PIQP_SOLVED)}
    terminal_statuses = {
        int(piqp.PIQP_SOLVED),
        int(piqp.PIQP_PRIMAL_INFEASIBLE),
        int(piqp.PIQP_DUAL_INFEASIBLE),
    }
    idx_nonoptimal = [i for i in range(B) if int(statuses[i]) not in optimal_statuses]
    idx_unterminated = [i for i in range(B) if int(statuses[i]) not in terminal_statuses]
    return BatchedQPResult(
        x=out["x"],
        setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
        n_optimal=B - len(idx_nonoptimal), n_terminated=B - len(idx_unterminated),
        total=B,
        solver_name=name,
        index_nonoptimal=idx_nonoptimal,
        index_unterminated=idx_unterminated,
        n_iter_max=int(out["iters"].max()) if B > 0 else -1,
        y=out["y"],
        z_u=out["z_u"], z_l=out["z_l"], z_xu=out["z_xu"], z_xl=out["z_xl"],
        s_u=out["s_u"], s_l=out["s_l"], s_xu=out["s_xu"], s_xl=out["s_xl"],
    )


def _contiguous_chunks(B: int, k: int) -> list:
    """Split ``range(B)`` into ``k`` contiguous, approximately equal,
    non-empty ``(start, stop)`` ranges (requires ``1 <= k <= B``)."""
    base, rem = divmod(B, k)
    chunks, s = [], 0
    for j in range(k):
        e = s + base + (1 if j < rem else 0)
        chunks.append((s, e))
        s = e
    return chunks


class PiqpCpuBatchedSolverBase(BatchedQPSolver):
    """Shared machinery for the multiprocess PIQP CPU baselines.

    The batch is split into ``num_workers`` contiguous chunks, one assigned
    permanently to each worker process. Every worker holds one PIQP solver
    (pinned to a single native thread via ``threadpool_limits(1)``) and solves
    its fixed chunk on each ``solve()``; the chunk data is shipped once at
    setup, not re-serialized per solve. Processes use the ``spawn`` start method
    so the parent's CUDA context is never duplicated.

    It reports the wall time of N cores working in parallel, set by the slowest
    worker. Each worker warm-starts within its own chunk, so per-problem
    iteration counts depend on ``num_workers`` even though the solutions do not.

    Subclasses set ``_SOLVER_KIND`` ("sparse"/"dense", selecting PIQP's backend)
    and implement ``_build_problems`` (the per-problem blocks in that backend's
    matrix form).
    """

    _SOLVER_KIND: str = None

    def __init__(self, tol_abs: float = 1e-6, tol_rel: float = 1e-12,
                 max_iter: int = 300, dtype: str = "float64",
                 num_workers: int = None):
        super().__init__(tol_abs=tol_abs, tol_rel=tol_rel,
                         max_iter=max_iter, dtype=dtype)
        self.num_workers = num_workers
        self._procs = []
        self._conns = []

    def _build_problems(self, data: BatchedQPData) -> list:
        raise NotImplementedError

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _PIQP_AVAILABLE:
            raise ImportError("piqp is required for the PIQP CPU solvers")
        self._data = data
        self._probs = self._build_problems(data)
        requested = self.num_workers or (os.cpu_count() or 1)
        self._workers = max(1, min(requested, data.B, os.cpu_count() or 1))
        self._chunks = _contiguous_chunks(data.B, self._workers)

    def setup(self) -> None:
        import multiprocessing as mp
        from piqp_parallel_worker import piqp_worker

        ctx = mp.get_context("spawn")
        settings = dict(eps_abs=self.tol_abs, eps_rel=self.tol_rel,
                        max_iter=self.max_iter, solver_kind=self._SOLVER_KIND)
        self._out = _alloc_piqp_outputs(self._data)

        # One persistent worker per fixed chunk, talking over a duplex pipe.
        self._procs, self._conns = [], []
        for (s, e) in self._chunks:
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(target=piqp_worker,
                               args=(child_conn, self._probs[s:e], settings),
                               daemon=True)
            proc.start()
            child_conn.close()   # parent keeps only its end; EOF if worker dies
            self._procs.append(proc)
            self._conns.append(parent_conn)

        for k in range(len(self._conns)):
            self._recv(k)        # each worker reports "ready" once its solver is built

    def _recv(self, k):
        """Receive one message from worker k, raising if it errored or died.

        A blocking receive is enough: if the worker dies (e.g. a native PIQP
        crash) its end of the pipe closes, so ``recv`` raises ``EOFError``
        rather than hanging.
        """
        conn, proc = self._conns[k], self._procs[k]
        try:
            tag, payload = conn.recv()
        except EOFError:
            proc.join(timeout=1)
            raise RuntimeError(
                f"PIQP worker {k} died (exitcode={proc.exitcode}) "
                f"without sending a result")
        if tag == "error":
            raise RuntimeError(f"PIQP worker {k} failed:\n{payload}")
        return payload

    def solve(self) -> None:
        # Dispatch "solve" to every worker, then collect each chunk result.
        # Dispatch, the workers' solves, result IPC and this barrier are all
        # timed; process creation (setup) is not.
        for conn in self._conns:
            conn.send("solve")
        out = self._out
        for k, (s, e) in enumerate(self._chunks):
            for key, block in self._recv(k).items():
                out[key][s:e] = block

    def _collect_result(self) -> BatchedQPResult:
        return _piqp_result(self.name, self._data, self._out)

    def teardown(self) -> None:
        for conn in self._conns:
            try:
                conn.send("shutdown")
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2)
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        self._procs, self._conns = [], []


class PiqpSparseCpuBatchedSolver(PiqpCpuBatchedSolverBase):
    """Multiprocess PIQP **sparse** LDLT CPU baseline. Problems are materialized
    from one shared sparsity pattern so PIQP's ``update`` accepts them."""

    _SOLVER_KIND = "sparse"

    @property
    def name(self) -> str:
        return "piqp-sparse"

    def _build_problems(self, data: BatchedQPData) -> list:
        return _build_piqp_problems(_piqp_native_data(data))


class PiqpDenseCpuBatchedSolver(PiqpCpuBatchedSolverBase):
    """Multiprocess PIQP **dense** CPU baseline -- same machinery as the sparse
    variant but using PIQP's ``DenseSolver`` with dense per-problem matrices.
    Provided for comparison against the sparse path."""

    _SOLVER_KIND = "dense"

    @property
    def name(self) -> str:
        return "piqp-dense"

    def _build_problems(self, data: BatchedQPData) -> list:
        return _build_piqp_dense_problems(_piqp_dense_data(data))


class PiqpCpuSingleSolverBase(PiqpCpuBatchedSolverBase):
    """Single-process, SINGLE-CORE PIQP CPU baseline.

    Same problem build and same per-problem solve loop as the multiprocess
    base, but the whole batch is solved in this process: no worker subprocess
    and no inter-process result transfer. This is the natural single-process
    reference for the batched GPU solvers, without the IPC cost that
    ``PiqpCpuBatchedSolverBase(num_workers=1)`` would fold into the timed solve.
    The process is additionally PINNED TO ONE CORE for this solver's lifetime
    (see ``_pin_one_core``) -- measured behavior was already
    single-threaded (cpu/wall = 1.0), so this changes no numbers; it makes
    the "-1core" name a kernel-enforced guarantee rather than an observation.
    ``num_workers`` is ignored.

    Subclasses set ``_SOLVER_KIND`` and ``_build_problems`` exactly as for the
    multiprocess base.
    """

    _saved_affinity = None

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

    def _prepare_data(self, data: BatchedQPData) -> None:
        if not _PIQP_AVAILABLE:
            raise ImportError("piqp is required for the PIQP CPU solvers")
        self._pin_one_core()
        self._data = data
        self._probs = self._build_problems(data)

    def setup(self) -> None:
        import piqp

        self._pin_one_core()
        Solver = piqp.DenseSolver if self._SOLVER_KIND == "dense" \
            else piqp.SparseSolver
        self._out = _alloc_piqp_outputs(self._data)
        p0 = self._probs[0]
        solver = Solver()
        solver.settings.verbose = False
        solver.settings.eps_abs = self.tol_abs
        solver.settings.eps_rel = self.tol_rel
        solver.settings.max_iter = self.max_iter
        solver.setup(P=p0["P"], c=p0["c"], A=p0["A"], b=p0["b"],
                     G=p0["G"], h_l=p0["h_l"], h_u=p0["h_u"],
                     x_l=p0["x_l"], x_u=p0["x_u"])
        self._solver = solver

    def solve(self) -> None:
        from piqp_parallel_worker import _solve_chunk

        chunk = _solve_chunk(self._solver, self._probs)
        # _solve_chunk returns only the blocks present in the problem; scatter
        # them into the pre-allocated full-batch buffers (absent sides stay
        # None, matching what _piqp_result expects).
        for key, block in chunk.items():
            self._out[key][:] = block

    def _collect_result(self) -> BatchedQPResult:
        return _piqp_result(self.name, self._data, self._out)

    def teardown(self) -> None:
        self._solver = None
        self._restore_affinity()


class PiqpSparseCpuSingleSolver(PiqpCpuSingleSolverBase):
    """In-process, single-thread PIQP **sparse** LDLT CPU baseline."""

    _SOLVER_KIND = "sparse"

    @property
    def name(self) -> str:
        return "piqp-sparse-1core"

    def _build_problems(self, data: BatchedQPData) -> list:
        return _build_piqp_problems(_piqp_native_data(data))


class PiqpDenseCpuSingleSolver(PiqpCpuSingleSolverBase):
    """In-process, single-thread PIQP **dense** CPU baseline."""

    _SOLVER_KIND = "dense"

    @property
    def name(self) -> str:
        return "piqp-dense-1core"

    def _build_problems(self, data: BatchedQPData) -> list:
        return _build_piqp_dense_problems(_piqp_dense_data(data))




# ---------------------------------------------------------------------------
# PIQP with the sparse_multistage KKT backend (CPU, serial over the batch).
# Exploits the block structure of optimal-control QPs through the stacked
# variable order z = [x_0; u_0; ...; x_N]; consumes the flat sparse QP
# directly (no OCP spec). Kept for completeness; not in any default set.
# ---------------------------------------------------------------------------
_PIQP_MULTISTAGE_COLOR = "purple"


class PiqpMultistageBatchedSolver(BatchedQPSolver):
    """PIQP (CPU) with the ``sparse_multistage`` KKT backend, run serially.

    Consumes the flat stacked sparse QP (``SparseBatchedQPDataHost``) directly;
    no OCP spec is needed because the multistage structure is implicit in the
    variable ordering.
    """

    @property
    def name(self) -> str:
        return "piqp-multistage"

    def _prepare_data(self, data) -> None:
        if not _PIQP_AVAILABLE:
            raise ImportError("piqp is not installed")
        self._data = data
        B = data.B
        # Per-problem scipy CSC matrices (shared sparsity pattern) and vectors.
        # Built here, outside the timed window.
        self._P = [data.P.to_scipy_csc(i) for i in range(B)]
        self._A = [data.A.to_scipy_csc(i) for i in range(B)]
        self._c = data.c
        self._b = data.b
        self._x_l = data.x_l
        self._x_u = data.x_u

    @nvtx.annotate("piqp-multistage::setup", color=_PIQP_MULTISTAGE_COLOR)
    def setup(self) -> None:
        import piqp
        solver = piqp.SparseSolver()
        solver.settings.verbose = False
        solver.settings.eps_abs = self.tol_abs
        solver.settings.max_iter = self.max_iter
        solver.settings.kkt_solver = piqp.sparse_multistage
        solver.setup(P=self._P[0], c=self._c[0], A=self._A[0], b=self._b[0],
                     G=None, h_l=None, h_u=None,
                     x_l=self._x_l[0], x_u=self._x_u[0])
        self._solver = solver

    @nvtx.annotate("piqp-multistage::solve", color=_PIQP_MULTISTAGE_COLOR)
    def solve(self) -> None:
        data = self._data
        B, D = data.B, data.n
        solver = self._solver

        x_flat = np.empty((B, D), dtype=np.float64)
        status = np.empty(B, dtype=np.int64)
        n_iter = np.empty(B, dtype=np.int64)
        for i in range(B):
            solver.update(P=self._P[i], c=self._c[i], A=self._A[i], b=self._b[i],
                          G=None, h_l=None, h_u=None,
                          x_l=self._x_l[i], x_u=self._x_u[i])
            solver.solve()
            r = solver.result
            x_flat[i] = np.asarray(r.x, dtype=np.float64).reshape(D)
            status[i] = int(r.info.status)
            n_iter[i] = int(r.info.iter)

        self._x_flat = x_flat
        self._status = status
        self._n_iter = n_iter

    def _collect_result(self) -> BatchedQPResult:
        import piqp
        B = self._data.B
        optimal = int(piqp.PIQP_SOLVED)
        status = self._status
        idx_nonoptimal = [i for i in range(B) if status[i] != optimal]
        terminal = {optimal, int(piqp.PIQP_PRIMAL_INFEASIBLE),
                    int(piqp.PIQP_DUAL_INFEASIBLE)}
        idx_unterminated = [i for i in range(B) if status[i] not in terminal]

        return BatchedQPResult(
            x=self._x_flat,
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=B - len(idx_nonoptimal),
            n_terminated=B - len(idx_unterminated),
            total=B,
            solver_name=self.name,
            index_nonoptimal=idx_nonoptimal,
            index_unterminated=idx_unterminated,
            n_iter_max=int(self._n_iter.max()),
        )
