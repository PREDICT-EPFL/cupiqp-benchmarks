"""
Benchmark socu (structured block-tridiagonal Cholesky) against cuDSS (general
sparse direct) on batches of symmetric positive-definite block-tridiagonal
linear systems.

Both solvers factorize and solve the SAME family of systems

    Psi_k x_k = b_k,        k = 1 .. B

where each Psi_k is a symmetric positive-definite block-tridiagonal matrix with
N diagonal blocks of size n x n (so Psi_k is (N*n) x (N*n)):

    Psi = [ D_1  E_1^T                  ]
          [ E_1  D_2   E_2^T            ]
          [      E_2   D_3   ...        ]
          [               ...   E_{N-1}^T]
          [            E_{N-1}   D_N    ]

This structure is exactly the reduced KKT system of a multistage optimal-control
problem (N = horizon, n = per-stage state+input dimension), which is socu's
target application.

  - socu factorizes the block-tridiagonal structure directly with batched Warp
    tile kernels (its public ``create_cholesky_factor_launch`` and
    ``create_cholesky_solve_launch``).
  - cuDSS treats each Psi_k as a generic scalar sparse matrix and uses cuDSS
    uniform batching, driven directly through nvmath-python's ``DirectSolver``.
    The matrix is declared symmetric positive definite with a lower-triangle
    view; cuDSS is given no semantic block-tridiagonal structure. The sparsity
    pattern is identical across the batch.

Timing methodology. We report pure solver execution time, separated into two
phases (milliseconds):

  - ``factor_ms``: factorization only (excludes matrix refresh/copy).
  - ``solve_ms``:  triangular solve, i.e. forward + backward substitution, only
    (excludes right-hand-side refresh/copy).
  - ``total_ms``:  ``factor_ms + solve_ms``.

Both backends factorize in place and the solve overwrites its right-hand side,
so a buffer refresh from a pristine device copy is required to keep every timed
call a valid operation. That restore happens BEFORE each timed call and is
excluded from the measurement, so the headline numbers reflect linear algebra
only, not the differing refresh/copy mechanics of the two backends. Each timed
call is bracketed by backend-specific synchronization (Warp for socu, the CuPy
stream for cuDSS); we report the median per-call time over several loops.

The socu path uses NumPy host arrays and Warp device arrays only. CuPy is used
solely to drive the cuDSS backend through nvmath.

This script only runs the benchmark and writes JSON. Run ``plot_results.py`` on
the resulting JSON to produce the figures. NVTX ranges are emitted so
``nsys profile python benchmark_socu_vs_cudss.py ...`` captures each solver and
batch size.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import cupy as cp
import cupyx.scipy.sparse as csp
import scipy.sparse as sp
import warp as wp
import nvtx

from socu.block_tridiag_solver import (
    create_cholesky_factor_launch,
    create_cholesky_solve_launch,
    calculate_off_diag_storage_len,
)
# cuDSS is driven directly through nvmath-python's DirectSolver. cuPIQP's
# cupiqp.sparse.sparse_direct_solver.CudssSparseDirectSolver is used only as a
# reference for the uniform-batching setup; it is intentionally NOT imported.
from nvmath.sparse.advanced import (
    DirectSolver,
    DirectSolverAlgType,
    DirectSolverOptions,
    DirectSolverMatrixType,
    DirectSolverMatrixViewType,
    ExecutionCUDA,
)
from nvmath.bindings import cudss as cudss_bindings


SOLVER_NAMES = ["socu", "cudss"]

_WP_DTYPE = {"f64": wp.float64, "f32": wp.float32}
_NP_DTYPE = {"f64": np.float64, "f32": np.float32}
_CP_DTYPE = {"f64": cp.float64, "f32": cp.float32}


def _blue(s: str) -> str:
    return f"\033[94m{s}\033[0m"


# --------------------------------------------------------------------------- #
# Problem generation
# --------------------------------------------------------------------------- #
def generate_problems(N: int, n: int, B: int, seed: int, np_dtype):
    """Generate B random SPD block-tridiagonal systems.

    Each system is built as Psi = F F^T where F is lower block-bidiagonal with
    diagonal blocks G_i = tril(randn) + 10 I (well conditioned, full rank) and
    subdiagonal blocks H_i = randn. This guarantees a symmetric positive-definite
    block-tridiagonal Psi without ever forming the dense (N*n) x (N*n) matrix.

    Returns
    -------
    D    : (B, N, n, n)     diagonal blocks D_i
    E    : (B, N-1, n, n)   subdiagonal blocks E_i = Psi[(i+1), i]
    b    : (B, N, n)        right-hand sides
    """
    rng = np.random.default_rng(seed)
    eye = np.eye(n)
    G = np.tril(rng.standard_normal((B, N, n, n))) + 10.0 * eye
    H = rng.standard_normal((B, N - 1, n, n))

    Gt = np.swapaxes(G, -1, -2)
    Ht = np.swapaxes(H, -1, -2)

    D = G @ Gt                                  # (B, N, n, n)
    D[:, 1:] += H @ Ht                          # add H_{i-1} H_{i-1}^T to D_i, i>=1
    E = H @ Gt[:, : N - 1]                      # E_i = H_i G_i^T

    b = rng.standard_normal((B, N, n))

    return (D.astype(np_dtype), E.astype(np_dtype), b.astype(np_dtype))


def assemble_dense(D, E, b):
    """Dense reference matrix and rhs for the FIRST batch member (correctness)."""
    N, n = D.shape[1], D.shape[2]
    A = np.zeros((N * n, N * n), dtype=np.float64)
    for i in range(N):
        A[i*n:(i+1)*n, i*n:(i+1)*n] = D[0, i]
        if i < N - 1:
            A[(i+1)*n:(i+2)*n, i*n:(i+1)*n] = E[0, i]
            A[i*n:(i+1)*n, (i+1)*n:(i+2)*n] = E[0, i].T
    return A, b[0].reshape(-1)


# --------------------------------------------------------------------------- #
# cuDSS lower-triangular CSR assembly
# --------------------------------------------------------------------------- #
def _lower_csr_template(N: int, n: int):
    """Row/col index structure (CSR) of the lower triangle of one block-tridiag
    matrix. Returns (indptr, indices) and, for value packing, the list of
    (block_kind, block_index, r, c) describing where each stored entry comes
    from. block_kind is 'D' (diagonal block, r >= c) or 'E' (subdiagonal block,
    all r, c)."""
    rows, cols = [], []
    src = []  # (kind, idx, r, c)
    for i in range(N):
        base_r = i * n
        # subdiagonal block E_{i-1} sits in row-block i, col-block i-1
        # but we emit per row, interleaving the off-diagonal and diagonal blocks
        for r in range(n):
            gr = base_r + r
            # off-diagonal block E_{i-1} (full n x n) to the left
            if i > 0:
                base_c = (i - 1) * n
                for c in range(n):
                    rows.append(gr); cols.append(base_c + c)
                    src.append(("E", i - 1, r, c))
            # diagonal block D_i, lower triangle (c <= r)
            base_c = i * n
            for c in range(r + 1):
                rows.append(gr); cols.append(base_c + c)
                src.append(("D", i, r, c))
    nrc = N * n
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nrc, nrc))
    M.sort_indices()
    return M, rows, cols, src


def _pack_lower_values(D, E, rows, cols, src, indptr, indices):
    """Pack per-batch values into the (B, nnz) layout matching the sorted CSR
    template produced by _lower_csr_template."""
    B = D.shape[0]
    nnz = len(rows)
    # Build values in (row, col) emission order, then reorder to sorted CSR.
    vals = np.empty((B, nnz), dtype=D.dtype)
    for j, (kind, idx, r, c) in enumerate(src):
        if kind == "D":
            vals[:, j] = D[:, idx, r, c]
        else:
            vals[:, j] = E[:, idx, r, c]
    # Reorder emission order -> sorted CSR order. csr_matrix construction with
    # duplicate-free (row, col) sorts by (row, col); reproduce that permutation.
    order = np.lexsort((np.asarray(cols), np.asarray(rows)))
    return vals[:, order]


def _find_cudss_mt_lib():
    """Auto-discover the cuDSS multithreading layer library across CUDA-version
    packages (nvidia.cu11/cu12/cu13). Returns its path or None. Replicated from
    cuPIQP's CudssSparseDirectSolver so planning uses the threaded CPU path and
    cuDSS does not warn about a missing multithreading library."""
    import importlib.util
    for cuda_version in range(13, 10, -1):
        spec = importlib.util.find_spec(f"nvidia.cu{cuda_version}")
        if spec is None:
            continue
        search_paths = spec.submodule_search_locations
        if search_paths:
            for base in search_paths:
                lib = os.path.join(base, "lib", "libcudss_mtlayer_gomp.so.0")
                if os.path.isfile(lib):
                    return lib
    return None


class CudssSpdBatched:
    """Batched SPD sparse direct solver over a CSR sparsity pattern shared across
    the batch, driven directly through nvmath-python's ``DirectSolver`` with
    cuDSS uniform batching.

    The matrix is declared symmetric positive definite (``DirectSolverMatrixType.SPD``)
    with a lower-triangle view, so cuDSS uses a Cholesky factorization and only
    the stored lower triangle. Modeled on cuPIQP's ``CudssSparseDirectSolver``
    (used here only as a reference).

    Parameters mirror a packed batched CSR: ``indptr`` and ``indices`` are the
    shared structure (cupy int arrays); ``data`` is the (B, nnz) value buffer
    cuDSS reads; ``rhs`` is (B, dim).
    """

    def __init__(self, indptr, indices, data, rhs, dtype=cp.float64):
        self._batch = int(data.shape[0])
        self._dim = int(rhs.shape[1])
        self._indptr = indptr
        self._indices = indices
        self.data = data                       # value buffer cuDSS reads
        self._rhs = rhs
        self._sol = cp.empty_like(rhs)

        template = csp.csr_matrix(
            (self.data[0], indices, indptr), shape=(self._dim, self._dim),
        )

        opts = DirectSolverOptions(
            sparse_system_type=DirectSolverMatrixType.SPD,
            sparse_system_view=DirectSolverMatrixViewType.LOWER,
            multithreading_lib=_find_cudss_mt_lib(),
        )
        self._solver = DirectSolver(
            a=template,
            b=self._rhs[0],
            options=opts,
            execution=ExecutionCUDA(),
            stream=cp.cuda.get_current_stream().ptr,
        )
        if self._batch > 1:
            ubatch = np.array([self._batch], dtype=np.int32)
            cudss_bindings.config_set(
                self._solver.config_ptr,
                cudss_bindings.ConfigParam.UBATCH_SIZE,
                ubatch.ctypes.data,
                ubatch.dtype.itemsize,
            )
        self._solver.plan_config.reordering_algorithm = DirectSolverAlgType.ALG_DEFAULT
        self._solver.plan_config.use_superpanels = 1   # TODO: consider to enable superpanel or not
        self._solver.solution_config.ir_num_steps = 0

        # Raw cuDSS handles for allocation-free factor/solve via execute().
        self._handle = self._solver.handle
        self._config = self._solver.config_ptr
        self._data_ptr = self._solver.data_ptr
        self._a = self._solver.a_ptr
        self._x = self._solver.x_ptr
        self._b = self._solver.b_ptr

        # Uniform batching advances within these packed parent buffers; bind the
        # packed value / rhs / solution buffers explicitly.
        cudss_bindings.matrix_set_csr_pointers(
            self._a, indptr.data.ptr, 0, indices.data.ptr, self.data.data.ptr,
        )
        cudss_bindings.matrix_set_values(self._b, self._rhs.data.ptr)
        cudss_bindings.matrix_set_values(self._x, self._sol.data.ptr)

    @nvtx.annotate("CudssSpdBatched::plan")
    def plan(self, stream):
        self._solver.plan(stream=stream)

    @nvtx.annotate("CudssSpdBatched::factor")
    def factor(self, stream):
        cudss_bindings.set_stream(self._handle, stream)
        cudss_bindings.execute(
            self._handle, cudss_bindings.Phase.FACTORIZATION,
            self._config, self._data_ptr, self._a, self._x, self._b,
        )

    @nvtx.annotate("CudssSpdBatched::solve")
    def solve(self, stream):
        cudss_bindings.set_stream(self._handle, stream)
        cudss_bindings.execute(
            self._handle, cudss_bindings.Phase.SOLVE,
            self._config, self._data_ptr, self._a, self._x, self._b,
        )

    def free(self):
        """Release the underlying cuDSS solver's GPU memory.

        cuDSS holds its factorization buffers internally; dropping the Python
        reference and running the garbage collector does not reclaim them.
        DirectSolver.free() returns that memory to the device, which is
        essential when sweeping large batch sizes back to back.
        """
        if self._solver is not None:
            self._solver.free()
            self._solver = None

    @property
    def rhs(self):
        return self._rhs

    @property
    def sol(self):
        return self._sol


def build_cudss_solver(D, E, b, cp_dtype):
    """Build a CudssSpdBatched over the batched lower-triangular CSR, plus
    pristine device copies of its values and rhs for per-iteration refresh."""
    N, n = D.shape[1], D.shape[2]
    M_template, rows, cols, src = _lower_csr_template(N, n)
    vals_packed = _pack_lower_values(D, E, rows, cols, src,
                                     M_template.indptr, M_template.indices)

    indptr = cp.asarray(M_template.indptr)
    indices = cp.asarray(M_template.indices)
    data0 = cp.asarray(vals_packed, dtype=cp_dtype)        # pristine (B, nnz)
    data = data0.copy()                                    # buffer cuDSS reads

    b0 = cp.asarray(b.reshape(D.shape[0], N * n), dtype=cp_dtype)  # pristine rhs

    solver = CudssSpdBatched(indptr, indices, data, b0.copy(), dtype=cp_dtype)
    return solver, solver.data, data0, b0


# --------------------------------------------------------------------------- #
# socu setup
# --------------------------------------------------------------------------- #
def build_socu_solver(D, E, b, wp_dtype):
    """Build socu warp arrays + separate factorization and triangular-solve
    launches, plus pristine copies for per-iteration refresh (socu factorizes
    in place; the triangular solve reads the factor and overwrites x).

    ``E`` (host input) holds the subdiagonal blocks. The Warp off-diagonal
    storage buffer is named ``E_work`` to avoid shadowing that input.
    """
    B, N, n = D.shape[0], D.shape[1], D.shape[2]
    nE = calculate_off_diag_storage_len(N)
    L_np = np.ascontiguousarray(D)
    E_np = np.zeros((B, nE, n, n), dtype=D.dtype)
    E_np[:, : N - 1] = E
    x_np = np.ascontiguousarray(b.reshape(B, N, n, 1))

    L = wp.from_numpy(L_np, dtype=wp_dtype, device="cuda")
    E_work = wp.from_numpy(E_np, dtype=wp_dtype, device="cuda")
    x = wp.from_numpy(x_np, dtype=wp_dtype, device="cuda")

    L0 = wp.clone(L)
    E0 = wp.clone(E_work)
    x0 = wp.clone(x)

    launch_factor = create_cholesky_factor_launch(
        L, E_work, device="cuda", dtype=wp_dtype, use_cuda_graph=True,
    )
    launch_solve = create_cholesky_solve_launch(
        L, E_work, x, device="cuda", dtype=wp_dtype, use_cuda_graph=True,
    )
    return launch_factor, launch_solve, (L, E_work, x), (L0, E0, x0)


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
def _sync_warp():
    """Synchronize the Warp device (socu path).

    cuDSS timing synchronizes its CuPy stream directly via ``stream.synchronize``.
    """
    wp.synchronize()


def _time_prepared_call(prepare, work, sync, n_inner, n_outer):
    """Time ``work()`` only, excluding ``prepare()`` from the measurement.

    ``prepare()`` runs before each timed call and is not measured. It is
    required for destructive operations such as in-place factorization and the
    triangular solve, which mutate their input / factor / rhs buffers: the
    buffer must be restored to a pristine state before each call so that every
    timed call is a valid operation. ``sync()`` must synchronize only the
    backend stream used by ``work()``. Returns the median per-call time in
    milliseconds and the full list of samples.
    """
    samples = []
    for _ in range(n_outer):
        for _ in range(n_inner):
            prepare()
            sync()
            t0 = time.perf_counter()
            work()
            sync()
            t1 = time.perf_counter()
            samples.append((t1 - t0) * 1e3)
    return float(np.median(samples)), samples


def run_socu(D, E, b, A_ref, b_ref, wp_dtype, n_inner, n_outer):
    launch_factor, launch_solve, (L, E_work, x), (L0, E0, x0) = build_socu_solver(
        D, E, b, wp_dtype)

    def restore_mat():
        wp.copy(L, L0)
        wp.copy(E_work, E0)

    def restore_rhs():
        wp.copy(x, x0)

    # Correctness: one clean factor + solve, residual on first batch member.
    restore_mat()
    restore_rhs()
    launch_factor()
    launch_solve()
    _sync_warp()
    x_sol = x.numpy().reshape(D.shape[0], -1)[0]
    res = float(np.linalg.norm(A_ref @ x_sol - b_ref) / max(np.linalg.norm(b_ref), 1e-30))

    # Time factorization only. restore_mat() refreshes the (unfactored) matrix
    # before each timed call and is excluded from the measurement; the timed
    # launch_factor() factorizes L, E_work in place.
    for _ in range(3):
        restore_mat()
        launch_factor()
    _sync_warp()
    with nvtx.annotate(f"socu::B={D.shape[0]}::factor", color="green"):
        t_factor, _ = _time_prepared_call(
            prepare=restore_mat, work=launch_factor, sync=_sync_warp,
            n_inner=n_inner, n_outer=n_outer,
        )

    # Time triangular solve only. Build one valid factorization first; the solve
    # reads L, E_work and overwrites x, so only the rhs is refreshed before each
    # timed call. restore_rhs() does not touch L or E_work, so the factor stays
    # valid across the whole loop.
    restore_mat()
    launch_factor()
    _sync_warp()
    for _ in range(3):
        restore_rhs()
        launch_solve()
    _sync_warp()
    with nvtx.annotate(f"socu::B={D.shape[0]}::solve", color="olive"):
        t_solve, _ = _time_prepared_call(
            prepare=restore_rhs, work=launch_solve, sync=_sync_warp,
            n_inner=n_inner, n_outer=n_outer,
        )

    del L, E_work, x, L0, E0, x0, launch_factor, launch_solve
    return t_factor, t_solve, res


def run_cudss(D, E, b, A_ref, b_ref, cp_dtype, n_inner, n_outer):
    solver, data_buf, data0, b0 = build_cudss_solver(D, E, b, cp_dtype)
    stream = cp.cuda.get_current_stream()
    stream_ptr = stream.ptr

    solver.plan(stream_ptr)

    def restore_mat():
        data_buf[:] = data0

    def restore_rhs():
        solver.rhs[:] = b0

    try:
        # Correctness on first batch member.
        restore_mat()
        restore_rhs()
        solver.factor(stream_ptr)
        solver.solve(stream_ptr)
        stream.synchronize()
        x_sol = cp.asnumpy(solver.sol)[0]
        res = float(np.linalg.norm(A_ref @ x_sol - b_ref)
                    / max(np.linalg.norm(b_ref), 1e-30))

        # Time factorization only. restore_mat() refreshes the matrix values
        # before each timed call and is excluded; the timed factor() numerically
        # factorizes. Restoring first keeps every call an SPD factorization.
        for _ in range(3):
            restore_mat()
            solver.factor(stream_ptr)
        stream.synchronize()
        with nvtx.annotate(f"cudss::B={D.shape[0]}::factor", color="blue"):
            t_factor, _ = _time_prepared_call(
                prepare=restore_mat,
                work=lambda: solver.factor(stream_ptr),
                sync=stream.synchronize,
                n_inner=n_inner, n_outer=n_outer,
            )

        # Time triangular solve only. Build one valid factorization first; cuDSS
        # SOLVE reads the internal factor and overwrites the rhs buffer, so only
        # the rhs is refreshed before each timed call.
        restore_mat()
        solver.factor(stream_ptr)
        stream.synchronize()
        for _ in range(3):
            restore_rhs()
            solver.solve(stream_ptr)
        stream.synchronize()
        with nvtx.annotate(f"cudss::B={D.shape[0]}::solve", color="cyan"):
            t_solve, _ = _time_prepared_call(
                prepare=restore_rhs,
                work=lambda: solver.solve(stream_ptr),
                sync=stream.synchronize,
                n_inner=n_inner, n_outer=n_outer,
            )
    finally:
        # cuDSS holds its factorization buffers until explicitly freed; release
        # them every iteration so back-to-back large-batch runs do not exhaust
        # GPU memory (which would otherwise make the next solver fail to
        # allocate). Runs even if the timing above raised.
        solver.free()

    del solver, data_buf, data0, b0
    return t_factor, t_solve, res


# --------------------------------------------------------------------------- #
# Benchmark driver
# --------------------------------------------------------------------------- #
def run_benchmark(N, n, batch_sizes, dtype="f64", seed=10,
                  n_inner=20, n_outer=5, solvers=None):
    if solvers is None:
        solvers = list(SOLVER_NAMES)
    wp_dtype = _WP_DTYPE[dtype]
    np_dtype = _NP_DTYPE[dtype]
    cp_dtype = _CP_DTYPE[dtype]

    B_max = max(batch_sizes)
    print(_blue(f"Generating {B_max} systems: N={N}, n={n}, dtype={dtype} ..."))
    D_all, E_all, b_all = generate_problems(N, n, B_max, seed, np_dtype)
    A_ref, b_ref = assemble_dense(D_all, E_all, b_all)

    results = {name: {"factor_ms": [], "solve_ms": [], "total_ms": [],
                      "throughput": [], "residual": []}
               for name in solvers}

    for B in batch_sizes:
        D = np.ascontiguousarray(D_all[:B])
        E = np.ascontiguousarray(E_all[:B])
        b = np.ascontiguousarray(b_all[:B])

        line = f"  B={B:5d}: "
        for name in solvers:
            try:
                if name == "socu":
                    t_factor, t_solve, res = run_socu(
                        D, E, b, A_ref, b_ref, wp_dtype, n_inner, n_outer)
                elif name == "cudss":
                    t_factor, t_solve, res = run_cudss(
                        D, E, b, A_ref, b_ref, cp_dtype, n_inner, n_outer)
                else:
                    raise ValueError(f"unknown solver {name}")
                t_total = t_factor + t_solve
                tp = B / (t_total * 1e-3)
                results[name]["factor_ms"].append(t_factor)
                results[name]["solve_ms"].append(t_solve)
                results[name]["total_ms"].append(t_total)
                results[name]["throughput"].append(tp)
                results[name]["residual"].append(res)
                line += (f"{name}: fac={t_factor:7.3f} sol={t_solve:7.3f} "
                         f"tot={t_total:7.3f}ms (res={res:.1e})  ")
            except Exception as e:
                for key in ("factor_ms", "solve_ms", "total_ms", "throughput",
                            "residual"):
                    results[name][key].append(float("nan"))
                line += f"{name}=FAILED({type(e).__name__})  "
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        print(line)

    return results


def save_json(results, batch_sizes, params, path: Path):
    payload = {
        "params": params,
        "batch_sizes": list(batch_sizes),
        "solvers": list(results.keys()),
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(_blue(f"Saved results to {path}"))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, required=True, help="horizon (number of blocks)")
    p.add_argument("--n", dest="n", type=int, required=True, help="block size")
    p.add_argument("--batch-sizes", type=int, nargs="+", required=True)
    p.add_argument("--dtype", choices=["f64", "f32"], default="f64")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--n-inner", type=int, default=20,
                   help="solves per timing measurement")
    p.add_argument("--n-outer", type=int, default=5,
                   help="timing measurements (median is reported)")
    p.add_argument("--solvers", nargs="+", default=list(SOLVER_NAMES),
                   choices=SOLVER_NAMES)
    p.add_argument("--save", type=Path, default=None)
    args = p.parse_args()

    wp.init()

    results = run_benchmark(
        N=args.N, n=args.n, batch_sizes=args.batch_sizes, dtype=args.dtype,
        seed=args.seed, n_inner=args.n_inner, n_outer=args.n_outer,
        solvers=args.solvers,
    )

    params = {
        "N": args.N, "n": args.n, "dtype": args.dtype, "seed": args.seed,
        "n_inner": args.n_inner, "n_outer": args.n_outer,
    }
    if args.save is not None:
        save_json(results, args.batch_sizes, params, args.save)


if __name__ == "__main__":
    main()
