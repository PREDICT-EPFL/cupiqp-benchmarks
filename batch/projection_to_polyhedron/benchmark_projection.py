"""
Run the batched Euclidean polytope-projection benchmark from a saved sparse
dataset and write JSON.

Each batch element is a different polytope that shares one structural sparsity
pattern with the rest of the batch (see ``generate_projection_dataset.py``). The
projection QP for element i is

    min  0.5 ||x_i - q_i||^2   s.t.  G_i x_i <= h_u_i

i.e. a strictly-convex batched QP with P = I, c = -q, G the (shared-pattern)
constraint matrix, h_u = b, and NO equality or box constraints.

Data flow (the point of the sparse-dataset redesign):

    generate_projection_dataset.py  ->  <dataset>.npz   (canonical sparse source)
    benchmark_projection.py --data-file <dataset>.npz
        -> load the whole pool of problems
        -> at each batch size B, split the pool into pool//B chunks of B
        -> set up the solver once, reuse it per chunk (cuPIQP value-update, or
           a re-setup for solvers without a fast path); time only the solve and
           average over chunks
        -> sparse solvers (cupiqp-sparse, piqp-sparse) receive SparseBatchedQPDataHost
        -> every other solver receives SparseBatchedQPDataHost.to_dense()
        -> quality is measured over the WHOLE pool: the independent KKT check
           (batch/kkt_residuals.py) plus the sparse projection feasibility check,
           both summed across chunks

Solvers run in-process (no subprocess wrapping) so
``nsys profile python3 benchmark_projection.py ...`` captures the NVTX ranges.
Outer loop is batch size, inner is solver; every batch size covers the same
pool, so cross-B comparisons share the same problem family.

This script only runs the benchmark and writes JSON. Run ``plot_results_barplot.py`` on
the resulting JSON to produce the figures.
"""

import os
# Set before JAX/XLA is imported (qpax pulls them in). PREALLOCATE=false stops
# JAX from grabbing ~75% of the GPU up front, which otherwise starves the later
# cuClarabel/cuDSS factorization and segfaults on the larger configs.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import gc
import json
import sys
import traceback
from pathlib import Path

_repo_root = str(Path(__file__).resolve().parent.parent.parent)
_batched_dir = str(Path(__file__).resolve().parent.parent)  # batch/
sys.path.insert(0, _repo_root)
sys.path.insert(0, _batched_dir)

import numpy as np
import scipy.sparse as sp
import cupy as cp
import nvtx

from batched_solver_interface import (
    CupiqpDenseBatchedSolver,
    CupiqpSparseBatchedSolver,
    CupiqpSparseStackedBatchedSolver,
    QpaxBatchedSolver,
    MoreauBatchedSolver,
    MoreauCudssBatchedSolver,
    MoreauQdldlBatchedSolver,
    MoreauStackedBatchedSolver,
    CuClarabelBatchedSolver,
    QocoGpuBatchedSolver,
    PiqpDenseCpuSingleSolver,
    PiqpSparseCpuSingleSolver,
    SOLVER_COLORS,
)
from typedef import SparseBatchedQPDataHost, UniformBatchedCsrMatrixHost


def _nvtx_color(solver_name: str) -> str:
    return SOLVER_COLORS.get(solver_name,
                             SOLVER_COLORS.get(solver_name.split("-")[0], "gray"))


_SOLVER_CLASSES = {
    "cupiqp-dense":          CupiqpDenseBatchedSolver,
    "cupiqp-sparse":         CupiqpSparseBatchedSolver,
    "cupiqp-sparse-stacked": CupiqpSparseStackedBatchedSolver,
    "qpax":                  QpaxBatchedSolver,
    "moreau":          MoreauBatchedSolver,
    "moreau-cudss":    MoreauCudssBatchedSolver,
    "moreau-qdldl":    MoreauQdldlBatchedSolver,
    "moreau-stacked":  MoreauStackedBatchedSolver,
    "cuclarabel":            CuClarabelBatchedSolver,
    "qoco-gpu":              QocoGpuBatchedSolver,
    "piqp-dense":            PiqpDenseCpuSingleSolver,
    "piqp-sparse":           PiqpSparseCpuSingleSolver,
}

# Default solver set. qoco-gpu, moreau, and moreau-stacked are
# intentionally NOT here: they are built against cuDSS 0.7.x, but this env
# pins cuDSS 0.8 (required by cuPIQP via nvmath). Loading qoco on 0.8 aborts
# the whole process with an uncatchable cuDSS error; moreau fails at setup
# ("cudssConfigSet UBATCH_INDEX ... status 3") because 0.8 dropped that config
# enum. They therefore run in a SEPARATE conda env ("qoco") that has cuDSS
# 0.7; invoke them explicitly there with
# --solvers qoco-gpu moreau moreau-stacked. They stay registered
# in _SOLVER_CLASSES above so that explicit invocation still works.
SOLVER_NAMES = [
    "cupiqp-dense",
    "cupiqp-sparse",
    "cupiqp-sparse-stacked",
    "qpax",
    "piqp-dense",
    "piqp-sparse",
    "cuclarabel",
]

# Solvers that consume the sparse data directly. Every other solver receives a
# dense view (``SparseBatchedQPDataHost.to_dense()``) of the same data.
# cuclarabel and qoco-gpu normalize their input back to sparse internally
# (``_piqp_native_data``), so routing them through a dense view would waste a
# multi-GB round-trip -- they belong in the sparse set. moreau-stacked
# builds its block-diagonal mega-QP from the shared-pattern CSR blocks and
# REQUIRES sparse input.
SPARSE_SOLVERS = {"cupiqp-sparse", "cupiqp-sparse-stacked", "piqp-sparse",
                  "cuclarabel", "qoco-gpu", "moreau-stacked"}

# Width for aligning the "[solver-name]" prefix in per-run log lines.
_NAME_WIDTH = max(len(s) for s in _SOLVER_CLASSES)



# Verification tolerance = this factor times the solver's absolute tolerance.
# IPM convergence is in the KKT residual, not the constraint residual, so the
# post-solve checks are judged a bit looser than the solver.
_VERIFY_TOL_FACTOR = 20.0

# The independent, solver-agnostic KKT check (batch/kkt_residuals.py) scores
# solution quality over the whole problem pool: a solution counts as optimal
# iff its primal, dual, and duality-gap relative residuals are all at or below
# the acceptance threshold. The complementarity residual is still computed and
# reported (kkt_compl_max) but is EXCLUDED from the pass/fail verdict -- its
# product normalization is too strict on degenerate / ill-conditioned active
# sets. A primal-only result (a solver that returns no duals) is checked on
# primal feasibility alone. The threshold is the solver tolerance itself
# (``tol``, from --tol), so every solver is held to the accuracy that was
# actually requested rather than a looser fixed bar. Besides the joint
# verdict (n_optimal), the JSON also records how many problems satisfy each
# criterion INDIVIDUALLY (n_primal_ok / n_dual_ok / n_gap_ok, per batch size
# and per chunk; -1 = criterion unavailable), so a failing solver can be
# attributed to feasibility vs stationarity vs gap.

_USE_COLOR = sys.stdout.isatty()
_BLUE = "\033[94m" if _USE_COLOR else ""
_RESET = "\033[0m" if _USE_COLOR else ""


def _blue(s: str) -> str:
    return f"{_BLUE}{s}{_RESET}"


# ----------------------------------------------------------------------
# Dataset loading (sparse canonical source of truth).
# ----------------------------------------------------------------------

def load_dataset(path: Path) -> dict:
    """Load a sparse projection dataset produced by generate_projection_dataset.

    Rebuilds the shared CSR patterns once and keeps the per-batch value blocks
    and vectors; slicing to a batch size is a cheap view (``[:B]``).
    """
    with np.load(path) as z:
        P_pattern = sp.csr_matrix(
            (np.zeros(z["P_indices"].shape[0]), z["P_indices"], z["P_indptr"]),
            shape=tuple(int(v) for v in z["P_shape"]))
        G_pattern = sp.csr_matrix(
            (np.zeros(z["G_indices"].shape[0]), z["G_indices"], z["G_indptr"]),
            shape=tuple(int(v) for v in z["G_shape"]))
        meta_keys = ("n", "n_inequalities", "B_max", "seed", "density",
                     "condition_number", "redundancy_frac", "n_dup_effective",
                     "tol", "structural_density", "actual_value_density", "G_nnz")
        meta = {k: z[k].item() for k in meta_keys if k in z.files}
        return {
            "P_pattern": P_pattern, "G_pattern": G_pattern,
            "P_values": z["P_values"], "G_values": z["G_values"],
            "c": z["c"], "h_u": z["h_u"], "qs": z["qs"],
            "inside_mask": z["inside_mask"], "meta": meta,
        }


def _slice_sparse(ds: dict, start: int, stop: int) -> SparseBatchedQPDataHost:
    """Build a ``SparseBatchedQPDataHost`` for problems ``[start, stop)``.

    All problems share the one stored CSR pattern; only the per-problem value
    rows and the dense ``c`` / ``h_u`` are sliced. No box or equality blocks.
    """
    return SparseBatchedQPDataHost(
        P=UniformBatchedCsrMatrixHost(ds["P_pattern"], ds["P_values"][start:stop]),
        c=ds["c"][start:stop],
        G=UniformBatchedCsrMatrixHost(ds["G_pattern"], ds["G_values"][start:stop]),
        h_u=ds["h_u"][start:stop],
        h_l=None, A=None, b=None, x_l=None, x_u=None,
    )


def build_sparse_data(ds: dict, B: int):
    """Slice the leading ``B`` problems into a ``SparseBatchedQPDataHost``.

    Returns ``(data, qs, inside)`` where ``data`` is the sparse QP for the
    leading ``B`` problems, ``qs`` the query points ``(B, n)``, and ``inside``
    the boolean inside-polytope mask ``(B,)``.
    """
    B_max = ds["G_values"].shape[0]
    if B > B_max:
        raise ValueError(f"B={B} exceeds dataset B_max={B_max}; regenerate the "
                         f"dataset with a larger --B-max.")
    return _slice_sparse(ds, 0, B), ds["qs"][:B], ds["inside_mask"][:B]


# ----------------------------------------------------------------------
# Correctness check (uses the same sparse G; no dense A materialized).
# ----------------------------------------------------------------------

def _verify_projection(G, b, qs, x, q_inside, tol: float):
    """Per-batch correctness check against the shared-pattern sparse ``G``.

    1. Each x[i] must satisfy its polytope, judged relative to that polytope's
       data scale: max(G[i] x[i] - b[i])_+ <= tol * max(||G[i]||_F, ||b[i]||_inf).
    2. If q[i] is already inside polytope_i, then x[i] must equal q[i].

    ``G`` is a ``UniformBatchedCsrMatrixHost`` (batched matvec via ``@``); its
    per-batch Frobenius norm is read directly from the stored values, so no
    dense ``(B, m, n)`` array is ever built.
    """
    B = qs.shape[0]

    products = G @ x                                        # (B, m) batched matvec
    a_scale = np.linalg.norm(G.values, axis=1)              # (B,) Frobenius per member
    b_scale = np.linalg.norm(b, ord=np.inf, axis=1)         # (B,) max-abs per member
    scale = np.maximum(a_scale, b_scale)                    # (B,)

    viol = np.maximum(products - b, 0.0)                    # (B, m)
    max_viol_per_batch = viol.max(axis=1)                   # (B,)
    n_x_not_in_poly = int((max_viol_per_batch >= tol * scale).sum())

    relative_diffs = np.linalg.norm(x - qs, axis=1, ord=np.inf) / scale  # (B,)
    if q_inside.any():
        max_proj_err_inside_q = float(relative_diffs[q_inside].max())
        n_correct_inside_q = int((relative_diffs[q_inside] < tol).sum())
    else:
        max_proj_err_inside_q = 0.0
        n_correct_inside_q = 0

    return {
        "n_x_not_in_polytope": n_x_not_in_poly,
        "B": B,
        "n_q_inside_truth": int(q_inside.sum()),
        "n_correct_inside_q": n_correct_inside_q,
        "max_constraint_violation": float(max_viol_per_batch.max()),
        "max_proj_err_for_inside_q": max_proj_err_inside_q,
        "mean_proj_distance": float(relative_diffs.mean()),
    }


# ----------------------------------------------------------------------
# Single in-process solver run (NVTX-visible).
# ----------------------------------------------------------------------

def _run_one(solver_name: str, B: int, ds: dict, pool: int,
             tol: float, tol_rel: float, max_iter: int, n_repeats: int,
             piqp_workers: int = None):
    """Run one solver at one batch size over the WHOLE problem pool.

    The ``pool`` problems in the dataset are split into ``pool // B`` chunks of
    exactly ``B``. The solver is set up once and each later chunk reuses that
    setup (a value-only update for cuPIQP, a re-setup for solvers without a
    fast path). The per-chunk update and solve are timed separately and each
    averaged over chunks (``setup_time_ms`` once, ``update_time_ms`` and
    ``solve_time_ms`` as means, ``chunk_total_ms = update + solve`` for the
    streaming cost of one chunk). Solution quality -- the independent KKT check
    plus the projection feasibility check -- is accumulated over every chunk,
    so the reported failure counts span all ``pool // B * B`` problems, not
    just the first B.

    Sparse solvers get the ``SparseBatchedQPDataHost`` chunk directly; every
    other solver gets a dense view of the same chunk. Verification always uses
    the sparse ``G``.
    """
    cls = _SOLVER_CLASSES[solver_name]
    color = _nvtx_color(solver_name)
    is_sparse = solver_name in SPARSE_SOLVERS

    try:
        n_chunks = pool // B
        if n_chunks < 1:
            raise ValueError(f"B={B} exceeds pool size {pool}")
        used = n_chunks * B
        n_inequalities = int(ds["G_pattern"].shape[0])

        # Stream chunks: build one B-sized slice on demand (dense view only for
        # the non-sparse solvers) so the whole pool is never materialized.
        def _chunk_fn(idx):
            sd = _slice_sparse(ds, idx * B, (idx + 1) * B)
            return sd if is_sparse else sd.to_dense()

        # Per-chunk hook: run the sparse projection feasibility check on this
        # chunk's slice and return integer tallies that benchmark_chunks sums
        # across the whole pool. Reslices the (lightweight) sparse view so no
        # dense G is built even when the solver ran on dense data.
        def _hook(chunk_data, result, idx):
            s = idx * B
            sd = _slice_sparse(ds, s, s + B)
            v = _verify_projection(sd.G, sd.h_u, ds["qs"][s:s + B], result.x,
                                   ds["inside_mask"][s:s + B],
                                   tol=_VERIFY_TOL_FACTOR * tol)
            return {
                "n_x_not_in_polytope": v["n_x_not_in_polytope"],
                "n_q_inside_truth": v["n_q_inside_truth"],
                "n_correct_inside_q": v["n_correct_inside_q"],
            }

        kwargs = dict(tol_abs=tol, tol_rel=tol_rel, max_iter=max_iter)
        if solver_name in ("piqp-sparse", "piqp-dense"):
            kwargs["num_workers"] = piqp_workers
        solver = cls(**kwargs)
        with nvtx.annotate(f"{solver_name}::B={B}::pool", color=color):
            r, extra = solver.benchmark_chunks(
                n_chunks, _chunk_fn, n_repeats=n_repeats,
                kkt_tol=tol, per_chunk_hook=_hook)

        n_bad = int(extra.get("n_x_not_in_polytope", 0))
        n_q_inside = int(extra.get("n_q_inside_truth", 0))
        chunk_total_ms = float(r.solve_time_ms) + float(r.update_time_ms)
        rec = {
            "ok": True,
            "setup_time_ms": float(r.setup_time_ms),
            "update_time_ms": float(r.update_time_ms),
            "solve_time_ms": float(r.solve_time_ms),
            "chunk_total_ms": chunk_total_ms,
            "solve_times_all": [float(t) for t in r.solve_times_all],
            "n_optimal": int(r.n_optimal),
            "n_terminated": int(r.n_terminated),
            "total": int(r.total),
            "n_iter_max": int(r.n_iter_max),
            "n_iter_per_qp": ([int(v) for v in r.n_iter_per_qp]
                              if r.n_iter_per_qp is not None else None),
            "n_inequalities": n_inequalities,
            "n_chunks": n_chunks,
            "B": int(used),
            "n_x_not_in_polytope": n_bad,
            "n_q_inside_truth": n_q_inside,
            "n_correct_inside_q": int(extra.get("n_correct_inside_q", 0)),
            "n_primal_ok": int(extra.get("n_primal_ok", -1)),
            "n_dual_ok": int(extra.get("n_dual_ok", -1)),
            "n_gap_ok": int(extra.get("n_gap_ok", -1)),
            "chunk_stats": r.chunk_stats,
        }
        bw = max(len(str(used)), 3)
        iter_str = f"{r.n_iter_max:>3d}" if r.n_iter_max >= 0 else f"{'-':>3s}"
        term_str = (f"{r.n_terminated:>{bw}d}" if r.n_terminated >= 0
                    else f"{'-':>{bw}s}")
        print(f"  [{solver_name:<{_NAME_WIDTH}s}] B={B:<5d} x{n_chunks:<4d}chunks: "
              f"setup={r.setup_time_ms:8.1f}ms "
              f"update/chunk={r.update_time_ms:7.2f}ms "
              f"solve/chunk={r.solve_time_ms:7.2f}ms "
              f"iter={iter_str} "
              f"kkt_ok={r.n_optimal:>{bw}d}/{r.total:<{bw}d} "
              f"(p/d/g_ok={rec['n_primal_ok']}/{rec['n_dual_ok']}"
              f"/{rec['n_gap_ok']}) "
              f"terminated={term_str}/{r.total:<{bw}d} "
              f"x_not_in_poly={n_bad:>{bw}d}/{used:<{bw}d} "
              f"q_in/out={n_q_inside:>{bw}d}/{used - n_q_inside:<{bw}d}",
              flush=True)
        return rec
    except Exception as e:
        print(f"  [{solver_name:<{_NAME_WIDTH}s}] B={B} skipped: {type(e).__name__}: {e}",
              flush=True)
        traceback.print_exc()
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()


# ----------------------------------------------------------------------
# Orchestrator (in-process; outer = problem size, inner = solver).
# ----------------------------------------------------------------------

def _print_table(batch_sizes, per_solver_results):
    _COL_WIDTH = 10 + 2 + 10 + 2 + 5 + 2 + 13
    _SEP = " | "
    solver_names = list(per_solver_results.keys())
    col = f"{'setup':>10s}  {'solve':>10s}  {'iter':>5s}  {'x not in poly':>13s}"
    name_hdr = _SEP.join(f"{name:^{_COL_WIDTH}s}" for name in solver_names)
    sub_hdr = f"{'B':>6s}" + _SEP + _SEP.join([col] * len(solver_names))
    print()
    print(f"{'':>6s}" + _SEP + name_hdr)
    print(sub_hdr)
    print("-" * len(sub_hdr))

    for B in batch_sizes:
        cells = []
        for name in solver_names:
            rec = per_solver_results[name].get(str(B))
            if rec is None or not rec.get("ok", False):
                cells.append(f"{'N/A':>10s}  {'N/A':>10s}  {'N/A':>5s}  {'N/A':>13s}")
            else:
                n_bad = rec.get("n_x_not_in_polytope", -1)
                ntot = rec.get("B", B)
                if rec["n_iter_max"] >= 0:
                    n_iter = f"{rec['n_iter_max']:5d}"
                else:
                    n_iter = f"{'-':>5s}"
                cells.append(
                    f"{rec['setup_time_ms']:10.2f}  {rec['solve_time_ms']:10.2f}  "
                    f"{n_iter}  {n_bad:6d}/{ntot:<6d}")
        print(f"{B:6d}" + _SEP + _SEP.join(cells), flush=True)


def _aggregate(per_solver_raw, solvers, batch_sizes):
    """Aggregate the raw per-(solver, B) records into the JSON results schema.

    Handles batch sizes that have not run yet (or a solver that failed) by
    filling NaN / sentinel entries, so it can be called incrementally after each
    batch size to persist partial results.
    """
    results = {}
    for name in solvers:
        agg = dict(solve_median=[], solve_stderr=[],
                   throughput=[], throughput_stderr=[],
                   update_mean=[], chunk_total_mean=[], throughput_total=[],
                   n_optimal=[], n_terminated=[], total=[], x_not_in_poly_frac=[],
                   n_primal_ok=[], n_dual_ok=[], n_gap_ok=[],
                   n_iter_max=[], n_iter_per_qp=[], chunk_stats=[])
        for B in batch_sizes:
            rec = per_solver_raw[name].get(str(B))
            if rec is None or not rec.get("ok", False):
                for k in ("solve_median", "solve_stderr",
                          "throughput", "throughput_stderr",
                          "update_mean", "chunk_total_mean", "throughput_total"):
                    agg[k].append(float("nan"))
                agg["n_optimal"].append(0)
                agg["n_terminated"].append(0)
                agg["total"].append(B)
                agg["x_not_in_poly_frac"].append(0.0)
                agg["n_primal_ok"].append(-1)
                agg["n_dual_ok"].append(-1)
                agg["n_gap_ok"].append(-1)
                agg["n_iter_max"].append(-1)
                agg["n_iter_per_qp"].append(None)
                agg["chunk_stats"].append(None)
                continue
            # ``solve_times_all`` holds the per-chunk solve samples (each a
            # size-B solve over a distinct slice of the pool), so the mean over
            # chunks is the average solve time at this batch size and B / mean
            # is the average solve-only throughput. The "solve_median" /
            # "throughput" keys are kept for the plotters but carry the MEAN.
            # The solver-agnostic solve kernel comparison uses these solve-only
            # figures; update_data cost (wrapper host->device conversion, plus
            # a full re-setup for solvers without a fast path) is reported
            # alongside as update_mean / chunk_total_mean, with throughput_total
            # = B / (solve + update) for a streaming-cost view. update and solve
            # are kept separate rather than merged.
            times = np.array(rec["solve_times_all"])
            solve_mean = float(np.mean(times))
            update_mean = float(rec.get("update_time_ms", 0.0))
            chunk_total = float(rec.get("chunk_total_ms", solve_mean + update_mean))
            agg["solve_median"].append(solve_mean)
            agg["solve_stderr"].append(float(np.std(times) / np.sqrt(len(times))))
            agg["throughput"].append(B / (solve_mean / 1000.0) if solve_mean > 0 else float("nan"))
            throughputs = B / (times / 1000.0)
            agg["throughput_stderr"].append(float(np.std(throughputs) / np.sqrt(len(throughputs))))
            agg["update_mean"].append(update_mean)
            agg["chunk_total_mean"].append(chunk_total)
            agg["throughput_total"].append(B / (chunk_total / 1000.0) if chunk_total > 0 else float("nan"))
            agg["n_optimal"].append(rec["n_optimal"])
            agg["n_terminated"].append(rec["n_terminated"])
            agg["total"].append(rec["total"])
            n_bad = rec.get("n_x_not_in_polytope", 0)
            ntot = rec.get("B", B)
            agg["x_not_in_poly_frac"].append(n_bad / ntot if ntot > 0 else 0.0)
            agg["n_primal_ok"].append(int(rec.get("n_primal_ok", -1)))
            agg["n_dual_ok"].append(int(rec.get("n_dual_ok", -1)))
            agg["n_gap_ok"].append(int(rec.get("n_gap_ok", -1)))
            agg["n_iter_max"].append(int(rec.get("n_iter_max", -1)))
            agg["n_iter_per_qp"].append(rec.get("n_iter_per_qp"))
            agg["chunk_stats"].append(rec.get("chunk_stats"))
        results[name] = agg
    return results


def run_benchmark(data_file, batch_sizes=None, tol=1e-6, tol_rel=None,
                  max_iter=100, n_repeats=10, solvers=None, piqp_workers=None,
                  save_path=None):
    if solvers is None:
        solvers = list(SOLVER_NAMES)

    # Relative stopping tolerance for the solvers that expose one (cuPIQP,
    # cuClarabel, qoco, PIQP). Default: match the absolute tolerance, so that a
    # single --tol sets both and every solver is asked for the same accuracy
    # (a fair speed comparison). Pass --tol-rel to decouple them.
    if tol_rel is None:
        tol_rel = tol

    ds = load_dataset(Path(data_file))
    meta = ds["meta"]
    n = meta["n"]
    n_inequalities = meta["n_inequalities"]
    B_max_data = ds["G_values"].shape[0]
    if batch_sizes is None:
        batch_sizes = [16, 32, 64, 128, 256, 512]
    B_max = max(batch_sizes)

    # The whole dataset is the problem pool. At each batch size B we solve the
    # pool as pool // B chunks of exactly B, so every batch size covers the same
    # workload and quality is measured over all pool problems.
    pool = B_max_data

    params = dict(n=n, n_inequalities=n_inequalities, B_max=B_max, pool=pool,
                  seed=meta.get("seed", -1), tol=tol, tol_rel=tol_rel,
                  max_iter=max_iter, kkt_tol=tol,
                  condition_number=meta.get("condition_number", 1.0),
                  redundancy_frac=meta.get("redundancy_frac", 0.0),
                  n_dup_effective=meta.get("n_dup_effective", 0),
                  density=meta.get("density", 1.0),
                  actual_value_density=meta.get("actual_value_density", float("nan")),
                  structural_density=meta.get("structural_density", float("nan")),
                  G_nnz=meta.get("G_nnz", -1),
                  data_file=str(data_file),
                  piqp_workers=piqp_workers)

    print(_blue(f"Polytope projection from dataset: n={n}, "
                f"n_inequalities={n_inequalities}, pool={pool} problems, "
                f"sweep B_max={B_max}, seed={meta.get('seed', -1)}"))
    print(_blue("  each batch size B solves the whole pool as pool//B chunks of B; "
                "timing is averaged over chunks, quality summed over the pool"))
    print(_blue("  min 0.5 ||x_i - q_i||^2  s.t.  G_i x_i <= b_i  "
                "(one shared-pattern polytope per batch, no box)"))
    print(_blue(f"  G value nnz fraction        = {meta.get('actual_value_density', float('nan')):.4g}"))
    print(_blue(f"  G shared CSR structural frac = {meta.get('structural_density', float('nan')):.4g}"))
    print(_blue(f"  G nnz = {int(meta.get('G_nnz', -1))} / {n_inequalities * n}  (P nnz = {n})"))
    print(_blue(f"  condition_number={meta.get('condition_number', 1.0):g}, "
                f"redundancy_frac={meta.get('redundancy_frac', 0.0):g} "
                f"(=> {int(meta.get('n_dup_effective', 0))}/{n_inequalities} near-parallel rows)"))
    print(_blue(f"  dataset file = {data_file}"))
    print(_blue(f"  tol_abs={tol}, tol_rel={tol_rel}, kkt_tol={tol}, "
                f"max_iter={max_iter}, n_repeats={n_repeats}\n"))

    per_solver_raw = {name: {} for name in solvers}
    for B in batch_sizes:
        if B > pool:
            print(f"\n[skip] B={B} exceeds pool size {pool}; regenerate the "
                  f"dataset with a larger --B-max.", flush=True)
            continue
        n_chunks = pool // B
        dropped = pool - n_chunks * B
        print(f"\n{'#'*60}")
        print(f"#  Batch size B = {B}  ->  {n_chunks} chunk(s), "
              f"{n_chunks * B}/{pool} pool problems"
              + (f" ({dropped} dropped: B does not divide pool)" if dropped else ""))
        print(f"{'#'*60}")
        with nvtx.annotate(f"sweep::B={B}", color="gray"):
            for name in solvers:
                per_solver_raw[name][str(B)] = _run_one(
                    name, B, ds, pool, tol, tol_rel, max_iter, n_repeats,
                    piqp_workers=piqp_workers)
        # Persist after each batch size so a later hard crash (e.g. a solver
        # segfault) still leaves a valid JSON with the batch sizes completed so far.
        if save_path is not None:
            save_json(_aggregate(per_solver_raw, solvers, batch_sizes),
                      batch_sizes, params, Path(save_path))

    _print_table(batch_sizes, per_solver_raw)

    results = _aggregate(per_solver_raw, solvers, batch_sizes)
    return results, batch_sizes, params


# ----------------------------------------------------------------------
# Persistence.
# ----------------------------------------------------------------------

def save_json(results, batch_sizes, params, path: Path):
    payload = {
        "params": params,
        "batch_sizes": list(batch_sizes),
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(f"Results saved to {path}")


# ----------------------------------------------------------------------
# CLI.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    default_json = here / "results" / "benchmark_projection.json"

    p = argparse.ArgumentParser(
        description="Run the polytope-projection benchmark from a saved sparse "
                    "dataset and save JSON. Generate datasets with "
                    "generate_projection_dataset.py; plot with plot_results_barplot.py.",
    )
    p.add_argument("--data-file", dest="data_file", type=Path, required=True,
                   help="Sparse dataset .npz produced by generate_projection_dataset.py.")
    p.add_argument("--save", type=Path, default=default_json,
                   help=f"Save results to this JSON file (default: {default_json}).")
    p.add_argument("--tol", type=float, default=1e-6,
                   help="Absolute stopping tolerance (eps_abs) and the KKT "
                        "acceptance threshold.")
    p.add_argument("--tol-rel", dest="tol_rel", type=float, default=None,
                   help="Relative stopping tolerance for solvers that expose "
                        "one (cuPIQP, cuClarabel, qoco, PIQP). Default: same as "
                        "--tol. Solvers with a single tolerance (qpax, qpth) "
                        "ignore it.")
    p.add_argument("--batch-sizes", dest="batch_sizes", type=int, nargs="+", default=None)
    p.add_argument("--max-iter", dest="max_iter", type=int, default=100)
    p.add_argument("--n-repeats", dest="n_repeats", type=int, default=10)
    p.add_argument("--solvers", nargs="+", default=None,
                   help=f"Subset of solvers to run (default: all of {SOLVER_NAMES}).")
    p.add_argument("--piqp-workers", dest="piqp_workers", type=int, default=None,
                   help="Worker count for the piqp CPU solvers (ignored by the "
                        "in-process single-core variants and every GPU solver).")
    args = p.parse_args()

    results, batch_sizes, params = run_benchmark(
        data_file=args.data_file, batch_sizes=args.batch_sizes, tol=args.tol,
        tol_rel=args.tol_rel, max_iter=args.max_iter, n_repeats=args.n_repeats,
        solvers=args.solvers, piqp_workers=args.piqp_workers, save_path=args.save,
    )
    save_json(results, batch_sizes, params, args.save)
    print(f"To plot: python plot_results_barplot.py {args.save}")
