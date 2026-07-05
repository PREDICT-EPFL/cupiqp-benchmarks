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
        -> load, slice leading B problems
        -> sparse solvers (cupiqp-sparse, piqp-sparse) receive SparseBatchedQPDataHost
        -> every other solver receives SparseBatchedQPDataHost.to_dense()
        -> verification uses the same sparse G (batched matvec), never a stored dense A

Solvers run in-process (no subprocess wrapping) so
``nsys profile python3 benchmark_projection.py ...`` captures the NVTX ranges.
Outer loop is batch size, inner is solver; smaller batches are prefixes of
larger ones so cross-B comparisons share the same problem family.

This script only runs the benchmark and writes JSON. Run ``plot_results.py`` on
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
    "cuclarabel":            CuClarabelBatchedSolver,
    "qoco-gpu":              QocoGpuBatchedSolver,
    "piqp-dense":            PiqpDenseCpuSingleSolver,
    "piqp-sparse":           PiqpSparseCpuSingleSolver,
}

SOLVER_NAMES = [
    "cupiqp-dense",
    "cupiqp-sparse",
    "cupiqp-sparse-stacked",
    "qpax",
    "piqp-dense",
    "piqp-sparse",
    "cuclarabel",
    "qoco-gpu",
]

# Solvers that consume the sparse data directly. Every other solver receives a
# dense view (``SparseBatchedQPDataHost.to_dense()``) of the same data.
# cuclarabel and qoco-gpu normalize their input back to sparse internally
# (``_piqp_native_data``), so routing them through a dense view would waste a
# multi-GB round-trip -- they belong in the sparse set.
SPARSE_SOLVERS = {"cupiqp-sparse", "cupiqp-sparse-stacked", "piqp-sparse",
                  "cuclarabel", "qoco-gpu"}

# Width for aligning the "[solver-name]" prefix in per-run log lines.
_NAME_WIDTH = max(len(s) for s in _SOLVER_CLASSES)



# Verification tolerance = this factor times the solver's absolute tolerance.
# IPM convergence is in the KKT residual, not the constraint residual, so the
# post-solve checks are judged a bit looser than the solver.
_VERIFY_TOL_FACTOR = 20.0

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
    data = SparseBatchedQPDataHost(
        P=UniformBatchedCsrMatrixHost(ds["P_pattern"], ds["P_values"][:B]),
        c=ds["c"][:B],
        G=UniformBatchedCsrMatrixHost(ds["G_pattern"], ds["G_values"][:B]),
        h_u=ds["h_u"][:B],
        h_l=None, A=None, b=None, x_l=None, x_u=None,
    )
    return data, ds["qs"][:B], ds["inside_mask"][:B]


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

def _run_one(solver_name: str, B: int, ds: dict,
             tol: float, max_iter: int, n_repeats: int,
             piqp_workers: int = None):
    """Run one solver on one batch size for the projection problem.

    Sparse solvers get the ``SparseBatchedQPDataHost`` directly; every other
    solver gets a dense view of the same data. Verification always uses the
    sparse ``G``.
    """
    cls = _SOLVER_CLASSES[solver_name]
    color = _nvtx_color(solver_name)

    try:
        sparse_data, qs, q_inside = build_sparse_data(ds, B)
        G = sparse_data.G
        b = sparse_data.h_u
        data_for_solver = (sparse_data if solver_name in SPARSE_SOLVERS
                           else sparse_data.to_dense())

        kwargs = dict(tol_abs=tol, max_iter=max_iter)
        if solver_name in ("piqp-sparse", "piqp-dense"):
            kwargs["num_workers"] = piqp_workers
        solver = cls(**kwargs)
        with nvtx.annotate(f"{solver_name}::B={B}::full", color=color):
            # kkt_tol=None: skip the generic KKT check, which would densify the
            # sparse G (multi-GB at large B) and defeat the sparse redesign.
            # Correctness comes from the projection-specific sparse check below.
            r = solver.benchmark(data_for_solver, n_repeats, kkt_tol=None)

        v = _verify_projection(G, b, qs, r.x, q_inside,
                               tol=_VERIFY_TOL_FACTOR * tol)

        rec = {
            "ok": True,
            "setup_time_ms": float(r.setup_time_ms),
            "solve_time_ms": float(r.solve_time_ms),
            "solve_times_all": [float(t) for t in r.solve_times_all],
            "n_optimal": int(r.n_optimal),
            "n_terminated": int(r.n_terminated),
            "total": int(r.total),
            "n_iter_max": int(r.n_iter_max),
            "n_inequalities": b.shape[1],
            **v,
        }
        bw = max(len(str(B)), 3)
        iter_str = f"{r.n_iter_max:>3d}" if r.n_iter_max >= 0 else f"{'-':>3s}"
        print(f"  [{solver_name:<{_NAME_WIDTH}s}] B={B}: "
              f"setup={r.setup_time_ms:8.1f}ms "
              f"solve={r.solve_time_ms:7.2f}ms "
              f"iter={iter_str} "
              f"optimal={r.n_optimal:>{bw}d}/{r.total:<{bw}d} "
              f"terminated={r.n_terminated:>{bw}d}/{r.total:<{bw}d} "
              f"x_not_in_poly={v['n_x_not_in_polytope']:>{bw}d}/{B:<{bw}d} "
              f"q_in/out={v['n_q_inside_truth']:>{bw}d}/{B - v['n_q_inside_truth']:<{bw}d} "
              f"max_viol={v['max_constraint_violation']:.2e}",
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
                   n_optimal=[], n_terminated=[], total=[], x_not_in_poly_frac=[],
                   n_iter_max=[])
        for B in batch_sizes:
            rec = per_solver_raw[name].get(str(B))
            if rec is None or not rec.get("ok", False):
                for k in ("solve_median", "solve_stderr",
                          "throughput", "throughput_stderr"):
                    agg[k].append(float("nan"))
                agg["n_optimal"].append(0)
                agg["n_terminated"].append(0)
                agg["total"].append(B)
                agg["x_not_in_poly_frac"].append(0.0)
                agg["n_iter_max"].append(-1)
                continue
            times = np.array(rec["solve_times_all"])
            throughputs = B / (times / 1000.0)
            agg["solve_median"].append(float(np.median(times)))
            agg["solve_stderr"].append(float(np.std(times) / np.sqrt(len(times))))
            agg["throughput"].append(float(np.median(throughputs)))
            agg["throughput_stderr"].append(float(np.std(throughputs) / np.sqrt(len(throughputs))))
            agg["n_optimal"].append(rec["n_optimal"])
            agg["n_terminated"].append(rec["n_terminated"])
            agg["total"].append(rec["total"])
            n_bad = rec.get("n_x_not_in_polytope", 0)
            ntot = rec.get("B", B)
            agg["x_not_in_poly_frac"].append(n_bad / ntot if ntot > 0 else 0.0)
            agg["n_iter_max"].append(int(rec.get("n_iter_max", -1)))
        results[name] = agg
    return results


def run_benchmark(data_file, batch_sizes=None, tol=1e-6, max_iter=100,
                  n_repeats=10, solvers=None, piqp_workers=None, save_path=None):
    if solvers is None:
        solvers = list(SOLVER_NAMES)

    ds = load_dataset(Path(data_file))
    meta = ds["meta"]
    n = meta["n"]
    n_inequalities = meta["n_inequalities"]
    B_max_data = ds["G_values"].shape[0]
    if batch_sizes is None:
        batch_sizes = [16, 32, 64, 128, 256, 512]
    B_max = max(batch_sizes)

    params = dict(n=n, n_inequalities=n_inequalities, B_max=B_max,
                  seed=meta.get("seed", -1), tol=tol, max_iter=max_iter,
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
                f"n_inequalities={n_inequalities}, dataset B_max={B_max_data}, "
                f"sweep B_max={B_max}, seed={meta.get('seed', -1)}"))
    print(_blue("  min 0.5 ||x_i - q_i||^2  s.t.  G_i x_i <= b_i  "
                "(one shared-pattern polytope per batch, no box)"))
    print(_blue(f"  G value nnz fraction        = {meta.get('actual_value_density', float('nan')):.4g}"))
    print(_blue(f"  G shared CSR structural frac = {meta.get('structural_density', float('nan')):.4g}"))
    print(_blue(f"  G nnz = {int(meta.get('G_nnz', -1))} / {n_inequalities * n}  (P nnz = {n})"))
    print(_blue(f"  condition_number={meta.get('condition_number', 1.0):g}, "
                f"redundancy_frac={meta.get('redundancy_frac', 0.0):g} "
                f"(=> {int(meta.get('n_dup_effective', 0))}/{n_inequalities} near-parallel rows)"))
    print(_blue(f"  dataset file = {data_file}"))
    print(_blue(f"  tol={tol}, max_iter={max_iter}, n_repeats={n_repeats}\n"))

    per_solver_raw = {name: {} for name in solvers}
    for B in batch_sizes:
        print(f"\n{'#'*60}")
        print(f"#  Problem size B = {B}")
        print(f"{'#'*60}")
        with nvtx.annotate(f"sweep::B={B}", color="gray"):
            for name in solvers:
                per_solver_raw[name][str(B)] = _run_one(
                    name, B, ds, tol, max_iter, n_repeats,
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
                    "generate_projection_dataset.py; plot with plot_results.py.",
    )
    p.add_argument("--data-file", dest="data_file", type=Path, required=True,
                   help="Sparse dataset .npz produced by generate_projection_dataset.py.")
    p.add_argument("--save", type=Path, default=default_json,
                   help=f"Save results to this JSON file (default: {default_json}).")
    p.add_argument("--tol", type=float, default=1e-6)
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
        max_iter=args.max_iter, n_repeats=args.n_repeats, solvers=args.solvers,
        piqp_workers=args.piqp_workers, save_path=args.save,
    )
    save_json(results, batch_sizes, params, args.save)
    print(f"To plot: python plot_results.py {args.save}")
