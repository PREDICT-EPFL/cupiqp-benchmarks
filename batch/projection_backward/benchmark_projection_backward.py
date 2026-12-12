"""
Run the batched polytope-projection BACKWARD benchmark and save JSON.

This is the differentiable companion to
``../projection_to_polyhedron/benchmark_projection.py`` and shares its problem
family EXACTLY: it loads the same sparse dataset produced by
``generate_projection_dataset.py``. Each batch element is a different polytope
that shares one structural sparsity pattern with the rest of the batch. The
projection QP for element i is

    min  0.5 ||x_i - q_i||^2   s.t.  G_i x_i <= h_u_i

(equivalently P = I, c = -q), with no equality or box constraints -- the
strictly convex projection onto the half-space polytope is already well posed.

On top of timing the forward solve, this benchmark times the BACKWARD pass that
returns, for each batch member, the gradient of the projected point with respect
to the linear cost c:

    given an upstream cotangent  v = dL/dx,   grad_c = (dx/dc)^T v.

A fixed (seeded) random cotangent v -- derived from the dataset seed -- is shared
across all solvers, so every solver computes the same VJP and the resulting
grad_c are directly comparable.

Data flow (mirrors the forward benchmark):

    generate_projection_dataset.py  ->  <dataset>.npz   (canonical sparse source)
    benchmark_projection_backward.py --data-file <dataset>.npz
        -> load, slice leading B problems
        -> sparse solvers (cupiqp-sparse*) receive SparseBatchedQPDataHost
        -> every other solver receives SparseBatchedQPDataHost.to_dense()

Solvers (all differentiable; the non-differentiable forward baselines such as
PIQP / cuClarabel / qoco-gpu are excluded). Each backend appears with and
without gradient smoothing so the two can be compared directly:
    cupiqp-dense / -smooth, cupiqp-sparse / -smooth
                          -- enable_grad + solver.backward(grad_x); the -smooth
                             variants set gradient_smoothing (relaxed KKT, mu=1e-3).
    qpax / qpax-smooth    -- jax.vjp on solve_qp_primal; the smoothing amount is
                             qpax's target_kappa (near-zero vs the 1e-3 default).

Gradient correctness. cuPIQP differentiates the exact KKT system; qpax's
explicit backend smooths the gradient via a relaxed KKT (a fixed target_kappa),
so qpax's grad_c is expected to DIFFER from cuPIQP's by O(kappa) near active
constraints -- this is by design, not an error. The benchmark reports each
solver's grad_c relative to the cuPIQP-dense reference that shares its
relaxation: the cuPIQP-dense vs cuPIQP-sparse gap is the real self-consistency
check (they solve the same equations and should agree); qpax's reported
deviation is informational.

This script only runs the benchmark and writes JSON. Run ``plot_results.py`` on
the resulting JSON to produce the figures. NVTX ranges are emitted so
``nsys profile python3 benchmark_projection_backward.py ...`` captures the
forward / backward phases per solver.
"""
import os
# Set before JAX/XLA is imported (qpax pulls them in). PREALLOCATE=false stops
# JAX from grabbing ~75% of the GPU up front, which otherwise starves the later
# cuPIQP factorizations and can segfault on the larger configs.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import gc
import json
import sys
import traceback
from pathlib import Path

_repo_root = str(Path(__file__).resolve().parent.parent.parent)
_batched_dir = str(Path(__file__).resolve().parent.parent)            # batch/
_forward_dir = str(Path(__file__).resolve().parent.parent
                   / "projection_to_polyhedron")
for _p in (_repo_root, _batched_dir, _forward_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import nvtx

from diff_solver_interface import DIFF_SOLVER_CLASSES, SOLVER_COLORS
# Reuse the forward benchmark's dataset loader / slicer so the backward and
# forward benchmarks operate on an identical problem family from one .npz.
from benchmark_projection import load_dataset, build_sparse_data


# Each base solver appears with and without gradient smoothing. They are ordered
# non-smoothed first (the exact solvers) then smoothed, so the bar plot draws
# the exact group first and the smoothed group second. moreau / moreau-smooth
# are in the registry but NOT in this default: they are built against cuDSS 0.7
# and cannot share a process with cuPIQP (cuDSS 0.8), so run_benchmarks.sh runs
# them in a separate conda env (via --solvers, with --grad-ref-load for the
# gradient cross-check) and merges the results into the same JSON.
SOLVER_NAMES = ["cupiqp-dense", "cupiqp-sparse", "qpax",
                "cupiqp-dense-smooth", "cupiqp-sparse-smooth", "qpax-smooth"]

# Solvers that consume the sparse dataset directly (no dense round-trip). Every
# other solver gets a dense view (``SparseBatchedQPDataHost.to_dense()``): the
# cuPIQP dense backend needs dense arrays, and the qpax wrapper reads dense
# P / G to stack its one-sided constraints.
SPARSE_SOLVERS = {"cupiqp-sparse", "cupiqp-sparse-smooth",
                  "moreau", "moreau-smooth"}

# grad_c relative errors are measured against the cuPIQP-dense reference that
# uses the SAME relaxation as the solver being scored: the smoothed solvers are
# compared to cupiqp-dense-smooth (matched mu/kappa => same relaxed map => they
# should agree), and the exact solvers to cupiqp-dense. Comparing a smoothed
# gradient to the exact reference would just re-measure the O(mu) bias, which is
# not the point; matching the relaxation makes the number a consistency check.
_GRAD_REFERENCE_EXACT = "cupiqp-dense"
_GRAD_REFERENCE_SMOOTH = "cupiqp-dense-smooth"


def _is_smooth(name: str) -> bool:
    """True for the gradient-smoothing variant of a solver (``*-smooth``)."""
    return name.endswith("-smooth")


def _grad_reference_for(name: str) -> str:
    """Reference solver whose gradient ``name`` is scored against."""
    return _GRAD_REFERENCE_SMOOTH if _is_smooth(name) else _GRAD_REFERENCE_EXACT

_USE_COLOR = sys.stdout.isatty()
_BLUE = "\033[94m" if _USE_COLOR else ""
_RESET = "\033[0m" if _USE_COLOR else ""


def _blue(s: str) -> str:
    return f"{_BLUE}{s}{_RESET}"


def _nvtx_color(solver_name: str) -> str:
    return SOLVER_COLORS.get(solver_name,
                             SOLVER_COLORS.get(solver_name.split("-")[0], "gray"))


# ----------------------------------------------------------------------
# Upstream cotangent.
# ----------------------------------------------------------------------

def generate_cotangent(B_max: int, n: int, seed: int) -> np.ndarray:
    """Fixed (seeded) upstream cotangent v = dL/dx, shape (B_max, n).

    Shared by every solver and every batch size (smaller B is a prefix slice),
    so all solvers compute the same vector-Jacobian product and their grad_c
    are directly comparable. A random normal is used rather than all-ones so
    the VJP exercises every coordinate (an all-ones seed can mask sign or
    coupling errors). The seed is offset from the dataset seed so the cotangent
    is reproducible yet independent of the problem draw.
    """
    rng = np.random.default_rng(seed + 9973)
    return rng.standard_normal((B_max, n))


def _grad_rel_errors(grad_c, grad_ref):
    """Compare grad_c to the reference gradient over the whole batch.

    Returns ``(fro_rel, frac_agree)``:

    * ``fro_rel`` -- aggregate relative Frobenius error
      ``||grad_c - grad_ref||_F / max(||grad_ref||_F, eps)`` over the full
      (B, n) batch. Aggregating avoids the blow-up of a per-member ratio when
      a member's reference gradient is ~0 (a fully-constrained point where
      dx/dc = 0), so this is the robust headline number.
    * ``frac_agree`` -- fraction of members whose per-member relative inf-norm
      error is below 1e-3, using a denominator floored at a batch-relative
      scale (1e-9 of the largest member gradient) so near-zero members are
      compared sensibly rather than dividing by ~0. For the two cuPIQP backends
      (same equations) this should be ~1.0; qpax is expected to be lower
      (smoothed gradient).
    """
    fro_ref = float(np.linalg.norm(grad_ref))
    fro_rel = float(np.linalg.norm(grad_c - grad_ref) / max(fro_ref, 1e-12))

    ref_member = np.linalg.norm(grad_ref, axis=1, ord=np.inf)       # (B,)
    floor = max(1e-9 * float(ref_member.max()), 1e-12)
    num = np.linalg.norm(grad_c - grad_ref, axis=1, ord=np.inf)     # (B,)
    rel = num / np.maximum(ref_member, floor)
    frac_agree = float((rel < 1e-3).mean())
    return fro_rel, frac_agree


# ----------------------------------------------------------------------
# Single in-process solver run (NVTX-visible).
# ----------------------------------------------------------------------

def _run_one(solver_name, B, ds, gradx_all, tol, max_iter, n_repeats):
    """Run one differentiable solver on one batch size; return ``(rec, grad_c)``.

    Sparse solvers get the ``SparseBatchedQPDataHost`` sliced to the leading
    ``B`` problems directly; every other solver gets a dense view of the same
    data. ``rec`` holds JSON-serializable scalars; ``grad_c`` (B, n) is kept in
    memory for the cross-solver gradient comparison and is not written to JSON.
    """
    cls = DIFF_SOLVER_CLASSES[solver_name]
    color = _nvtx_color(solver_name)
    try:
        sparse_data, _qs, _inside = build_sparse_data(ds, B)
        data_for_solver = (sparse_data if solver_name in SPARSE_SOLVERS
                           else sparse_data.to_dense())
        grad_x = gradx_all[:B]
        solver = cls(tol_abs=tol, max_iter=max_iter)
        with nvtx.annotate(f"{solver_name}::B={B}::full", color=color):
            r = solver.benchmark(data_for_solver, grad_x, n_repeats)

        rec = {
            "ok": True,
            "setup_time_ms": float(r.setup_time_ms),
            "forward_time_ms": float(r.forward_time_ms),
            "forward_times_all": [float(t) for t in r.forward_times_all],
            "forward_after_backward_ms": float(r.forward_after_backward_ms),
            "forward_after_backward_all": [float(t)
                                           for t in r.forward_after_backward_all],
            "backward_time_ms": float(r.backward_time_ms),
            "backward_times_all": [float(t) for t in r.backward_times_all],
            "n_optimal": int(r.n_optimal),
            "total": int(r.total),
            "n_iter_max": int(r.n_iter_max),
        }
        return rec, r.grad_c
    except Exception as e:
        nw = max(len(s) for s in DIFF_SOLVER_CLASSES)
        print(f"  [{solver_name:<{nw}s}] B={B} skipped: {type(e).__name__}: {e}",
              flush=True)
        traceback.print_exc()
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}, None


# ----------------------------------------------------------------------
# Aggregation into the JSON results schema.
# ----------------------------------------------------------------------

def _aggregate(per_solver_raw, solvers, batch_sizes):
    """Aggregate the raw per-(solver, B) records into the JSON results schema.

    Handles batch sizes that have not run yet (or a solver that failed) by
    filling NaN / sentinel entries, so it can be called incrementally after each
    batch size to persist partial results.
    """
    results = {}
    for name in solvers:
        agg = dict(forward_median=[], forward_stderr=[],
                   forward_after_backward_median=[],
                   backward_median=[], backward_stderr=[],
                   backward_throughput=[], backward_throughput_stderr=[],
                   setup_ms=[], n_optimal=[], total=[], n_iter_max=[],
                   grad_fro_rel=[], grad_frac_agree=[],
                   grad_vs_cupiqp_dense=[], grad_vs_cupiqp_sparse=[],
                   # Raw per-repeat samples (one list per batch size), so
                   # outliers stay diagnosable from the saved JSON alone.
                   forward_times_all=[], forward_after_backward_all=[],
                   backward_times_all=[])
        for B in batch_sizes:
            rec = per_solver_raw[name].get(str(B))
            if rec is None or not rec.get("ok", False):
                for k in ("forward_median", "forward_stderr",
                          "forward_after_backward_median",
                          "backward_median", "backward_stderr",
                          "backward_throughput", "backward_throughput_stderr",
                          "setup_ms", "grad_fro_rel", "grad_frac_agree",
                          "grad_vs_cupiqp_dense", "grad_vs_cupiqp_sparse"):
                    agg[k].append(float("nan"))
                for k in ("forward_times_all", "forward_after_backward_all",
                          "backward_times_all"):
                    agg[k].append([])
                agg["n_optimal"].append(0)
                agg["total"].append(B)
                agg["n_iter_max"].append(-1)
                continue
            ft = np.array(rec["forward_times_all"])
            # Records from before the standalone/training split have no
            # forward_after_backward samples; fall back to the forward ones.
            ft_ab = np.array(rec.get("forward_after_backward_all",
                                     rec["forward_times_all"]))
            bt = np.array(rec["backward_times_all"])
            bt_tp = B / (bt / 1000.0)
            agg["forward_median"].append(float(np.median(ft)))
            agg["forward_stderr"].append(float(np.std(ft) / np.sqrt(len(ft))))
            agg["forward_after_backward_median"].append(float(np.median(ft_ab)))
            agg["backward_median"].append(float(np.median(bt)))
            agg["backward_stderr"].append(float(np.std(bt) / np.sqrt(len(bt))))
            agg["forward_times_all"].append([float(t) for t in ft])
            agg["forward_after_backward_all"].append([float(t) for t in ft_ab])
            agg["backward_times_all"].append([float(t) for t in bt])
            agg["backward_throughput"].append(float(np.median(bt_tp)))
            agg["backward_throughput_stderr"].append(
                float(np.std(bt_tp) / np.sqrt(len(bt_tp))))
            agg["setup_ms"].append(float(rec["setup_time_ms"]))
            agg["n_optimal"].append(int(rec["n_optimal"]))
            agg["total"].append(int(rec["total"]))
            agg["n_iter_max"].append(int(rec["n_iter_max"]))
            agg["grad_fro_rel"].append(float(rec.get("grad_fro_rel", float("nan"))))
            agg["grad_frac_agree"].append(
                float(rec.get("grad_frac_agree", float("nan"))))
            agg["grad_vs_cupiqp_dense"].append(
                float(rec.get("grad_vs_cupiqp_dense", float("nan"))))
            agg["grad_vs_cupiqp_sparse"].append(
                float(rec.get("grad_vs_cupiqp_sparse", float("nan"))))
        results[name] = agg
    return results


# ----------------------------------------------------------------------
# Orchestrator.
# ----------------------------------------------------------------------

def run_benchmark(data_file, batch_sizes=None, tol=1e-6, max_iter=100,
                  n_repeats=10, solvers=None, save_path=None,
                  grad_ref_save=None, grad_ref_load=None):
    if solvers is None:
        solvers = list(SOLVER_NAMES)

    # Cross-process gradient references. A run that includes the cuPIQP-dense
    # reference solvers can persist their grad_c per batch size
    # (``grad_ref_save``); a later run in ANOTHER process/env (e.g. the moreau
    # pass, which cannot share a process with cuPIQP) loads them
    # (``grad_ref_load``) so its solvers are still scored against the same
    # reference. Keys are "<solver>::B<batch size>". Valid because the dataset
    # file and the seeded cotangent make both runs solve identical problems.
    grad_ref = {}
    if grad_ref_load is not None:
        with np.load(grad_ref_load) as z:
            grad_ref = {k: z[k] for k in z.files}

    ds = load_dataset(Path(data_file))
    meta = ds["meta"]
    n = meta["n"]
    n_inequalities = meta["n_inequalities"]
    seed = int(meta.get("seed", -1))
    B_max_data = ds["G_values"].shape[0]
    if batch_sizes is None:
        batch_sizes = [128, 256, 512, 1024, 2048, 4096, 8192]
    B_max = max(batch_sizes)

    params = dict(n=n, n_inequalities=int(n_inequalities), B_max=int(B_max),
                  seed=seed, tol=tol, max_iter=max_iter,
                  condition_number=float(meta.get("condition_number", 1.0)),
                  redundancy_frac=float(meta.get("redundancy_frac", 0.0)),
                  n_dup_effective=int(meta.get("n_dup_effective", 0)),
                  density=float(meta.get("density", 1.0)),
                  actual_value_density=float(
                      meta.get("actual_value_density", float("nan"))),
                  structural_density=float(
                      meta.get("structural_density", float("nan"))),
                  G_nnz=int(meta.get("G_nnz", -1)),
                  data_file=str(data_file),
                  grad_reference_exact=_GRAD_REFERENCE_EXACT,
                  grad_reference_smooth=_GRAD_REFERENCE_SMOOTH,
                  cotangent="random-normal")

    inscribed = ("unit L2 ball" if params["condition_number"] == 1.0
                 else f"ellipsoid with cond=={params['condition_number']:g}")
    print(_blue(f"Polytope projection BACKWARD from dataset: n={n}, "
                f"n_inequalities={n_inequalities}, dataset B_max={B_max_data}, "
                f"sweep B_max={B_max}, seed={seed}"))
    print(_blue("  forward: min 0.5 ||x_i - q_i||^2  s.t.  G_i x_i <= b_i  "
                "(one shared-pattern polytope per batch, no box)"))
    print(_blue("  backward: grad_c = (dx/dc)^T v for a fixed random cotangent v"))
    print(_blue(f"  Each polytope contains the {inscribed} by construction."))
    print(_blue(f"  condition_number={params['condition_number']:g}, "
                f"redundancy_frac={params['redundancy_frac']:g} "
                f"(=> {params['n_dup_effective']}/{n_inequalities} "
                "near-parallel rows)"))
    print(_blue(f"  dataset file = {data_file}"))
    print(_blue(f"  tol={tol}, max_iter={max_iter}, n_repeats={n_repeats}"))
    print(_blue(f"  grad_c relative errors: smoothed solvers vs "
                f"'{_GRAD_REFERENCE_SMOOTH}', exact solvers vs "
                f"'{_GRAD_REFERENCE_EXACT}' (matched relaxation => consistency "
                "check; they should agree)."))
    print()

    gradx_all = generate_cotangent(B_max, n, seed)

    per_solver_raw = {name: {} for name in solvers}
    for B in batch_sizes:
        print(f"\n{'#'*60}")
        print(f"#  Problem size B = {B}")
        print(f"{'#'*60}")
        grad_c_by_solver = {}
        # Inject loaded references for solvers not run in this process, so the
        # per-B cross-check below scores against them transparently.
        for ref_name in (_GRAD_REFERENCE_EXACT, _GRAD_REFERENCE_SMOOTH):
            key = f"{ref_name}::B{B}"
            if ref_name not in solvers and key in grad_ref:
                grad_c_by_solver[ref_name] = grad_ref[key]
        with nvtx.annotate(f"sweep::B={B}", color="gray"):
            for name in solvers:
                rec, grad_c = _run_one(
                    name, B, ds, gradx_all, tol, max_iter, n_repeats)
                per_solver_raw[name][str(B)] = rec
                if grad_c is not None:
                    grad_c_by_solver[name] = grad_c
                gc.collect()

        # Cross-solver gradient comparison (after all solvers for this B have
        # run). Each solver is scored against the cuPIQP-dense reference that
        # shares its relaxation: smoothed vs cupiqp-dense-smooth, exact vs
        # cupiqp-dense. At matched relaxation the gradients should agree, so this
        # is a consistency check rather than a bias measurement.
        for name in solvers:
            rec = per_solver_raw[name][str(B)]
            if not rec.get("ok", False):
                continue
            ref = grad_c_by_solver.get(_grad_reference_for(name))
            g = grad_c_by_solver.get(name)
            if ref is None or g is None:
                rec["grad_fro_rel"] = float("nan")
                rec["grad_frac_agree"] = float("nan")
            else:
                fro_rel, frac_agree = _grad_rel_errors(g, ref)
                rec["grad_fro_rel"] = fro_rel
                rec["grad_frac_agree"] = frac_agree

        # Cross-family check of the EXACT gradient: compare qpax's (near-zero
        # target_kappa) gradient against each cuPIQP exact backend. cuPIQP and
        # qpax are independent implementations of the exact KKT differentiation,
        # so their agreement is a genuine correctness cross-check -- unlike the
        # dense-vs-sparse gap above, which is one implementation against itself.
        # Stored on the qpax record as a relative Frobenius error per (ref, B).
        gq = grad_c_by_solver.get("qpax")
        rec_q = per_solver_raw.get("qpax", {}).get(str(B))
        if gq is not None and rec_q is not None and rec_q.get("ok", False):
            for ref_name, key in (("cupiqp-dense", "grad_vs_cupiqp_dense"),
                                   ("cupiqp-sparse", "grad_vs_cupiqp_sparse")):
                gr = grad_c_by_solver.get(ref_name)
                rec_q[key] = (_grad_rel_errors(gq, gr)[0]
                              if gr is not None else float("nan"))

        _print_block(B, solvers, per_solver_raw)

        # Persist after each batch size so a later hard crash (e.g. a solver
        # segfault) still leaves a valid JSON with the batch sizes done so far.
        if save_path is not None:
            save_json(_aggregate(per_solver_raw, solvers, batch_sizes),
                      batch_sizes, params, Path(save_path))

        # Persist the reference gradients incrementally (same crash-safety
        # rationale) for a later --grad-ref-load run in another process.
        if grad_ref_save is not None:
            for ref_name in (_GRAD_REFERENCE_EXACT, _GRAD_REFERENCE_SMOOTH):
                g = grad_c_by_solver.get(ref_name)
                if g is not None:
                    grad_ref[f"{ref_name}::B{B}"] = np.asarray(g)
            Path(grad_ref_save).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(grad_ref_save, **grad_ref)

    _print_table(batch_sizes, per_solver_raw, solvers)

    results = _aggregate(per_solver_raw, solvers, batch_sizes)
    return results, batch_sizes, params


# ----------------------------------------------------------------------
# Reporting.
# ----------------------------------------------------------------------

def _print_block(B, solvers, per_solver_raw):
    nw = max(len(s) for s in DIFF_SOLVER_CLASSES)
    for name in solvers:
        rec = per_solver_raw[name].get(str(B))
        if rec is None or not rec.get("ok", False):
            continue
        iter_str = (f"{rec['n_iter_max']:>3d}" if rec["n_iter_max"] >= 0
                    else f"{'-':>3s}")
        fro_rel = rec.get("grad_fro_rel", float("nan"))
        frac = rec.get("grad_frac_agree", float("nan"))
        # min/median/max over the repeats, so a single bad sample (outlier)
        # is visible in the log instead of hiding inside the median.
        ft = np.asarray(rec["forward_times_all"], dtype=float)
        bt = np.asarray(rec["backward_times_all"], dtype=float)
        ft_ab = np.asarray(rec.get("forward_after_backward_all",
                                   rec["forward_times_all"]), dtype=float)
        print(f"  [{name:<{nw}s}] B={B}: "
              f"setup={rec['setup_time_ms']:8.1f}ms "
              f"fwd={rec['forward_time_ms']:7.3f}ms "
              f"(min {ft.min():.3f} / max {ft.max():.3f}, "
              f"after-bwd med {np.median(ft_ab):.3f}) "
              f"bwd={rec['backward_time_ms']:7.3f}ms "
              f"(min {bt.min():.3f} / max {bt.max():.3f}) "
              f"iter={iter_str} "
              f"optimal={rec['n_optimal']:>4d}/{rec['total']:<4d} "
              f"grad_fro_rel(vs {_grad_reference_for(name)})={fro_rel:.2e} "
              f"agree={frac:5.1%}",
              flush=True)


def _print_table(batch_sizes, per_solver_raw, solvers):
    col = f"{'fwd_ms':>10s}  {'bwd_ms':>10s}  {'grad_frorel':>12s}"
    sep = " | "
    width = len(col)
    name_hdr = sep.join(f"{name:^{width}s}" for name in solvers)
    sub_hdr = f"{'B':>6s}" + sep + sep.join([col] * len(solvers))
    print()
    print(f"{'':>6s}" + sep + name_hdr)
    print(sub_hdr)
    print("-" * len(sub_hdr))
    for B in batch_sizes:
        cells = []
        for name in solvers:
            rec = per_solver_raw[name].get(str(B))
            if rec is None or not rec.get("ok", False):
                cells.append(f"{'N/A':>10s}  {'N/A':>10s}  {'N/A':>12s}")
            else:
                cells.append(
                    f"{rec['forward_time_ms']:10.3f}  "
                    f"{rec['backward_time_ms']:10.3f}  "
                    f"{rec.get('grad_fro_rel', float('nan')):12.2e}")
        print(f"{B:6d}" + sep + sep.join(cells), flush=True)


# ----------------------------------------------------------------------
# Persistence.
# ----------------------------------------------------------------------

def save_json(results, batch_sizes, params, path: Path):
    payload = {"params": params, "batch_sizes": list(batch_sizes),
               "results": results}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(f"Results saved to {path}")


# ----------------------------------------------------------------------
# CLI.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    default_json = here / "results" / "benchmark_projection_backward.json"

    p = argparse.ArgumentParser(
        description="Run the polytope-projection BACKWARD (gradient) benchmark "
                    "from a saved sparse dataset and save JSON. Generate "
                    "datasets with generate_projection_dataset.py (in "
                    "../projection_to_polyhedron); plot with plot_results.py.")
    p.add_argument("--data-file", dest="data_file", type=Path, required=True,
                   help="Sparse dataset .npz produced by "
                        "generate_projection_dataset.py.")
    p.add_argument("--save", type=Path, default=default_json,
                   help=f"Save results JSON (default: {default_json}).")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--batch-sizes", dest="batch_sizes", type=int, nargs="+",
                   default=None)
    p.add_argument("--max-iter", dest="max_iter", type=int, default=100)
    p.add_argument("--n-repeats", dest="n_repeats", type=int, default=10)
    p.add_argument("--solvers", nargs="+", default=None,
                   help=f"Subset of solvers (default: {SOLVER_NAMES}).")
    p.add_argument("--grad-ref-save", dest="grad_ref_save", type=Path,
                   default=None,
                   help="Save the reference solvers' grad_c per batch size to "
                        "this .npz, for a later --grad-ref-load run in another "
                        "process/env (e.g. the moreau pass).")
    p.add_argument("--grad-ref-load", dest="grad_ref_load", type=Path,
                   default=None,
                   help="Load reference grad_c from a --grad-ref-save .npz so "
                        "this run's solvers are scored against them even "
                        "though the reference solvers do not run here.")
    args = p.parse_args()

    results, batch_sizes, params = run_benchmark(
        data_file=args.data_file, batch_sizes=args.batch_sizes, tol=args.tol,
        max_iter=args.max_iter, n_repeats=args.n_repeats, solvers=args.solvers,
        save_path=args.save,
        grad_ref_save=args.grad_ref_save, grad_ref_load=args.grad_ref_load,
    )
    save_json(results, batch_sizes, params, args.save)
    print(f"To plot: python plot_results.py {args.save}")
