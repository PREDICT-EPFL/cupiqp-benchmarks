"""Backfill per-criterion KKT pass counts into existing benchmark JSONs.

Newer runs of ``benchmark_projection.py`` record, for every solver and batch
size, how many pool problems satisfy each KKT criterion INDIVIDUALLY
(``n_primal_ok`` / ``n_dual_ok`` / ``n_gap_ok``, judged at the run's kkt_tol)
next to the joint verdict ``n_optimal``. This script adds those fields to
JSONs written BEFORE that change, without redoing the timing benchmark:

  * Cells where ``n_optimal == total`` need no re-solve: every problem passed
    the joint verdict max(primal, dual, gap) <= tol, so each criterion is
    satisfied by all ``total`` problems. The counts are filled in directly.
  * Cells with failures are re-solved once (the timing fields in the JSON are
    left untouched) and the per-criterion counts are computed from the fresh
    solutions. Solvers are deterministic on a fixed dataset, so this
    reproduces the original run's solutions; the recomputed joint count is
    checked against the stored ``n_optimal`` and a warning is printed when
    they disagree.

Only solvers importable in the CURRENT environment can be re-solved, so run
the script once per conda env with the matching ``--solvers`` list (same env
split as run_benchmarks_illcond.sh: qoco-gpu and moreau-* live in the
cuDSS-0.7 env, everything else in the main env). Cells that need a re-solve
by a solver outside ``--solvers`` are reported and skipped; rerun in the
other env to complete them. Cells whose counts are already filled are
skipped, so the script is safe to run repeatedly.

Usage:
    python recompute_kkt_counts.py results/ill_cond/cfg01_....json \
        --solvers cupiqp-sparse-stacked qpax cuclarabel

The dataset is located via the JSON's ``params.data_file`` when present,
falling back to ``<json_dir>/datasets/<json_stem>.npz``.
"""

import argparse
import gc
import json
import sys
from pathlib import Path

CRIT_KEYS = ("n_primal_ok", "n_dual_ok", "n_gap_ok")


def _ensure_lists(solver_res: dict, n_b: int) -> None:
    """Add missing count lists (filled with -1) to one solver's result dict."""
    for k in CRIT_KEYS:
        if k not in solver_res or not isinstance(solver_res[k], list):
            solver_res[k] = [-1] * n_b
        while len(solver_res[k]) < n_b:
            solver_res[k].append(-1)


def _duals_available(solver_res: dict, i_b: int) -> bool:
    """Whether the stored chunk stats show finite dual residuals for a cell.

    Falls back to True when no chunk stats were stored (pre-chunk-stats
    JSONs): every solver in this benchmark suite reports duals, as their
    finite kkt_dual_max values in the newer JSONs confirm.
    """
    cs = solver_res.get("chunk_stats")
    if not cs or i_b >= len(cs) or not cs[i_b]:
        return True
    v = cs[i_b][0].get("kkt_dual_max")
    if v is None:
        return True
    try:
        return v == v  # False only for NaN
    except TypeError:
        return True


def _merge_chunk_counts(solver_res: dict, i_b: int, new_chunk_stats) -> None:
    """Copy the per-chunk count keys into the stored chunk records (by index),
    leaving the original timing / residual fields untouched."""
    cs = solver_res.get("chunk_stats")
    if not cs or i_b >= len(cs) or not cs[i_b]:
        return
    stored = cs[i_b]
    for rec_old, rec_new in zip(stored, new_chunk_stats):
        for k in CRIT_KEYS:
            if k in rec_new:
                rec_old[k] = int(rec_new[k])


def _fill_derived_chunk_counts(solver_res: dict, i_b: int,
                               counts: dict) -> None:
    """For an all-pass cell, set each stored chunk record's counts to its own
    chunk total (or -1 when the criterion is unavailable)."""
    cs = solver_res.get("chunk_stats")
    if not cs or i_b >= len(cs) or not cs[i_b]:
        return
    for rec in cs[i_b]:
        tot = int(rec.get("total", rec.get("chunk_size", 0)))
        for k in CRIT_KEYS:
            rec[k] = tot if counts[k] >= 0 else -1


def _resolve_cell(bench, ds, solver_name: str, B: int, pool: int,
                  tol: float, tol_rel: float, max_iter: int):
    """Re-solve one (solver, B) cell over the whole pool and return
    ``(counts_dict, n_optimal, chunk_stats)``. Mirrors the chunking of
    benchmark_projection._run_one so the solutions match the original run."""
    cls = bench._SOLVER_CLASSES[solver_name]
    is_sparse = solver_name in bench.SPARSE_SOLVERS
    n_chunks = pool // B

    def _chunk_fn(idx):
        sd = bench._slice_sparse(ds, idx * B, (idx + 1) * B)
        return sd if is_sparse else sd.to_dense()

    solver = cls(tol_abs=tol, tol_rel=tol_rel, max_iter=max_iter)
    try:
        r, extra = solver.benchmark_chunks(n_chunks, _chunk_fn, n_repeats=1,
                                           kkt_tol=tol)
        counts = {k: int(extra.get(k, -1)) for k in CRIT_KEYS}
        return counts, int(r.n_optimal), r.chunk_stats
    finally:
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass


def process(json_path: Path, allowed_solvers) -> None:
    payload = json.loads(json_path.read_text())
    params = payload["params"]
    batch_sizes = payload["batch_sizes"]
    results = payload["results"]
    tol = float(params["tol"])
    tol_rel = float(params.get("tol_rel", tol))
    max_iter = int(params["max_iter"])

    # Dataset + solver classes are needed only when some cell must be
    # re-solved; loaded lazily so a derive-only pass works without cupy.
    lazy = {"bench": None, "ds": None, "pool": None}

    def _bench_and_ds():
        if lazy["bench"] is None:
            import benchmark_projection as bench
            data_file = params.get("data_file")
            if data_file is None or not Path(data_file).exists():
                data_file = json_path.parent / "datasets" / (json_path.stem + ".npz")
            if not Path(data_file).exists():
                raise FileNotFoundError(f"dataset not found: {data_file}")
            lazy["bench"] = bench
            lazy["ds"] = bench.load_dataset(Path(data_file))
            lazy["pool"] = lazy["ds"]["G_values"].shape[0]
        return lazy["bench"], lazy["ds"], lazy["pool"]

    changed = False
    pending = []   # cells needing a solver outside --solvers
    for name, sr in results.items():
        n_opt = sr.get("n_optimal") or []
        totals = sr.get("total") or []
        n_b = len(batch_sizes)
        _ensure_lists(sr, n_b)
        for i_b, B in enumerate(batch_sizes):
            if i_b >= len(n_opt) or i_b >= len(totals):
                continue
            if all(sr[k][i_b] >= 0 for k in CRIT_KEYS):
                continue   # already filled
            no, tot = int(n_opt[i_b]), int(totals[i_b])
            if tot <= 0:
                continue
            if no == tot:
                # All problems passed the joint verdict, so each criterion is
                # satisfied by all of them; -1 where duals were unavailable.
                has_duals = _duals_available(sr, i_b)
                counts = {"n_primal_ok": tot,
                          "n_dual_ok": tot if has_duals else -1,
                          "n_gap_ok": tot if has_duals else -1}
                for k in CRIT_KEYS:
                    sr[k][i_b] = counts[k]
                _fill_derived_chunk_counts(sr, i_b, counts)
                changed = True
                print(f"  [{name}] B={B}: derived (all {tot} pass)")
            elif allowed_solvers is None or name in allowed_solvers:
                bench, ds, pool = _bench_and_ds()
                print(f"  [{name}] B={B}: re-solving pool ({no}/{tot} stored) ...",
                      flush=True)
                counts, n_opt_new, cs_new = _resolve_cell(
                    bench, ds, name, B, pool, tol, tol_rel, max_iter)
                if n_opt_new != no:
                    print(f"    WARNING: recomputed n_optimal={n_opt_new} != "
                          f"stored {no}; counts reflect the fresh solve")
                for k in CRIT_KEYS:
                    sr[k][i_b] = counts[k]
                _merge_chunk_counts(sr, i_b, cs_new)
                changed = True
                print(f"    -> primal_ok={counts['n_primal_ok']} "
                      f"dual_ok={counts['n_dual_ok']} "
                      f"gap_ok={counts['n_gap_ok']} / {tot}")
            else:
                pending.append((name, B))

    if changed:
        json_path.write_text(json.dumps(payload, indent=2))
        print(f"Updated {json_path}")
    else:
        print(f"No changes for {json_path}")
    if pending:
        names = sorted({n for n, _ in pending})
        print(f"PENDING (re-solve in the env that provides them): {names} "
              f"({len(pending)} cells)")


def main():
    parser = argparse.ArgumentParser(
        description="Backfill n_primal_ok / n_dual_ok / n_gap_ok into "
                    "benchmark JSONs. All-pass cells are derived from the "
                    "stored counts; failing cells are re-solved once. Run "
                    "per conda env with --solvers set to the solvers that "
                    "env provides.")
    parser.add_argument("jsons", nargs="+", help="Benchmark JSON file(s).")
    parser.add_argument("--solvers", nargs="*", default=None,
                        help="Solvers this environment may re-solve. Omit to "
                             "allow every solver; pass an empty list via "
                             "--solvers alone for a derive-only pass.")
    args = parser.parse_args()

    allowed = set(args.solvers) if args.solvers is not None else None
    for j in args.jsons:
        p = Path(j)
        if not p.exists():
            print(f"skipping missing file: {p}", file=sys.stderr)
            continue
        print(f"=== {p} ===")
        process(p, allowed)


if __name__ == "__main__":
    main()
