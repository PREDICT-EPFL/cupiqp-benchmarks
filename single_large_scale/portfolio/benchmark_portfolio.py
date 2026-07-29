"""Benchmark Portfolio-optimization QP across the unified single-QP solver
interface.

Mean-variance portfolio optimization with a low-rank-plus-diagonal risk
model. Decision variable ``z = [x; y]`` (x = portfolio weights, y =
factor exposures), with ``Sigma = F F^T + D``. Introducing the auxiliary
``y = F^T x`` turns the original problem into the standard QP

    min   x^T D x + y^T y - 1/(2 gamma) mu^T x
    s.t.  F^T x - y = 0           (k equalities)
          1^T x = 1                (1 equality)
          0 <= x <= 1              (n box bounds)

Settings match **ClarabelBenchmarks'**
``src/problem_sets/qp/portfolio_optimization.jl``
(https://github.com/oxfordcontrol/ClarabelBenchmarks): ``F`` density
0.3, ``k = ceil(0.1 n)``, per-n seed ``271324 + n``, the un-halved
objective above (so the standard-form Hessian is
``P = 2 * blockdiag(D, I_k)``).

The script sweeps over (n, k = round(k_n_ratio * n)) and runs every
solver registered in
``large_scale_problems/single_solver_interface.py``. Use ``--device`` to
pick {cpu, gpu, all}. Solvers whose dependencies aren't importable are
skipped silently via ``available_solvers``.

Usage:
    python benchmark_portfolio.py
    python benchmark_portfolio.py --device cpu
    python benchmark_portfolio.py --device gpu --n 1000 2000 5000
    python benchmark_portfolio.py --solvers cupiqp-sparse cuclarabel
"""

import sys
import os
import json
import argparse
import subprocess
import tempfile

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from single_solver_interface import (
    available_solvers,
    ALL_SOLVERS,
)

# NOTE on subprocess isolation
# ----------------------------
# Running cupiqp + cuopt (cuDF / RMM underneath) + cuclarabel + ... in one
# process eventually corrupts CUDA state and trips an illegal-memory
# access in whichever solver is next to allocate (typically symptomatic
# only at sufficient problem size). To dodge that, each solver is run in
# its own short-lived Python subprocess that exits before the next one
# starts, processing all (n, k) cells in sequence. The worker process body
# lives in the companion ``_portfolio_worker.py`` module.

def _run_solver_subprocess(solver_name: str, cells, args) -> list:
    """Spawn ONE ``_portfolio_worker.py`` subprocess that runs ``solver_name``
    on every ``(n, k, ratio)`` cell in ``cells``.

    Sharing a single Python process across cells amortises one-time
    per-solver costs — particularly cuClarabel's ~18-27 s Julia JIT —
    over the whole sweep instead of paying them once per cell. Subprocess
    isolation is still applied BETWEEN solvers so cuPIQP / cuClarabel /
    cuOpt / qoco-gpu don't corrupt each other's CUDA state.

    The worker writes its results JSON incrementally, so a crash partway
    through the cell list still recovers what was already finished.
    """
    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        f.write('[]')  # valid JSON for an early-crash read
        out_path = f.name

    ns      = [str(c[0]) for c in cells]
    ks      = [str(c[1]) for c in cells]
    ratios  = [str(c[2]) for c in cells]

    worker_script = os.path.join(current_dir, '_portfolio_worker.py')
    cmd = [
        sys.executable, worker_script,
        '--out', out_path,
        '--solver', solver_name,
        '--n_vals', *ns,
        '--k_vals', *ks,
        '--ratios', *ratios,
        '--n_runs', str(args.n_runs),
        '--max_iter', str(args.max_iter),
        '--tol_abs', str(args.tol_abs),
        '--time_limit', str(args.time_limit),
        '--seed', str(args.seed),
        '--density', str(args.density),
        '--gamma', str(args.gamma),
        '--cell_timeout', str(args.cell_timeout),
    ]
    device = {c().name: c.device for c in ALL_SOLVERS}.get(solver_name, '?')

    def _failed_row(n, k, ratio, reason):
        return dict(n=n, k=k, k_n_ratio=ratio, N=n + k,
                    solver_name=solver_name, device=device,
                    finite=False,
                    mean_ms=float('nan'), std_ms=float('nan'),
                    median_ms=float('nan'), setup_ms=float('nan'),
                    all_times=[], iters=-1, obj=float('nan'),
                    solved=False, status=reason)

    try:
        total_timeout = args.subprocess_timeout * max(len(cells), 1)
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=total_timeout)
        with open(out_path) as f:
            results = json.load(f)
        if proc.returncode != 0:
            done = {(r['n'], r['k']) for r in results}
            tail_err = (proc.stderr or '')[-300:]
            for (n, k, ratio) in cells:
                if (n, k) not in done:
                    results.append(_failed_row(
                        n, k, ratio,
                        f"FAILED: subprocess rc={proc.returncode} "
                        f"stderr={tail_err!r}"))
        return results
    except subprocess.TimeoutExpired:
        try:
            with open(out_path) as f:
                results = json.load(f)
        except (OSError, json.JSONDecodeError):
            results = []
        done = {(r['n'], r['k']) for r in results}
        for (n, k, ratio) in cells:
            if (n, k) not in done:
                results.append(_failed_row(
                    n, k, ratio,
                    f"FAILED: subprocess timeout ({total_timeout:.0f}s)"))
        return results
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Solver selection
# ---------------------------------------------------------------------------

def _solver_classes_for(device: str, names_filter):
    """Pick solver classes by device tag, optionally filtered by name list."""
    if device == 'all':
        classes = available_solvers()
    elif device in ('cpu', 'gpu'):
        classes = available_solvers(device)
    else:
        raise ValueError(f"--device must be cpu|gpu|all, got {device!r}")

    if names_filter:
        wanted = set(names_filter)
        classes = [cls for cls in classes if cls().name in wanted]
        unmatched = wanted - {cls().name for cls in classes}
        if unmatched:
            print(f"WARNING: --solvers {sorted(unmatched)} not available "
                  f"or unknown. Known names: "
                  f"{sorted({c().name for c in ALL_SOLVERS})}")
    return classes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Benchmark portfolio-optimization QP across CPU/GPU solvers.')
    parser.add_argument('--device', choices=['cpu', 'gpu', 'all'],
                        default='all',
                        help='Restrict to CPU solvers, GPU solvers, or both.')
    parser.add_argument('--solvers', nargs='+', default=None,
                        help='Optional whitelist of solver names '
                             '(e.g. cupiqp-sparse osqp). '
                             'Filters within --device selection.')
    parser.add_argument('--n', type=int, nargs='+',
                        default=[100, 1000, 5000, 10000, 15000,
                                 20000, 25000, 30000],
                        help='Sweep over number of assets n. Default '
                             'matches ClarabelBenchmarks.')
    parser.add_argument('--k_n_ratio', type=float, nargs='+',
                        default=[0.1],
                        help='Factor/asset ratios k/n to test '
                             '(default 0.1 -> k = ceil(0.1 n))')
    parser.add_argument('--density', type=float, default=0.3,
                        help='Density of the factor-loading matrix F. '
                             'ClarabelBenchmarks default is 0.3.')
    parser.add_argument('--gamma', type=float, default=1.0,
                        help='Risk-aversion parameter (default 1).')
    parser.add_argument('--seed', type=int, default=271324,
                        help='RNG seed base; the actual numpy seed is '
                             '``seed + n``, matching ClarabelBenchmarks '
                             '``MersenneTwister(271324 + n)``.')
    parser.add_argument('--n_runs', type=int, default=5,
                        help='Timed solves per configuration (excl. warmup).')
    parser.add_argument('--max_iter', type=int, default=200)
    parser.add_argument('--tol_abs', type=float, default=1e-6)
    parser.add_argument('--time_limit', type=float, default=200.0,
                        help='Per-SOLVE wall-clock cap in seconds '
                             '(default 200). One solve exceeding it '
                             'marks the cell FAILED and the sweep '
                             'moves on; gurobi/cuclarabel/cuopt also '
                             'get it as a native solver limit so a '
                             'single solve cannot run away. Pass 0 '
                             'to disable.')
    parser.add_argument('--out_json', type=str, default=None,
                        help='JSON output path (default: ./benchmark_portfolio.json).')
    parser.add_argument('--out_log', type=str, default=None,
                        help='Mirror stdout to this file '
                             '(default: ./benchmark_portfolio.log; pass empty '
                             'string to disable).')
    parser.add_argument('--merge', action='store_true',
                        help='Merge results into --out_json instead of '
                             'overwriting. Existing (n, k, solver_name) '
                             'entries are replaced; the rest are kept.')

    # Isolation knobs.
    parser.add_argument('--subprocess_timeout', type=float, default=900.0,
                        help='Per-cell subprocess timeout in seconds. '
                             'The total subprocess budget for a solver is '
                             'this times the number of cells.')
    parser.add_argument('--cell_timeout', type=float, default=1500.0,
                        help='Per-cell wall-clock budget in seconds inside '
                             'the worker. A cell that exceeds this is '
                             'recorded as FAILED (TIMEOUT) and the sweep '
                             'continues with the next cell. Enforced with '
                             'SIGALRM in the worker, so a cell stuck inside a '
                             'solver C/CUDA call may run past the budget '
                             'until control returns to Python.')

    args = parser.parse_args()

    # Tee stdout into a log file so per-solver lines + summary table land
    # on disk alongside the JSON/PNG. Pass --out_log "" to disable.
    log_path = (
        args.out_log if args.out_log is not None
        else os.path.join(current_dir, 'benchmark_portfolio.log')
    )
    log_fh = open(log_path, 'w', buffering=1) if log_path else None
    if log_fh is not None:
        class _Tee:
            def __init__(self, *streams): self._streams = streams
            def write(self, s):
                for st in self._streams:
                    st.write(s)
            def flush(self):
                for st in self._streams:
                    st.flush()
        sys.stdout = _Tee(sys.__stdout__, log_fh)

    solver_classes = _solver_classes_for(args.device, args.solvers)
    if not solver_classes:
        print("No solvers available for the given selection. Exiting.")
        if log_fh is not None:
            sys.stdout = sys.__stdout__
            log_fh.close()
        return

    print(f"Solvers ({args.device}): "
          f"{[cls().name for cls in solver_classes]}")
    print()

    # Build the full (n, k, ratio) cell list upfront so per-solver
    # subprocesses can iterate it.
    import math
    cells = []
    for ratio in args.k_n_ratio:
        for n in args.n:
            k = max(1, math.ceil(n * ratio))
            cells.append((n, k, ratio))

    results = []
    print(f"Isolation: subprocess per solver "
          f"(cell timeout: {args.cell_timeout:.0f}s)\n")

    def _print_row(name: str, r: dict) -> None:
        head = f"  [n={r['n']:>6} k={r['k']:>5}] {name:>15}  [{r['device']}]"
        if r.get('finite'):
            print(f"{head}  {r['mean_ms']:8.2f} ± {r['std_ms']:.2f} ms  "
                  f"setup={r['setup_ms']:7.2f} ms  "
                  f"iter={r['iters']:>3}  obj={r['obj']:.6e}  "
                  f"{'OK' if r['solved'] else 'NOT_SOLVED'} "
                  f"({r['status']})")
        else:
            print(f"{head}  {r['status']}")

    # Per-solver subprocess: outer = solver. JIT-heavy backends
    # (cuClarabel's Julia startup, cuPIQP's warp tile-kernel compile)
    # pay their one-time cost once per solver instead of once per
    # cell. Per-cell timeout still applies inside the worker.
    for cls in solver_classes:
        name = cls().name
        print(f"{'=' * 70}\nSolver: {name}\n{'=' * 70}")
        solver_results = _run_solver_subprocess(name, cells, args)
        order = {(n, k): i for i, (n, k, _) in enumerate(cells)}
        solver_results.sort(
            key=lambda r: order.get((r.get('n'), r.get('k')),
                                    len(order)))
        for r in solver_results:
            _print_row(name, r)
            results.append(r)

    # ---- Summary table ----
    print(f"\n{'=' * 100}")
    print(f"Summary (mean ± std over {args.n_runs} runs)")
    print('=' * 100)
    print(f"{'n':>6} {'k':>5} {'N':>7} {'solver':>16} {'dev':>4}  "
          f"{'mean ± std (ms)':>20} {'iter':>5}  {'obj':>13}")
    print('-' * 100)
    for r in results:
        if r['finite']:
            t_str = f"{r['mean_ms']:8.2f} ± {r['std_ms']:.2f}"
            obj_str = f"{r['obj']:.4e}"
        else:
            t_str = 'FAILED'
            obj_str = 'N/A'
        print(f"{r['n']:>6d} {r['k']:>5d} {r['N']:>7d} "
              f"{r['solver_name']:>16} {r['device']:>4}  "
              f"{t_str:>20} {r['iters']:>5d}  {obj_str:>13}")

    # ---- Save JSON ----
    json_path = args.out_json or os.path.join(current_dir, 'benchmark_portfolio.json')
    os.makedirs(os.path.dirname(json_path) or '.', exist_ok=True)

    if args.merge and os.path.exists(json_path):
        with open(json_path) as f:
            existing = json.load(f)
        new_keys = {(r['n'], r['k'], r['solver_name']) for r in results}
        kept = [r for r in existing
                if (r['n'], r['k'], r['solver_name']) not in new_keys]
        merged = kept + results
        merged.sort(key=lambda r: (r['n'], r['k'], r['solver_name']))
        n_replaced = len(existing) - len(kept)
        n_added = len(results) - n_replaced
        with open(json_path, 'w') as f:
            json.dump(merged, f, indent=2)
        print(f"\nMerged into {json_path}: replaced {n_replaced} existing "
              f"entries, added {n_added} new ones (total: {len(merged)}).")
    else:
        if args.merge:
            print(f"\n[--merge requested but {json_path} does not exist; "
                  f"writing a fresh file]")
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {json_path}")

    print(f"To plot:  python {os.path.join(current_dir, 'plot_results.py')} "
          f"--in {json_path}")

    if log_fh is not None:
        print(f"Log saved to {log_path}")
        sys.stdout = sys.__stdout__
        log_fh.close()


if __name__ == '__main__':
    main()
