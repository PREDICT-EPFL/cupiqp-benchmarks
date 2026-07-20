"""Benchmark Chain-Mass OCP across the unified single-QP solver interface.

Linearised chain-of-masses MPC with quadratic stage cost and box bounds on
state and input. Built from ``chain_mass_problem.ChainMassOCPProblem``
(vendored alongside this script), which generates the sparse problem

    min   1/2 z^T P z + c^T z
    s.t.  A_eq z = b_eq                    (dynamics + initial condition)
          h_l <= A_ineq z <= h_u           (input-rate constraints)
          x_l <= z <= x_u                  (state / input box bounds)

with z = [x_0; u_0; x_1; u_1; ...; x_N]; total dim = N*(nx+nu) + nx, where
nx = 2*M and nu = M-1 (M masses, N stages).

This script sweeps over (M, N) and runs every solver registered in
``large_scale_problems/single_solver_interface.py``. Use ``--device`` to pick
{cpu, gpu, all}. Results are written to a JSON file; plot with the
companion ``plot_results.py``.

Usage:
    python benchmark_chain_mass.py
    python benchmark_chain_mass.py --device gpu
    python benchmark_chain_mass.py --num_masses 20 --horizon 100 200 400
    python benchmark_chain_mass.py --solvers cupiqp-sparse cuclarabel
    python plot_results.py                          # plot the saved JSON
"""

import sys
import os
import json
import argparse
import subprocess
import tempfile

import numpy as np
import scipy.sparse as sp

current_dir = os.path.dirname(os.path.abspath(__file__))
# large_scale_problems/ — holds single_solver_interface.py; current_dir holds
# the vendored chain_mass_problem/ package.
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
sys.path.insert(0, current_dir)

from single_solver_interface import (
    SingleQPData,
    SingleQPResult,
    available_solvers,
    OsqpSolver,
    PiqpSparseSolver,
    ClarabelSolver,
    HpipmSolver,
    QpalmSolver,
    CyqloneSolver,
    GurobiSolver,
    CupiqpSparseSolver,
    CupiqpMultistageSolver,
    CuClarabelSolver,
    CuoptSolver,
)
from chain_mass_problem.chain_mass_ocp_problem import ChainMassOCPProblem

ALL_SOLVERS = [
    # OsqpSolver,
    PiqpSparseSolver,
    ClarabelSolver,
    HpipmSolver,
    QpalmSolver,
    CyqloneSolver,
    GurobiSolver,
    CupiqpSparseSolver,
    CupiqpMultistageSolver,
    CuClarabelSolver,
    CuoptSolver,
]

# NOTE on subprocess isolation
# ----------------------------
# Running cupy + cuopt (cuDF underneath) + juliacall+CUDA.jl + moreau+torch
# in the same Python process eventually corrupts the shared CUDA state and
# trips an illegal-memory-access in cuDF (``to_arrow_device.cu``). The
# symptom is consistent across long sweeps; the root cause is the
# overlapping CUDA memory-pool / context management between the different
# GPU libraries. To dodge it cleanly, each (M, N, solver) cell is run in
# its own short-lived Python subprocess that exits before the next one
# starts. Pass ``--inproc`` to opt out of the subprocess wrapper (useful
# for debugging a single config in a notebook).


# ---------------------------------------------------------------------------
# Problem generation
# ---------------------------------------------------------------------------

def generate_chain_mass_problem(M, N, use_u_diff_cost=True,
                                use_u_diff_constr=True,
                                seed=0) -> SingleQPData:
    """Build the chain-mass OCP as a flat sparse QP for the single-QP interface.

    Parameters
    ----------
    M : int
        Number of masses (state dim = 2*M, control dim = M-1).
    N : int
        Prediction horizon (number of stages).
    use_u_diff_cost : bool
        If True, include cost penalising consecutive input differences
        (introduces off-diagonal blocks in P).
    use_u_diff_constr : bool
        If True, include explicit linear-inequality constraints on
        consecutive input differences (populates A_ineq).
    seed : int
        Seed for the randomised initial condition.

    Returns
    -------
    SingleQPData with sparse P, A_eq, A_ineq and dense vectors. A_ineq may
    have zero rows when use_u_diff_constr=False — in that case the (G, h_l,
    h_u) triple is omitted from the SingleQPData.
    """
    # Make problem generation reproducible despite ChainMassOCPProblem's
    # internal randomize_x0=True default.
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        ocp = ChainMassOCPProblem(
            M=M, N=N,
            randomize_x0=False,           # fixed x0 = ones(nx)
            use_u_diff_cost=use_u_diff_cost,
            use_u_diff_constr=use_u_diff_constr,
        )
    finally:
        np.random.set_state(rng_state)

    kwargs = dict(
        P=sp.csc_matrix(ocp.P),
        c=np.asarray(ocp.c, dtype=np.float64),
        A=sp.csc_matrix(ocp.Aeq),
        b=np.asarray(ocp.beq, dtype=np.float64),
        x_l=np.asarray(ocp.xlb, dtype=np.float64),
        x_u=np.asarray(ocp.xub, dtype=np.float64),
    )
    if ocp.Aineq.shape[0] > 0:
        kwargs.update(
            G=sp.csc_matrix(ocp.Aineq),
            h_l=np.asarray(ocp.bineq_lb, dtype=np.float64),
            h_u=np.asarray(ocp.bineq_ub, dtype=np.float64),
        )

    # Attach the OCPProblem instance itself. OCP-aware solvers
    # (``hpipm``, ``cyqlone``, ``cupiqp-multistage``) read the stagewise
    # block matrices off it directly:
    #   - ``cupiqp-multistage`` consumes the block-structured ``ms_*``
    #     attributes (``BlockTridiagMat`` / ``BlockBidiagMat`` /
    #     ``BlockVec`` instances, GPU-resident);
    #   - ``hpipm`` and ``cyqlone`` consume the raw OCP attributes
    #     (``A, B, Q, R, S, QN, x0, ul, uu, C, D, gl, gu``).
    # Flat-QP solvers ignore this field.
    kwargs['ocp'] = ocp
    return SingleQPData(**kwargs)


# ---------------------------------------------------------------------------
# Solver selection
# ---------------------------------------------------------------------------

def _run_one_cell_inproc(M, N, solver_name, args) -> dict:
    """Generate the (M, N) problem, run ``solver_name``, return a result dict.

    Called from both the in-process path (``--inproc``) and the subprocess
    worker path (``--worker``). Only one solver is invoked per call, so the
    GPU state has no chance to bleed between solvers.
    """
    # Pick the solver class by name from the available registry.
    classes = {cls().name: cls for cls in ALL_SOLVERS}
    cls = classes.get(solver_name)
    if cls is None:
        raise KeyError(f"unknown solver: {solver_name!r}")

    nx, nu = 2 * M, M - 1
    dim = N * (nx + nu) + nx

    data = generate_chain_mass_problem(
        M=M, N=N,
        use_u_diff_cost=not args.no_u_diff_cost,
        use_u_diff_constr=not args.no_u_diff_constr,
        seed=args.seed,
    )

    common = dict(
        M=M, N=N, dim=dim,
        nnz_P=int(data.P.nnz), nnz_A=int(data.A.nnz),
        nnz_G=int(data.G.nnz) if data.G is not None else 0,
        solver_name=solver_name, device=cls.device,
    )

    try:
        solver = cls(tol_abs=args.tol_abs, max_iter=args.max_iter)
        res: SingleQPResult = solver.benchmark(data, n_repeats=args.n_runs)
        t_mean = float(np.mean(res.solve_times_all))
        t_std = float(np.std(res.solve_times_all))
        return dict(common,
                    finite=True,
                    mean_ms=t_mean, std_ms=t_std,
                    median_ms=res.solve_time_ms,
                    setup_ms=res.setup_time_ms,
                    all_times=res.solve_times_all,
                    iters=res.n_iter, obj=res.obj,
                    solved=res.solved, status=res.status)
    except Exception as e:
        return dict(common,
                    finite=False,
                    mean_ms=float('nan'), std_ms=float('nan'),
                    median_ms=float('nan'), setup_ms=float('nan'),
                    all_times=[], iters=-1, obj=float('nan'),
                    solved=False,
                    status=f'FAILED: {type(e).__name__}: {e}')


def _run_one_cell_subprocess(M, N, solver_name, args) -> dict:
    """Spawn ``python benchmark_chain_mass.py --worker ...`` for one cell.

    Each subprocess imports CUDA libraries fresh, runs exactly one solver,
    dumps its result to a temp JSON, and exits. The parent reads the JSON
    and returns it. This sidesteps the cross-library CUDA-state corruption
    that hits long in-process sweeps.
    """
    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        out_path = f.name

    cmd = [
        sys.executable, os.path.abspath(__file__),
        '--worker',
        '--worker_out', out_path,
        '--worker_M', str(M),
        '--worker_N', str(N),
        '--worker_solver', solver_name,
        '--n_runs', str(args.n_runs),
        '--max_iter', str(args.max_iter),
        '--tol_abs', str(args.tol_abs),
        '--seed', str(args.seed),
    ]
    if args.no_u_diff_cost:
        cmd.append('--no_u_diff_cost')
    if args.no_u_diff_constr:
        cmd.append('--no_u_diff_constr')

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=args.subprocess_timeout)
        if proc.returncode != 0:
            return dict(M=M, N=N, dim=N * (2 * M + (M - 1)) + 2 * M,
                        solver_name=solver_name,
                        device=({c().name: c.device for c in ALL_SOLVERS}
                                .get(solver_name, '?')),
                        finite=False,
                        mean_ms=float('nan'), std_ms=float('nan'),
                        median_ms=float('nan'), setup_ms=float('nan'),
                        all_times=[], iters=-1, obj=float('nan'),
                        solved=False,
                        status=f'FAILED: subprocess rc={proc.returncode} '
                               f'stderr={proc.stderr[-300:]!r}')
        with open(out_path) as f:
            return json.load(f)
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass


def _solver_classes_for(device: str, names_filter):
    """Pick solver classes by device tag, optionally filtered by name list.

    ``available_solvers()`` returns everything registered in the interface
    module's global registry — including solvers (e.g. ``osqp``) that this
    benchmark intentionally excludes from its local ``ALL_SOLVERS``. We
    intersect against the local list so the per-cell runner (which looks
    classes up in ``ALL_SOLVERS`` by name) and the selector agree.
    """
    if device == 'all':
        classes = available_solvers()
    elif device in ('cpu', 'gpu'):
        classes = available_solvers(device)
    else:
        raise ValueError(f"--device must be cpu|gpu|all, got {device!r}")

    classes = [cls for cls in classes if cls in ALL_SOLVERS]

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
        description='Benchmark Chain-Mass OCP across CPU/GPU solvers.')
    parser.add_argument('--device', choices=['cpu', 'gpu', 'all'],
                        default='all',
                        help='Restrict to CPU solvers, GPU solvers, or both.')
    parser.add_argument('--solvers', nargs='+', default=None,
                        help='Optional whitelist of solver names '
                             '(e.g. cupiqp-sparse osqp). '
                             'Filters within --device selection.')
    parser.add_argument('--num_masses', type=int, nargs='+', default=[10],
                        help='Sweep over number of masses M.')
    parser.add_argument('--horizon', type=int, nargs='+',
                        # default=[*range(100, 800 + 1, 100)],
                        default=[int(2**i) for i in range(3, 12, 1)],
                        # default=[int(2**i) for i in range(3, 7, 1)],
                        help='Sweep over horizon length N.')
    parser.add_argument('--no_u_diff_cost', action='store_true',
                        help='Disable input-rate cost term '
                             '(default: enabled).')
    parser.add_argument('--no_u_diff_constr', action='store_true',
                        help='Disable input-rate inequality constraints '
                             '(default: enabled).')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_runs', type=int, default=5,
                        help='Timed solves per configuration (excl. warmup).')
    parser.add_argument('--max_iter', type=int, default=250)
    parser.add_argument('--tol_abs', type=float, default=1e-6)
    parser.add_argument('--out_json', type=str, default=None,
                        help='JSON output path. Default is '
                             '``./results/benchmark_chain_mass_M<...>_N<...>.json`` '
                             'with the M / N sweep range encoded in the '
                             'filename (e.g. ``..._M10_N8-1024.json``). '
                             'Plot the JSON afterwards with '
                             '``python plot_results.py``.')
    parser.add_argument('--out_log', type=str, default=None,
                        help='Mirror stdout to this file. Default matches '
                             '``--out_json`` with a ``.log`` extension. '
                             'Pass empty string to disable.')
    parser.add_argument('--merge', action='store_true',
                        help='Merge results into --out_json instead of '
                             'overwriting. Existing entries matching '
                             '(M, N, solver_name) are replaced; the rest '
                             'are kept untouched. Use this to re-run a '
                             'subset of solvers (e.g. just --solvers osqp) '
                             'without losing the others. The log file '
                             'defaults to ``<out_json>.<solvers>.log`` in '
                             'merge mode so the original log is preserved.')

    # Isolation knobs.
    parser.add_argument('--inproc', action='store_true',
                        help='Run all cells in the parent process. Default '
                             'is to subprocess-isolate each (M, N, solver) '
                             'cell to dodge cross-library CUDA-state '
                             'corruption (cupy + cuopt/cuDF + juliacall + '
                             'moreau/torch in one process eventually '
                             'crashes with CUDA_ERROR_ILLEGAL_ADDRESS).')
    parser.add_argument('--subprocess_timeout', type=float, default=900.0,
                        help='Per-cell subprocess timeout in seconds.')

    # Worker mode — internal, used by the subprocess wrapper. The parent
    # script never sets these by hand.
    parser.add_argument('--worker', action='store_true',
                        help=argparse.SUPPRESS)
    parser.add_argument('--worker_out', type=str, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument('--worker_M', type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument('--worker_N', type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument('--worker_solver', type=str, default=None,
                        help=argparse.SUPPRESS)

    args = parser.parse_args()

    # Worker mode: do one cell, write JSON, exit. No log file, no plot.
    if args.worker:
        result = _run_one_cell_inproc(
            args.worker_M, args.worker_N, args.worker_solver, args)
        with open(args.worker_out, 'w') as f:
            json.dump(result, f)
        return

    # Tee stdout into a log file so per-solver lines + summary table land
    # on disk alongside the JSON. Pass --out_log "" to disable. In merge
    # mode the default log path is suffixed with the solver list so the
    # original full-sweep log isn't clobbered.
    results_dir = os.path.join(current_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Build a ``_M<...>_N<...>`` suffix from the sweep arguments so the
    # default output filenames advertise which (M, N) range produced
    # them, e.g. ``benchmark_chain_mass_M10_N8-1024.json``. Single
    # values stay un-hyphenated (``M10``); lists collapse to
    # ``<min>-<max>`` for compactness.
    def _fmt(vals):
        if len(vals) == 1:
            return f'{vals[0]}'
        return f'{min(vals)}-{max(vals)}'
    sweep_suffix = f"M{_fmt(args.num_masses)}_N{_fmt(args.horizon)}"

    if args.out_log is not None:
        log_path = args.out_log
    elif args.merge and args.solvers:
        suffix = '_'.join(s.replace('/', '_') for s in args.solvers)
        log_path = os.path.join(
            results_dir,
            f'benchmark_chain_mass_{sweep_suffix}.{suffix}.log')
    else:
        log_path = os.path.join(
            results_dir, f'benchmark_chain_mass_{sweep_suffix}.log')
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

    results = []
    runner = _run_one_cell_inproc if args.inproc else _run_one_cell_subprocess
    print(f"Cell isolation: {'in-process' if args.inproc else 'subprocess'}\n")

    for M in args.num_masses:
        for N in args.horizon:
            nx, nu = 2 * M, M - 1
            dim = N * (nx + nu) + nx

            print(f"{'=' * 70}")
            print(f"M={M}, N={N}  "
                  f"(n={dim}, n_eq={N * nx}, n_ineq={(N - 1) * nu})")
            print('=' * 70)

            for cls in solver_classes:
                name = cls().name
                r = runner(M, N, name, args)
                if r['finite']:
                    print(f"  {name:>15}  [{r['device']}]  "
                          f"{r['mean_ms']:8.2f} ± {r['std_ms']:.2f} ms  "
                          f"setup={r['setup_ms']:7.2f} ms  "
                          f"iter={r['iters']:>3}  "
                          f"obj={r['obj']:.6e}  "
                          f"{'OK' if r['solved'] else 'NOT_SOLVED'} "
                          f"({r['status']})")
                else:
                    print(f"  {name:>15}  [{r['device']}]  "
                          f"{r['status']}")
                results.append(r)

    # ---- Summary table ----
    print(f"\n{'=' * 100}")
    print(f"Summary (mean ± std over {args.n_runs} runs)")
    print('=' * 100)
    print(f"{'M':>4} {'N':>6} {'dim':>8} {'solver':>16} {'dev':>4}  "
          f"{'mean ± std (ms)':>20} {'iter':>5}  {'obj':>13}")
    print('-' * 100)
    for r in results:
        if r['finite']:
            t_str = f"{r['mean_ms']:8.2f} ± {r['std_ms']:.2f}"
            obj_str = f"{r['obj']:.4e}"
        else:
            t_str = 'FAILED'
            obj_str = 'N/A'
        print(f"{r['M']:>4d} {r['N']:>6d} {r['dim']:>8d} "
              f"{r['solver_name']:>16} {r['device']:>4}  "
              f"{t_str:>20} {r['iters']:>5d}  {obj_str:>13}")

    # ---- Save JSON ----
    json_path = args.out_json or os.path.join(
        results_dir, f'benchmark_chain_mass_{sweep_suffix}.json')
    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    if args.merge and os.path.exists(json_path):
        with open(json_path) as f:
            existing = json.load(f)
        # Anything in ``results`` overrides the matching (M, N, solver) row.
        new_keys = {(r['M'], r['N'], r['solver_name']) for r in results}
        kept = [r for r in existing
                if (r['M'], r['N'], r['solver_name']) not in new_keys]
        merged = kept + results
        merged.sort(key=lambda r: (r['M'], r['N'], r['solver_name']))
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
