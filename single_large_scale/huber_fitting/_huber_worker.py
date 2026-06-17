"""Internal subprocess worker for ``benchmark_huber.py``.

This module is NOT meant to be run by hand. ``benchmark_huber.py`` spawns
one instance of it per solver via ``subprocess`` so that each GPU solver
stack (cuPIQP, cuOpt/cuDF/RMM, cuClarabel/Julia, ...) runs in its own
fresh, short-lived interpreter. That isolation is what keeps one solver's
CUDA state from corrupting the next solver's; see the note at the top of
``benchmark_huber.py``.

The worker runs a single solver across a list of (m, n, ratio) cells,
applies a per-cell SIGALRM timeout, and writes incremental JSON results to
``--out`` after every cell so the parent can recover partial results if the
process is killed or times out.
"""

import sys
import os
import json
import argparse
import signal

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
sys.path.insert(0, current_dir)

from single_solver_interface import SingleQPResult, ALL_SOLVERS
from huber_problem import generate_huber_problem


def run_one_instance(data, solver_name, args) -> dict:
    """Run ``solver_name`` on one SingleQPData instance, return a result dict.

    Problem-agnostic: it does not know how ``data`` was built, only that it is
    a SingleQPData. Any problem-specific metadata (e.g. Huber's m and n) is
    attached by the caller. Only one solver is invoked per worker process, so
    no GPU state can bleed between solvers. Any solver failure is caught and
    reported as a ``finite=False`` row rather than raised, so a single bad
    instance never aborts the sweep.
    """
    classes = {cls().name: cls for cls in ALL_SOLVERS}
    cls = classes.get(solver_name)
    if cls is None:
        raise KeyError(f"unknown solver: {solver_name!r}")

    common = dict(
        N=data.n, nnz_P=int(data.P.nnz), nnz_A=int(data.A.nnz),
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


def main():
    parser = argparse.ArgumentParser(
        description='Internal worker for benchmark_huber.py. Runs one solver '
                    'across a list of (m, n, ratio) cells in an isolated '
                    'process. Not meant to be invoked by hand.')
    parser.add_argument('--out', required=True,
                        help='JSON path to write incremental results to.')
    parser.add_argument('--solver', required=True,
                        help='Name of the single solver to run.')
    parser.add_argument('--m_vals', type=int, nargs='+', required=True,
                        help='m values, one per cell (zipped with --n_vals '
                             'and --ratios).')
    parser.add_argument('--n_vals', type=int, nargs='+', required=True,
                        help='n values, one per cell.')
    parser.add_argument('--ratios', type=float, nargs='+', required=True,
                        help='m/n ratios, one per cell.')
    parser.add_argument('--n_runs', type=int, default=5)
    parser.add_argument('--max_iter', type=int, default=200)
    parser.add_argument('--tol_abs', type=float, default=1e-6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--density', type=float, default=0.125)
    parser.add_argument('--outlier_frac', type=float, default=0.05)
    parser.add_argument('--cell_timeout', type=float, default=150.0,
                        help='Per-cell wall-clock budget in seconds. A cell '
                             'that exceeds this is recorded as '
                             'FAILED (TIMEOUT) and the sweep continues.')
    args = parser.parse_args()

    # Per-cell timeout uses SIGALRM (NOT a daemon thread); the thread variant
    # turned out to break cuPIQP -- see the comments in
    # benchmark_portfolio.py. SIGALRM keeps everything in the main thread at
    # the cost of not preempting C-extension code.
    cells = list(zip(args.m_vals, args.n_vals, args.ratios))
    accumulated: list = []

    class _CellTimeout(Exception):
        pass

    def _alarm_handler(signum, frame):
        # signum / frame are required by the signal handler signature but
        # unused; del them so linters don't flag them as dead parameters.
        del signum, frame
        raise _CellTimeout

    signal.signal(signal.SIGALRM, _alarm_handler)
    for m, n, ratio in cells:
        # Huber-specific metadata; run_one_instance stays problem-agnostic, so
        # m / n / ratio are attached here rather than inside it.
        meta = dict(m=m, n=n, m_n_ratio=ratio)
        signal.alarm(int(args.cell_timeout))
        try:
            data = generate_huber_problem(
                m=m, n=n, seed=args.seed,
                density=args.density,
                outlier_frac=args.outlier_frac,
            )
            row = run_one_instance(data, args.solver, args)
        except _CellTimeout:
            device = ({c().name: c.device for c in ALL_SOLVERS}
                      .get(args.solver, '?'))
            row = dict(N=n + 3 * m,
                       solver_name=args.solver, device=device,
                       finite=False,
                       mean_ms=float('nan'), std_ms=float('nan'),
                       median_ms=float('nan'), setup_ms=float('nan'),
                       all_times=[], iters=-1, obj=float('nan'),
                       solved=False,
                       status=f'FAILED: cell timeout '
                              f'({args.cell_timeout:.0f}s)')
        finally:
            signal.alarm(0)
        accumulated.append({**meta, **row})
        # Rewrite after every cell so the parent can salvage partial results
        # if this process is killed or times out mid-sweep.
        with open(args.out, 'w') as f:
            json.dump(accumulated, f)


if __name__ == '__main__':
    main()
