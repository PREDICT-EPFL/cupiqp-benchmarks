"""Batched inverse kinematics benchmark on QPs recorded from real motion data.

Solves batches of the recorded QPs of each robot (Franka from DROID, two ALOHA arms, Unitree
G1, Talos and G1 with hands from retargeted LAFAN1) as ONE batch with each solver, in float64, for a
range of batch sizes, and reports the total wall time of one batched solve.
Generate the data first with ``benchmarks/ik/generate_data.sh``; a batch of B
problems is B evenly spaced QPs of the recording.

Solvers (see ``solver_interface``): cuPIQP dense / sparse, Moreau, qpax on the
GPU and PIQP on CPU cores (``piqp-omp-dense`` / ``piqp-omp-sparse``: C++ with
OpenMP, see ``solver_interface/cpu_solvers/piqp_batched``). The tolerances are ``eps_abs`` = 1e-6 and ``eps_rel`` = 1e-7 (``ik_data.PAPER_TOL`` / ``TOL_REL``) and at most
100 iterations for every solver unless ``--tol`` / ``--max-iter`` are given; qpax runs at 1e-4 (``QPAX_TOL``:
it has only an absolute tolerance and does not converge to 1e-6 on the larger sets). The ``tol`` column shows what was used.

PIQP runs on ``--piqp-threads`` OpenMP threads, or pinned one per core on the cores
given by ``--piqp-cpus`` (e.g. the efficiency cores 8-15).

Each solver runs in its own process; ``--python SOLVER=PATH`` runs one with another Python interpreter.

Besides the time, each row shows the number of problems the solver reports as
solved, the worst constraint violation, and the largest relative objective
difference to the recorded reference solution (daqp).

Timing statistics. Every solve is timed after a warm-up (see
``QPSolverInterface.benchmark``). Each row of the JSON holds ``total_ms`` (the
median over the timed solves of one run) and the spread of those solves:
``mean_ms``, ``std_ms``, ``min_ms``, ``p25_ms``, ``p75_ms``, ``max_ms`` and
``n_timed``. The whole sweep is repeated ``--runs`` times (default 2, solvers
interleaved), because a run can be slowed down by other load on the machine,
which only ever makes a solver slower; each row keeps the run with the lowest
median, and ``run_medians_ms`` lists the median of every run so a large
disagreement between runs is visible.

    python benchmarks/ik/run_ik_benchmark.py --json ik_scaling.json          # -> benchmarks/ik/results/
    python benchmarks/ik/run_ik_benchmark.py --robots franka_droid --batch-sizes 64 1024 --solvers cupiqp-dense piqp-omp-dense
    python benchmarks/ik/run_ik_benchmark.py --piqp-cpus 8-15

Plot the JSON with ``plot_ik_scaling.py``. Results of this task live in ``benchmarks/ik/results/``.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

QPAX_TOL = 1e-4         # qpax (absolute tolerance only) is run at this tolerance: it does not converge to 1e-6 on the larger sets
QPAX_MAX_ITER = 100     # and with this iteration limit (the other solvers use --max-iter)
DEFAULT_SOLVERS = ["cupiqp-dense", "cupiqp-sparse", "moreau", "qpax", "piqp-omp-dense", "piqp-omp-sparse"]
DEFAULT_ROBOTS = ["franka_droid", "aloha_tape", "g1", "talos", "g1_hands", "g1_wbc"]
DEFAULT_BATCH_SIZES = [128, 256, 512, 1024, 2048, 4096]


def resolve_json(path):
    """A bare file name goes to the ``results/`` folder next to this script; any other path is kept."""
    if path and os.path.dirname(path) == "":
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", path)
    return path


def worker_env(solver):
    """Environment of a worker process: spin-waiting OpenMP threads for PIQP."""
    env = dict(os.environ)
    if solver.partition(":")[0].startswith("piqp"):
        # Spin-wait between solves. With the default policy the OpenMP threads of the CPU baseline go to sleep between
        # two timed solves of about a millisecond, and waking a performance core costs 0.2-0.4 ms, which shows up as
        # random bumps in the time per problem. Spinning is also the strongest CPU baseline.
        env.setdefault("OMP_WAIT_POLICY", "ACTIVE")
    return env


def parse_cpus(spec):
    """Core ids from a string such as ``8-15`` or ``0,2,4-7``."""
    cpus = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus += list(range(int(lo), int(hi or lo) + 1))
    return cpus


def worker_main(args):
    from ik_data import load_ik_qps, PAPER_TOL, TOL_REL
    from solver_interface import load_solver

    name, _, dtype = args.worker.partition(":")
    for robot in args.robots:
        for B in args.batch_sizes:
            data, _ = load_ik_qps(robot, args.form, B)
            tol = args.tol or PAPER_TOL[robot]
            kwargs = dict(tol_abs=tol, tol_rel=TOL_REL, max_iter=args.max_iter)
            if dtype:
                kwargs["dtype"] = dtype
                if args.tol is None and dtype == "float32":
                    kwargs["tol_abs"] = max(tol, 1e-4)      # 1e-5 is not reachable in single precision
            if name == "qpax":
                kwargs["max_iter"] = QPAX_MAX_ITER
                kwargs["relax_to"] = None                                   # fixed tolerance, no fallback
                if args.tol is None:
                    kwargs["tol_abs"] = QPAX_TOL
            if name.startswith("moreau"):
                kwargs["separate_rel_tol"] = True                           # Moreau's *_rel fields get TOL_REL
            if name.startswith("piqp"):
                if args.piqp_dynamic:
                    kwargs["dynamic_chunk"] = args.piqp_dynamic
                if args.piqp_cpus:
                    kwargs["cpus"] = parse_cpus(args.piqp_cpus)
                else:
                    kwargs["num_threads"] = args.piqp_threads
            if name.startswith("moreau") and robot == "g1_wbc":                       # Moreau gets the sparsity pattern of the WBC QP
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wbc"))
                from wbc_data import as_sparse
                data = as_sparse(data)
            result = load_solver(name)(**kwargs).benchmark(data, n_repeats=args.repeats)
            np.savez(os.path.join(args.out, f"{args.worker.replace(':', '-')}_{robot}_{B}_r{args.run}.npz"),
                     x=result.x, t=result.total_time_ms, times=result.total_times_all,
                     solved=result.n_solved, iters=result.n_iter_max, tol=result.tol_used, info=result.info)
            print(f"[{args.worker}] {robot} B={B}: {result.total_time_ms:.2f} ms", flush=True)


def driver_main(args):
    from ik_data import load_ik_qps
    from qp_utils import objective, max_violation

    pythons = {s: sys.executable for s in args.solvers}
    base = lambda spec: spec.partition(":")[0]
    for item in args.python:
        name, path = item.split("=", 1)
        for spec in args.solvers:
            if base(spec).startswith(name):
                pythons[spec] = os.path.expanduser(path)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        ok = {}
        for run in range(args.runs):
            for s in args.solvers:
                cmd = [pythons[s], os.path.abspath(__file__), "--worker", s, "--out", tmp, "--run", str(run),
                       "--robots", *args.robots, "--batch-sizes", *map(str, args.batch_sizes),
                       "--form", args.form, "--repeats", str(args.repeats), "--max-iter", str(args.max_iter)]
                if args.tol:
                    cmd += ["--tol", str(args.tol)]
                if args.piqp_threads:
                    cmd += ["--piqp-threads", str(args.piqp_threads)]
                if args.piqp_cpus:
                    cmd += ["--piqp-cpus", args.piqp_cpus]
                if args.piqp_dynamic:
                    cmd += ["--piqp-dynamic", str(args.piqp_dynamic)]
                ok[(s, run)] = subprocess.run(cmd, env=worker_env(s)).returncode == 0
                if not ok[(s, run)]:
                    print(f"{s} (run {run}): worker failed", file=sys.stderr)

        print(f"\n{'robot':12s} {'n':>3s} {'B':>5s} {'solver':22s} {'median ms':>9s} {'std ms':>8s} {'solved':>11s} "
              f"{'tol':>6s} {'max viol':>9s} {'|dobj|':>9s}")
        for robot in args.robots:
            for B in args.batch_sizes:
                data, ref = load_ik_qps(robot, args.form, B)
                obj_ref = objective(data, ref)
                for s in args.solvers:
                    paths = [os.path.join(tmp, f"{s.replace(':', '-')}_{robot}_{B}_r{run}.npz") for run in range(args.runs)]
                    runs = [np.load(p) for p in paths if os.path.exists(p)]
                    if not runs:
                        continue
                    run_medians = [float(q["t"]) for q in runs]
                    r = runs[int(np.argmin(run_medians))]           # the least disturbed run
                    times = np.asarray(r["times"], dtype=float)
                    x = r["x"]
                    dobj = float(np.max(np.abs(objective(data, x) - obj_ref) / (1 + np.abs(obj_ref))))
                    row = dict(robot=robot, n=data.n, B=B, solver=s, total_ms=float(r["t"]),
                               mean_ms=float(times.mean()), std_ms=float(times.std(ddof=1)) if len(times) > 1 else 0.0,
                               min_ms=float(times.min()), p25_ms=float(np.percentile(times, 25)),
                               p75_ms=float(np.percentile(times, 75)), max_ms=float(times.max()),
                               n_timed=int(len(times)), run_medians_ms=run_medians,
                               solved=int(r["solved"]), tol=float(r["tol"]),
                               max_violation=max_violation(data, x), rel_obj_diff_vs_daqp=dobj,
                               iters_max=int(r["iters"]), info=str(r["info"]))
                    rows.append(row)
                    print(f"{robot:12s} {data.n:3d} {B:5d} {s:22s} {row['total_ms']:9.2f} {row['std_ms']:8.2f} "
                          f"{row['solved']:5d}/{B:<5d} {row['tol']:6.0e} {row['max_violation']:9.1e} {dobj:9.1e}")
            print()

    print("Total time (ms) of one batched solve:")
    for robot in args.robots:
        print(f"\n{robot}\n{'B':>6s} " + " ".join(f"{s:>22s}" for s in args.solvers))
        for B in args.batch_sizes:
            cells = []
            for s in args.solvers:
                t = next((r["total_ms"] for r in rows if r["robot"] == robot and r["solver"] == s and r["B"] == B), None)
                cells.append(f"{t:22.2f}" if t is not None else f"{'-':>22s}")
            print(f"{B:6d} " + " ".join(cells))
    if args.json:
        out = resolve_json(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nwrote {out}")


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--robots", nargs="+", default=DEFAULT_ROBOTS)
    ap.add_argument("--solvers", nargs="+", default=DEFAULT_SOLVERS, metavar="SOLVER[:DTYPE]",
                    help="solvers to run, optionally with a precision, e.g. cupiqp-dense:float32 "
                         f"(float64 by default); choices: {', '.join(DEFAULT_SOLVERS)}")
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES,
                    help="problems per batch (at most the number of recorded QPs, 16384 or 20000)")
    ap.add_argument("--form", default="bounds", choices=["bounds", "G"],
                    help="joint limits as variable bounds (merged) or as rows G dq <= h")
    ap.add_argument("--repeats", type=int, default=20, help="minimum number of timed solves per run")
    ap.add_argument("--runs", type=int, default=2,
                    help="repeat the whole sweep this many times and keep the fastest run per row (default: 2)")
    ap.add_argument("--tol", type=float, default=None, help="eps_abs (default: 1e-6, see ik_data.PAPER_TOL)")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--piqp-threads", type=int, default=8, help="PIQP OpenMP threads (default: 8)")
    ap.add_argument("--piqp-dynamic", type=int, default=0, metavar="CHUNK",
                    help="PIQP: dynamic OpenMP schedule with this chunk size instead of static chunks (default: static)")
    ap.add_argument("--piqp-cpus", default=None, metavar="LIST",
                    help="pin one PIQP thread to each listed core, e.g. 8-15 (overrides --piqp-threads)")
    ap.add_argument("--python", nargs="*", default=[], metavar="SOLVER=PATH",
                    help="interpreter for a solver, e.g. moreau=/path/to/env/bin/python")
    ap.add_argument("--json", default=None, help="write the rows here; a bare file name goes to benchmarks/ik/results/")
    ap.add_argument("--worker", default=None)       # internal
    ap.add_argument("--run", type=int, default=0)   # internal
    ap.add_argument("--out", default=None)          # internal
    return ap.parse_args()


if __name__ == "__main__":
    a = parse()
    worker_main(a) if a.worker else driver_main(a)
