"""Iteration counts of the solvers on the batched inverse kinematics QPs.

For every robot, batch size and solver this records one solve (no timing) and
stores

* ``iters``    the iterations of every problem of the batch, for the solvers that
               report them per problem (cuPIQP, Moreau, PIQP);
* ``iter_max`` the iterations of the batch, i.e. of its slowest problem, which is
               what the batched solve runs for.

The problems are the ones of ``run_ik_benchmark.py`` (same data, tolerance and
solver settings), so the counts belong to the timings of the scaling figure.
Each solver runs in its own process. Plot with ``plot_ik_scaling.py --iterations``.

    python benchmarks/ik/run_ik_iterations.py --json ik_iterations.json    # -> benchmarks/ik/results/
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

from run_ik_benchmark import DEFAULT_ROBOTS, QPAX_MAX_ITER, QPAX_TOL, parse_cpus, resolve_json, worker_env

DEFAULT_SOLVERS = ["cupiqp-sparse", "moreau", "cupiqp-dense", "qpax", "piqp-omp-sparse"]
DEFAULT_BATCH_SIZES = [64, 128, 256, 512, 1024, 2048, 4096]


def worker_main(args):
    from ik_data import load_ik_qps, PAPER_TOL, TOL_REL
    from solver_interface import load_solver

    name = args.worker
    for robot in args.robots:
        for B in args.batch_sizes:
            data, _ = load_ik_qps(robot, "bounds", B)
            if args.tol is not None:                                         # one tolerance and iteration limit for every solver
                kwargs = dict(tol_abs=args.tol, tol_rel=args.tol, max_iter=args.max_iter)
            else:
                kwargs = dict(tol_abs=QPAX_TOL if name == "qpax" else PAPER_TOL[robot], tol_rel=TOL_REL,
                              max_iter=QPAX_MAX_ITER if name == "qpax" else args.max_iter)
            if name == "qpax":
                kwargs["relax_to"] = None                                   # fixed tolerance, no fallback
            if name.startswith("moreau"):
                kwargs["separate_rel_tol"] = True
            if name.startswith("piqp"):
                kwargs["cpus"] = parse_cpus(args.piqp_cpus)
            quick = dict(n_repeats=1, warmup_ms=0.0, min_time_ms=0.0)
            if name.startswith("moreau") and robot == "g1_wbc":
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wbc"))
                from wbc_data import as_sparse
                data = as_sparse(data)
            r = load_solver(name)(**kwargs).benchmark(data, **quick)
            out = dict(iters=np.asarray(r.iters if r.iters is not None else [r.n_iter_max]),
                       iter_max=r.n_iter_max, solved=r.n_solved)
            np.savez(os.path.join(args.out, f"{name}_{robot}_{B}.npz"), **out)
            print(f"[{name}] {robot} B={B}: max {r.n_iter_max}", flush=True)


def driver_main(args):
    from ik_data import load_ik_qps

    pythons = {s: sys.executable for s in args.solvers}
    for item in args.python:
        name, path = item.split("=", 1)
        if name in pythons:
            pythons[name] = os.path.expanduser(path)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in args.solvers:
            cmd = [pythons[s], os.path.abspath(__file__), "--worker", s, "--out", tmp,
                   "--robots", *args.robots, "--batch-sizes", *map(str, args.batch_sizes),
                   "--max-iter", str(args.max_iter), "--piqp-cpus", args.piqp_cpus] + (["--tol", str(args.tol)] if args.tol is not None else [])
            if subprocess.run(cmd, env=worker_env(s)).returncode != 0:
                print(f"{s}: worker failed", file=sys.stderr)
        for robot in args.robots:
            for B in args.batch_sizes:
                n = load_ik_qps(robot, "bounds", B)[0].n
                for s in args.solvers:
                    path = os.path.join(tmp, f"{s}_{robot}_{B}.npz")
                    if not os.path.exists(path):
                        continue
                    z = np.load(path)
                    per_problem = len(z["iters"]) == B
                    it = z["iters"]
                    rows.append(dict(
                        robot=robot, n=n, B=B, solver=s, iter_max=int(z["iter_max"]), solved=int(z["solved"]),
                        iters=it.astype(int).tolist() if per_problem else None))
                    q = np.percentile(it, [0, 25, 50, 75, 100]) if per_problem else None
                    print(f"{robot:12s} B={B:5d} {s:16s} max {rows[-1]['iter_max']:4d}"
                          + (f"  per-problem min/q1/med/q3/max {q}" if per_problem else ""))
    if args.json:
        out = resolve_json(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(rows, f)
        print(f"\nwrote {out}")


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--robots", nargs="+", default=DEFAULT_ROBOTS)
    ap.add_argument("--solvers", nargs="+", default=DEFAULT_SOLVERS)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--tol", type=float, default=None, help="eps_abs of EVERY solver, QPAX included, with --max-iter for all of them "
                                                            "(default: 1e-5, and 1e-4 with at most 100 iterations for QPAX)")
    ap.add_argument("--piqp-cpus", default="8-15", metavar="LIST", help="cores of the PIQP threads (default: 8-15)")
    ap.add_argument("--python", nargs="*", default=[], metavar="SOLVER=PATH")
    ap.add_argument("--json", default=None, help="write the rows here; a bare file name goes to benchmarks/ik/results/")
    ap.add_argument("--worker", default=None)       # internal
    ap.add_argument("--out", default=None)          # internal
    return ap.parse_args()


if __name__ == "__main__":
    a = parse()
    worker_main(a) if a.worker else driver_main(a)
