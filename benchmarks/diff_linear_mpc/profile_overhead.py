"""Cost of the extra synchronizations of ``train.py --profile``: time per Adam step with and without them, per solver, in separate processes run alternately on the idle GPU.

    python profile_overhead.py --config development --steps 6 --repeats 2 [--scheme recompute]

``--scheme cached`` (default) keeps a compact state per rollout step for the backward pass (cuPIQP: refactorize, Moreau: autograd graph, QPAX: residuals), ``recompute`` re-solves every QP in
the backward pass.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="development", choices=["debug", "development", "development_b256", "paper"])
    ap.add_argument("--solvers", nargs="+", default=["cupiqp", "moreau", "qpax"])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--scheme", default="cached", choices=["cached", "recompute", "full_solver_cache"])
    a = ap.parse_args()
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")
    res = {s: {"plain": [], "profile": []} for s in a.solvers}
    for r in range(a.repeats):
        for s in a.solvers:
            for mode in ("plain", "profile"):
                out = f"outputs/overhead_{a.config}_{a.scheme}_{s}_{mode}"
                cmd = [sys.executable, "train.py", "--config", a.config, "--solver", s, "--iterations", str(a.steps), "--val-every", "1000", "--out", out]
                if mode == "profile":
                    cmd.append("--profile")
                cmd += ["--backward-mode", a.scheme]
                subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                res[s][mode].append(json.load(open(os.path.join(out, "log.json")))["seconds_per_step"])
    summary = {}
    for s, d in res.items():
        p, q = np.median(d["plain"]), np.median(d["profile"])
        summary[s] = dict(plain_seconds_per_step=p, profile_seconds_per_step=q, overhead_percent=100 * (q / p - 1), runs=d)
        print(f"{s:7s} plain {p:7.3f} s/step   profile {q:7.3f} s/step   overhead {100 * (q / p - 1):+5.1f}%")
    json.dump(dict(config=a.config, steps=a.steps, summary=summary), open(f"outputs/profile_overhead_{a.config}_{a.scheme}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
