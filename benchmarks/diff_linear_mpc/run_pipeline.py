"""Whole pipeline for one config: train with every solver (each in its own process, so memory and compilation are isolated), evaluate on the held-out set, make figures and the summary table.

    python run_pipeline.py --config debug
    python run_pipeline.py --config development --iterations 30
"""
import argparse
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="debug", choices=["debug", "development", "development_b256", "paper"])
    ap.add_argument("--solvers", nargs="+", default=["cupiqp", "cupiqp-multistage", "cupiqp-sparse", "moreau", "qpax"])
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--val-every", type=int, default=5)
    a = ap.parse_args()
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")      # silences XLA compile chatter of QPAX
    for s in a.solvers:                                    # sequentially: the GPU must be otherwise idle while timing
        out = f"outputs/{a.config}_{s}"
        cmd = [sys.executable, "train.py", "--config", a.config, "--solver", s, "--out", out, "--val-every", str(a.val_every)]
        if a.iterations:
            cmd += ["--iterations", str(a.iterations)]
        subprocess.run(cmd, check=True, env=env)
        subprocess.run([sys.executable, "evaluate.py", "--run", out, "--split", "heldout"], check=True, env=env)
    subprocess.run([sys.executable, "plotting.py", "--config", a.config, "--solvers", *a.solvers], check=True, env=env)


if __name__ == "__main__":
    main()
