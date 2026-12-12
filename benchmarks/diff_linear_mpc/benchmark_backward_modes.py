"""Time and memory of the cuPIQP backward modes in the closed-loop training step (``train.py --profile``, every mode in its own process on the idle GPU).

    python benchmark_backward_modes.py --config development --steps 6 [--solver cupiqp-multistage]

Writes ``outputs/backward_modes_<config>[_<solver>].json`` and ``.md`` (the solver suffix is omitted for the dense ``cupiqp``). Times are means over the steps (warm-up excluded, GPU synchronized around every measured region, which is what --profile does);
memory is the peak total device memory of the process and the baseline after the warm-up (before the timed steps).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

MODES = [("refactorize", "cached"), ("full solver cache (diagnostic)", "full_solver_cache")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="development", choices=["debug", "development", "development_b256", "paper"])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--solver", default="cupiqp", choices=["cupiqp", "cupiqp-multistage", "cupiqp-sparse"])
    a = ap.parse_args()
    suffix = "" if a.solver == "cupiqp" else f"_{a.solver}"
    rows = []
    for label, mode in MODES:
        out = f"outputs/backward_modes_{a.config}{suffix}_{mode}"
        cmd = [sys.executable, "train.py", "--config", a.config, "--solver", a.solver, "--iterations", str(a.steps), "--val-every", "1000", "--profile", "--out", out, "--backward-mode", mode]
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3"))
        if r.returncode != 0:
            err = [ln for ln in r.stderr.strip().splitlines() if "Error" in ln][-1:]
            rows.append(dict(mode=label, failed=True, error=err[0] if err else r.stderr[-300:]))
            print(f"{label:34s} FAILED: {rows[-1]['error'][:200]}")
            continue
        log = json.load(open(os.path.join(out, "log.json")))
        its = log["iterations"]
        m = lambda k: float(np.mean([i[k] for i in its]))
        asm, fac = m("qp_backward_assembly_seconds"), m("qp_backward_factor_seconds")
        row = dict(mode=label, failed=False, step=m("seconds"), forward_qp_solve=m("qp_forward_seconds"), forward_other=m("forward_seconds") - m("qp_forward_seconds"), backward_qp=m("qp_backward_seconds"),
                   backward_assembly=asm, backward_factor_and_adjoint=fac, backward_other=m("backward_seconds") - m("qp_backward_seconds"), optimizer=m("optimizer_seconds"),
                   peak_device_mib=log["peak_device_mib"], baseline_device_mib=log["baseline_device_mib"])
        rows.append(row)
        print(f"{label:34s} step {row['step']:.3f} s | fwd solve {row['forward_qp_solve']:.3f} | bwd QP {row['backward_qp']:.3f} (assembly {asm:.3f}, factor+adjoint {fac:.3f}) | other fwd {row['forward_other']:.3f} "
              f"other bwd {row['backward_other']:.3f} | peak {row['peak_device_mib']:.0f} MiB (baseline {row['baseline_device_mib']:.0f})")
    json.dump(dict(config=a.config, steps=a.steps, rows=rows), open(f"outputs/backward_modes_{a.config}{suffix}.json", "w"), indent=1)
    with open(f"outputs/backward_modes_{a.config}{suffix}.md", "w") as f:
        f.write("| mode | step [s] | forward solve [s] | backward QP [s] | of which KKT assembly [s] | Cholesky + adjoint [s] | other fwd+bwd [s] | peak memory [MiB] | baseline [MiB] |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            if r["failed"]:
                f.write(f"| {r['mode']} | failed: {r['error']} | | | | | | | |\n")
            else:
                f.write(f"| {r['mode']} | {r['step']:.2f} | {r['forward_qp_solve']:.3f} | {r['backward_qp']:.3f} | {r['backward_assembly']:.3f} | {r['backward_factor_and_adjoint']:.3f} | "
                        f"{r['forward_other'] + r['backward_other']:.3f} | {r['peak_device_mib']:.0f} | {r['baseline_device_mib']:.0f} |\n")


if __name__ == "__main__":
    main()
