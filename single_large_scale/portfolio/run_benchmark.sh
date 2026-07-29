#!/usr/bin/env bash
# Run the large-scale portfolio-optimization QP benchmark and plot the
# result: cupiqp-sparse vs cuclarabel, cuopt and qoco-gpu (GPU), with gurobi
# as the CPU reference (the wrapper pins it to ONE thread), on the benchmark
# script's default asset sweep. No other solvers are run.
#
# The solver set is split across TWO conda envs because the two cuDSS majors
# share a soname and cannot coexist in one process:
#   MAIN_ENV    (default "cupiqp")            : cuDSS 0.8 (needed by cupiqp
#               via nvmath) -- runs cupiqp-sparse, cuclarabel, gurobi.
#   CUDSS07_ENV (default "cupiqp-benchmark-2"): cuDSS 0.7 -- runs qoco-gpu
#               and cuopt (both built against cuDSS 0.7; cuopt's QP barrier
#               fails against cuDSS 0.8).
# The second invocation merges into the same JSON (--merge), so the plot at
# the end sees the complete solver set. Each solver already runs in its own
# short-lived subprocess inside benchmark_portfolio.py, so within an
# invocation no solver can corrupt another's CUDA state.
#
# Results land in results/: benchmark_portfolio.json + .log + .pdf.
#
# Override knobs via environment, e.g.:
#   N_RUNS=3 ./run_benchmark.sh
#   CUDSS07_ENV=my-cudss07-env ./run_benchmark.sh
set -euo pipefail
cd "$(dirname "$0")"

MAIN_ENV="${MAIN_ENV:-cupiqp}"
CUDSS07_ENV="${CUDSS07_ENV:-cupiqp-benchmark-2}"
N_RUNS="${N_RUNS:-5}"
MAX_ITER="${MAX_ITER:-200}"
TOL_ABS="${TOL_ABS:-1e-6}"
# Wall-clock cap PER SOLVE (seconds): one solve exceeding it marks the cell
# FAILED (recorded as "--" in the paper table) and the sweep moves on.
# gurobi / cuclarabel / cuopt also receive it as a native solver limit, so a
# single solve cannot run away inside C code.
TIME_LIMIT="${TIME_LIMIT:-200}"
# SIGALRM backstop PER (solver, problem-size) cell. Sized for warmup plus
# n_runs solves at the per-solve cap; only hit when a solver ignores the
# native limit AND the harness cannot interrupt it.
CELL_TIMEOUT="${CELL_TIMEOUT:-1500}"

RESULTS_DIR="results"
OUT_JSON="${RESULTS_DIR}/benchmark_portfolio.json"
OUT_LOG="${RESULTS_DIR}/benchmark_portfolio.log"
OUT_PDF="${RESULTS_DIR}/benchmark_portfolio.pdf"

MAIN_SOLVERS=(cupiqp-sparse gurobi)
CUDSS07_SOLVERS=(qoco-gpu cuopt)
# cuclarabel runs in MAIN_ENV too, but in its OWN invocation with
# LD_LIBRARY_PATH cleared: its Julia stack (local ~/.julia/dev/Clarabel with
# CUDSS.jl 0.8 -- the cuDSS 0.7 artifact has a factorization bug that
# crashes on large Huber KKTs) ships its own CUDA runtime artifacts, and the
# env's pip-wheel library path would shadow them with an older libcublasLt.
CUCLARABEL_SOLVERS=(cuclarabel)

mkdir -p "$RESULTS_DIR"

CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniforge3")"

# Run "python <args>" inside a conda env in a FRESH bash so this script's
# set -u never trips conda's activation scripts, and each env's activation
# establishes its own library path (cuDSS 0.7 vs 0.8).
env_python() {
    local env_name="$1"; shift
    bash -c "source '$CONDA_BASE/etc/profile.d/conda.sh'; \
             conda activate '$env_name'; exec python \"\$@\"" _ "$@"
}

# Same, but with LD_LIBRARY_PATH cleared AFTER the env activation (the
# activation scripts prepend the env's pip-wheel CUDA lib dir, which must
# not shadow the Julia CUDA artifacts that cuclarabel loads).
env_python_cleanld() {
    local env_name="$1"; shift
    bash -c "source '$CONDA_BASE/etc/profile.d/conda.sh'; \
             conda activate '$env_name'; LD_LIBRARY_PATH='' exec python \"\$@\"" _ "$@"
}

echo "== Main sweep (${MAIN_SOLVERS[*]}) in conda env '$MAIN_ENV' =="
env_python "$MAIN_ENV" benchmark_portfolio.py \
    --solvers "${MAIN_SOLVERS[@]}" \
    --n_runs "$N_RUNS" --max_iter "$MAX_ITER" --tol_abs "$TOL_ABS" \
    --time_limit "$TIME_LIMIT" --cell_timeout "$CELL_TIMEOUT" \
    --out_json "$OUT_JSON" --out_log "$OUT_LOG"

echo "== cuclarabel sweep in conda env '$MAIN_ENV' (clean loader path) =="
env_python_cleanld "$MAIN_ENV" benchmark_portfolio.py \
    --solvers "${CUCLARABEL_SOLVERS[@]}" \
    --n_runs "$N_RUNS" --max_iter "$MAX_ITER" --tol_abs "$TOL_ABS" \
    --time_limit "$TIME_LIMIT" --cell_timeout "$CELL_TIMEOUT" \
    --out_json "$OUT_JSON" --out_log "${OUT_LOG%.log}_cuclarabel.log" --merge

echo "== cuDSS-0.7 sweep (${CUDSS07_SOLVERS[*]}) in conda env '$CUDSS07_ENV' =="
env_python "$CUDSS07_ENV" benchmark_portfolio.py \
    --solvers "${CUDSS07_SOLVERS[@]}" \
    --n_runs "$N_RUNS" --max_iter "$MAX_ITER" --tol_abs "$TOL_ABS" \
    --time_limit "$TIME_LIMIT" --cell_timeout "$CELL_TIMEOUT" \
    --out_json "$OUT_JSON" --out_log "${OUT_LOG%.log}_cudss07.log" --merge

# Plot at the end, from the merged JSON (PDF next to it).
env_python "$MAIN_ENV" plot_results.py --in "$OUT_JSON" --out "$OUT_PDF"

echo "Done. Results and figure are under ${RESULTS_DIR}/."
