#!/usr/bin/env bash
# Run the single-instance (batch size 1) socu-vs-cuDSS benchmark for two sweeps
# and render a combined publication figure per precision:
#
#   1. vary_n: fixed horizon N=1024, block sizes n in {10, 20, 30}.
#   2. vary_N: fixed block size n=20, horizons N in {10, 20, 50, 100, 200, 500, 1000}.
#
# Requires the `cupiqp` conda env (socu, cupiqp, cupy, warp, nvmath). Either
# activate it first:
#     conda activate cupiqp
#     ./run_benchmarks.sh
# or run the whole script under the env without activating:
#     PYTHON="conda run -n cupiqp python" ./run_benchmarks.sh
#
# Per sweep: writes results/<tag>.json, results/<tag>.log and (unless --no-plot)
# results/<tag>_dim.pdf. Then a combined single_large_<dtype>.pdf per precision.
#
# Usage:
#     ./run_benchmarks.sh               # both sweeps x {f64, f32}, with plots
#     ./run_benchmarks.sh --no-plot     # skip plotting (faster, headless)
#     DTYPES=f64 ./run_benchmarks.sh    # double precision only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"

# ----- edit these to define the sweeps -----
FIXED_N="${FIXED_N:-1024}"          # vary_n: fixed horizon N
N_VALUES="${N_VALUES:-10 20 30}"    # vary_n: swept block sizes n

FIXED_n="${FIXED_n:-20}"                                # vary_N: fixed block size n
# BIG_N_VALUES="${BIG_N_VALUES:-10 20 50 100 200 500 1000}"  # vary_N: swept horizons N
BIG_N_VALUES="${BIG_N_VALUES:-32 64 128 256 512 1024 2048 4096 8192}"  # vary_N: swept horizons N

# --------------------------------------------

DTYPES="${DTYPES:-f64 f32}"
SEED="${SEED:-10}"
N_INNER="${N_INNER:-10}"
N_OUTER="${N_OUTER:-5}"
SOLVERS="${SOLVERS:-socu cudss}"

# Set XLA preallocation off in case any JAX-backed import grabs the GPU.
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

# Detect --no-plot among the forwarded args so we can skip the plot step
# without passing the (now-unknown) flag to the benchmark script.
PLOT=1
forwarded=()
for arg in "$@"; do
    if [[ "$arg" == "--no-plot" ]]; then
        PLOT=0
    else
        forwarded+=("$arg")
    fi
done

RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"

for DTYPE in $DTYPES; do
    # Sweep 1: fixed N, growing n.
    tag_n="vary_n_N${FIXED_N}_${DTYPE}"
    json_n="${RESULTS_DIR}/${tag_n}.json"
    {
        echo "==============================================================="
        echo "  [${DTYPE}] vary_n: fixed N=${FIXED_N}, n in {${N_VALUES}}"
        echo "==============================================================="
        $PYTHON benchmark_single_large.py \
            --mode vary_n --fixed "$FIXED_N" --values $N_VALUES \
            --dtype "$DTYPE" --seed "$SEED" \
            --n-inner "$N_INNER" --n-outer "$N_OUTER" \
            --solvers $SOLVERS --save "$json_n" "${forwarded[@]}"
        if [[ "$PLOT" -eq 1 ]]; then
            $PYTHON plot_results.py "$json_n" --no-show
        fi
    } 2>&1 | tee "${RESULTS_DIR}/${tag_n}.log"

    # Sweep 2: fixed n, growing N.
    tag_N="vary_N_n${FIXED_n}_${DTYPE}"
    json_N="${RESULTS_DIR}/${tag_N}.json"
    {
        echo "==============================================================="
        echo "  [${DTYPE}] vary_N: fixed n=${FIXED_n}, N in {${BIG_N_VALUES}}"
        echo "==============================================================="
        $PYTHON benchmark_single_large.py \
            --mode vary_N --fixed "$FIXED_n" --values $BIG_N_VALUES \
            --dtype "$DTYPE" --seed "$SEED" \
            --n-inner "$N_INNER" --n-outer "$N_OUTER" \
            --solvers $SOLVERS --save "$json_N" "${forwarded[@]}"
        if [[ "$PLOT" -eq 1 ]]; then
            $PYTHON plot_results.py "$json_N" --no-show
        fi
    } 2>&1 | tee "${RESULTS_DIR}/${tag_N}.log"

    # Combined publication figure across both sweeps for this precision.
    if [[ "$PLOT" -eq 1 ]]; then
        $PYTHON plot_results.py "$json_n" "$json_N" \
            --combined "${RESULTS_DIR}/single_large_${DTYPE}.pdf" --no-show
    fi
done

echo
echo "Done. Outputs in $SCRIPT_DIR/$RESULTS_DIR/"
