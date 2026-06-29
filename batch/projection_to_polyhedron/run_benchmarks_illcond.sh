#!/usr/bin/env bash
# Sweep the polytope-projection benchmark over several (n, n_inequalities) shapes.
# Each batch element gets its own random polytope (random A, b = ||A_row||
# + slack so the unit ball is strictly inside) and one query point. Both
# polytopes and queries are generated in-process at the start of every run.
#
# Per config: benchmark_projection.py writes results/<tag>.json, then
# plot_results.py reads it and writes results/<tag>_solve_time.pdf and
# results/<tag>_throughput.pdf alongside.
#
# Usage:
#     ./run_benchmarks_illcond.sh                 # all configs, with plots
#     ./run_benchmarks_illcond.sh --no-plot       # skip plotting (faster, headless)
#     ./run_benchmarks_illcond.sh --tol 1e-8 ...  # extra flags forwarded to
#                                            benchmark_projection.py per run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"

# ----- edit this list to define the sweep -----
# Format: "n n_inequalities | b1 b2 b3 ..."
# Default n_inequalities is 5*n (>= 2*n needed for each polytope to be bounded
# with high probability).
CONFIGS=(
    # "5   25 | 16 32 64 128 256 512 1024 2048"
    # "10  50 | 16 32 64 128 256 512 1024 2048"
    # "20 100 | 16 32 64 128 256 512 1024 2048"
    # "40 200 | 16 32 64 128 256 512 1024 2048"
    # "80 400 | 16 32 64 128 256 512 1024 2048"
    "10  20 | 16 32 64 128 256 512 1024 2048"
    "20  40 | 16 32 64 128 256 512 1024 2048"
    "40  80 | 16 32 64 128 256 512 1024 2048"
    "80 160 | 16 32 64 128 256 512 1024 2048"
)
# ---------------------------------------------

SEED="${SEED:-10}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-50}"
CPU_SOLVER_CORES="${CPU_SOLVER_CORES:-8}"

# Density of the random constraint matrix A (fraction of nonzero entries, in
# (0, 1]). 1 = fully dense (default); lower values sparsify A. Override with
# e.g. DENSITY=0.2 ./run_benchmarks_illcond.sh
DENSITY="${DENSITY:-0.2}"
# Density as an integer percent for the output filename (e.g. 0.5 -> 50).
DENSITY_PCT=$(awk "BEGIN{printf \"%.0f\", $DENSITY * 100}")

# Detect --no-plot among the forwarded args so we can skip the plot step
# without passing the (now-unknown) flag to benchmark_projection.py.
PLOT=1
forwarded=()
for arg in "$@"; do
    if [[ "$arg" == "--no-plot" ]]; then
        PLOT=0
    else
        forwarded+=("$arg")
    fi
done

RESULTS_DIR="results/ill_cond"
mkdir -p "$RESULTS_DIR"

idx=0
for cfg in "${CONFIGS[@]}"; do
    idx=$((idx + 1))

    shape_part="${cfg%%|*}"
    batch_part="${cfg##*|}"

    read -r n n_inequalities <<< "$shape_part"
    read -ra batch_arr <<< "$batch_part"
    batch_min="${batch_arr[0]}"
    batch_max="${batch_arr[-1]}"

    tag=$(printf "cfg%02d_n%s_l%s_d%02d_B%s-%s" \
        "$idx" "$n" "$n_inequalities" "$DENSITY_PCT" "$batch_min" "$batch_max")
    out_json="${RESULTS_DIR}/${tag}.json"
    out_log="${RESULTS_DIR}/${tag}.log"

    # Run the config inside a group whose combined stdout+stderr is teed to a
    # per-config .log file, so the terminal still shows live output while a
    # full transcript is saved alongside the JSON. pipefail (set above) makes
    # the python exit status survive the pipe through tee.
    {
        echo "==============================================================="
        echo "  [${idx}] n=${n}, n_inequalities=${n_inequalities}"
        echo "  Batch sizes: ${batch_part}"
        echo "  Density:     ${DENSITY}"
        echo "  Output:      ${out_json}"
        echo "==============================================================="

        "$PYTHON" benchmark_projection.py \
            --n "$n" \
            --n-inequalities "$n_inequalities" \
            --seed "$SEED" \
            --tol "$TOL" \
            --max-iter "$MAX_ITER" \
            --piqp-workers "$CPU_SOLVER_CORES" \
            --batch-sizes $batch_part \
            --density "$DENSITY" \
            --save "$out_json" \
            "${forwarded[@]}"

        if [[ "$PLOT" -eq 1 ]]; then
            "$PYTHON" plot_results.py "$out_json" --no-show
        fi
    } 2>&1 | tee "$out_log"
done

echo
echo "Done. Outputs in $SCRIPT_DIR/$RESULTS_DIR/"
