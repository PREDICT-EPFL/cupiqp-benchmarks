#!/usr/bin/env bash
# Sweep the polytope-projection benchmark over several (n, n_inequalities) shapes
# using *ill-conditioned* problems: a per-batch column scale with cond ==
# CONDITION_NUMBER folded into G, plus REDUNDANCY_FRAC near-parallel duplicate
# rows (active-set degeneracy). This stresses the solvers' numerics.
#
# Each config first ensures a sparse dataset (.npz) exists under
# results/ill_cond/datasets/, then runs benchmark_projection.py against it. The
# dataset is the canonical sparse source of truth: a single shared CSR pattern
# (structural density ~= DENSITY at every batch size), the conditioning scale
# folded into the stored G values, and sparse-safe duplicate rows. There are no
# box bounds.
#
# Per config: writes results/ill_cond/<tag>.json, then plot_results.py writes
# results/ill_cond/<tag>_solve_time.pdf and <tag>_throughput.pdf alongside.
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
CONFIGS=(
    # "10  20 | 64 128 256 512 1024 2048 4096"
    # "20  40 | 64 128 256 512 1024 2048 4096"
    # "40  80 | 64 128 256 512 1024 2048 4096"
    # "80 160 | 64 128 256 512 1024 2048 4096"
    "10  30 | 64 128 256 512 1024 2048 4096"
    "20  60 | 64 128 256 512 1024 2048 4096"
    "40 120 | 64 128 256 512 1024 2048 4096"
    "80 240 | 64 128 256 512 1024 2048 4096"
)
# ---------------------------------------------

SEED="${SEED:-10}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-50}"
CPU_SOLVER_CORES="${CPU_SOLVER_CORES:-8}"

# Ill-conditioning knobs (folded into the generated dataset). These reproduce
# the previous benchmark defaults for this sweep.
CONDITION_NUMBER="${CONDITION_NUMBER:-1e8}"
REDUNDANCY_FRAC="${REDUNDANCY_FRAC:-0.5}"

# Density of the shared constraint-matrix pattern (fraction of nonzeros, in
# (0, 1]). Override with e.g. DENSITY=0.5 ./run_benchmarks_illcond.sh
DENSITY="${DENSITY:-0.1}"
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
DATASET_DIR="${RESULTS_DIR}/datasets"
mkdir -p "$DATASET_DIR"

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
    dataset="${DATASET_DIR}/${tag}.npz"
    out_json="${RESULTS_DIR}/${tag}.json"
    out_log="${RESULTS_DIR}/${tag}.log"

    {
        echo "==============================================================="
        echo "  [${idx}] n=${n}, n_inequalities=${n_inequalities} (ill-conditioned)"
        echo "  Batch sizes:      ${batch_part}"
        echo "  Condition number: ${CONDITION_NUMBER}"
        echo "  Redundancy frac:  ${REDUNDANCY_FRAC}"
        echo "  Density:          ${DENSITY}"
        echo "  Dataset:          ${dataset}"
        echo "  Output:           ${out_json}"
        echo "==============================================================="

        # Always invoke the generator: it reuses the file only when its stored
        # parameters match exactly, and regenerates otherwise (no stale cache).
        "$PYTHON" generate_projection_dataset.py \
            --n "$n" \
            --n-inequalities "$n_inequalities" \
            --B-max "$batch_max" \
            --density "$DENSITY" \
            --condition-number "$CONDITION_NUMBER" \
            --redundancy-frac "$REDUNDANCY_FRAC" \
            --seed "$SEED" \
            --tol "$TOL" \
            --save "$dataset"

        # Tolerate a benchmark crash (e.g. an in-process solver segfault): the
        # incremental JSON still holds the batch sizes that completed, and the
        # sweep continues to the next config instead of aborting.
        "$PYTHON" benchmark_projection.py \
            --data-file "$dataset" \
            --tol "$TOL" \
            --max-iter "$MAX_ITER" \
            --piqp-workers "$CPU_SOLVER_CORES" \
            --batch-sizes $batch_part \
            --save "$out_json" \
            "${forwarded[@]}" \
            || echo "  WARNING: benchmark_projection.py exited non-zero (partial results kept)"

        if [[ "$PLOT" -eq 1 && -f "$out_json" ]]; then
            "$PYTHON" plot_results.py "$out_json" --no-show
        fi
    } 2>&1 | tee "$out_log"
done

echo
echo "Done. Outputs in $SCRIPT_DIR/$RESULTS_DIR/"
