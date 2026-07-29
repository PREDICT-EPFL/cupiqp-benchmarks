#!/usr/bin/env bash
# Sweep the polytope-projection benchmark over several (n, n_inequalities)
# shapes, using *well-conditioned* problems: ``--condition-number 1`` (no column
# scaling folded into G) and ``--redundancy-frac 0`` (no duplicated half-spaces).
# Results are tagged ``_wellcond`` so they do not overwrite other sweeps.
#
# Each config first ensures a sparse dataset (.npz) exists under
# results/well_cond/datasets/, then runs benchmark_projection.py against it. The
# dataset is the canonical sparse source of truth (shared CSR pattern, structural
# density ~= DENSITY for every batch size); sparse solvers consume it directly
# and dense solvers get a dense view. There are no box bounds.
#
# Per config: writes results/well_cond/<tag>.json, then plot_results_barplot.py writes
# results/well_cond/<tag>_solve_time.pdf and <tag>_throughput.pdf, and
# plot_results_lineplot.py writes the line-plot variants
# (<tag>_solve_time_throughput.pdf) alongside.
#
# Usage:
#     ./run_benchmarks_wellcond.sh             # all configs, with plots
#     ./run_benchmarks_wellcond.sh --no-plot   # skip plotting (faster, headless)
#     ./run_benchmarks_wellcond.sh --tol 1e-8  # extra flags forwarded to
#                                                benchmark_projection.py per run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"

# ----- edit this list to define the sweep -----
# Format: "n n_inequalities | b1 b2 b3 ..."
CONFIGS=(
    "10  50 | 32 64 128 256 512 1024 2048 4096 8192"
    "20 100 | 32 64 128 256 512 1024 2048 4096 8192"
    "40 200 | 32 64 128 256 512 1024 2048 4096 8192"
    # "80 400 | 32 64 128 256 512 1024 2048 4096 8192"
)
# ---------------------------------------------

SEED="${SEED:-10}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-50}"

# Well-conditioned baseline: no conditioning scale, no redundant rows.
CONDITION_NUMBER="${CONDITION_NUMBER:-1}"
REDUNDANCY_FRAC="${REDUNDANCY_FRAC:-0}"

# Density of the shared constraint-matrix pattern (fraction of nonzeros, in
# (0, 1]). Override with e.g. DENSITY=0.5 ./run_benchmarks_wellcond.sh
DENSITY="${DENSITY:-0.2}"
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

RESULTS_DIR="results/well_cond"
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

    tag=$(printf "cfg%02d_n%s_l%s_d%02d_B%s-%s_wellcond" \
        "$idx" "$n" "$n_inequalities" "$DENSITY_PCT" "$batch_min" "$batch_max")
    dataset="${DATASET_DIR}/${tag}.npz"
    out_json="${RESULTS_DIR}/${tag}.json"
    out_log="${RESULTS_DIR}/${tag}.log"

    {
        echo "==============================================================="
        echo "  [${idx}] n=${n}, n_inequalities=${n_inequalities} (well-conditioned)"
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
            --batch-sizes $batch_part \
            --save "$out_json" \
            "${forwarded[@]}" \
            || echo "  WARNING: benchmark_projection.py exited non-zero (partial results kept)"

        if [[ "$PLOT" -eq 1 && -f "$out_json" ]]; then
            # Legends only on the first config; the later figures share them.
            leg_flag=""
            [[ "$idx" -gt 1 ]] && leg_flag="--no-legend"
            "$PYTHON" plot_results_barplot.py "$out_json" --no-show $leg_flag
            "$PYTHON" plot_results_lineplot.py "$out_json" --no-show $leg_flag
        fi
    } 2>&1 | tee "$out_log"
done

echo
echo "Done. Outputs in $SCRIPT_DIR/$RESULTS_DIR/"
