#!/usr/bin/env bash
# Sweep the polytope-projection benchmark over several (n, n_inequalities)
# shapes, using *well-conditioned* problems: ``--condition-number 1`` (unit
# L2 ball as the inscribed body, isotropic input scale) and
# ``--redundancy-frac 0`` (no duplicated half-spaces, no active-set
# degeneracy). This is the baseline counterpart to ``run_benchmarks.sh``,
# which uses the script defaults; results are tagged ``_wellcond`` so they
# do not overwrite the default sweep's outputs.
#
# Per config: benchmark_projection.py writes results/<tag>_wellcond.json,
# then plot_results.py reads it and writes
# results/<tag>_wellcond_solve_time.pdf and
# results/<tag>_wellcond_throughput.pdf alongside.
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
# Default n_inequalities is 5*n (>= 2*n needed for each polytope to be bounded
# with high probability).
CONFIGS=(
    # "5   25 | 16 32 64 128 256 512 1024 2048 4096 8192"
    # "5   25 | 4096"
    # "20   100 | 8192"
    "10  50 | 32 64 128 256 512 1024 2048 4096 8192"
    "20 100 | 32 64 128 256 512 1024 2048 4096 8192"
    "40 200 | 32 64 128 256 512 1024 2048 4096 8192"
    "80 400 | 32 64 128 256 512 1024 2048 4090 8192"
)
# ---------------------------------------------

SEED="${SEED:-10}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-50}"
CPU_SOLVER_CORES="${CPU_SOLVER_CORES:-8}"

# Well-conditioned baseline: unit-ball inscribed body, no redundant rows.
CONDITION_NUMBER="${CONDITION_NUMBER:-1}"
REDUNDANCY_FRAC="${REDUNDANCY_FRAC:-0}"

# Density of the random constraint matrix A (fraction of nonzero entries, in
# (0, 1]). 1 = fully dense (default); lower values sparsify A. Override with
# e.g. DENSITY=0.2 ./run_benchmarks_wellcond.sh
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

RESULTS_DIR="results/well_cond"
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

    tag=$(printf "cfg%02d_n%s_l%s_d%02d_B%s-%s_wellcond" \
        "$idx" "$n" "$n_inequalities" "$DENSITY_PCT" "$batch_min" "$batch_max")
    out_json="${RESULTS_DIR}/${tag}.json"
    out_log="${RESULTS_DIR}/${tag}.log"

    # Run the config inside a group whose combined stdout+stderr is teed to a
    # per-config .log file, so the terminal still shows live output while a
    # full transcript is saved alongside the JSON. pipefail (set above) makes
    # the python exit status survive the pipe through tee.
    {
        echo "==============================================================="
        echo "  [${idx}] n=${n}, n_inequalities=${n_inequalities} (well-conditioned)"
        echo "  Batch sizes:      ${batch_part}"
        echo "  Condition number: ${CONDITION_NUMBER}"
        echo "  Redundancy frac:  ${REDUNDANCY_FRAC}"
        echo "  Density:          ${DENSITY}"
        echo "  Output:           ${out_json}"
        echo "==============================================================="

        "$PYTHON" benchmark_projection.py \
            --n "$n" \
            --n-inequalities "$n_inequalities" \
            --seed "$SEED" \
            --tol "$TOL" \
            --max-iter "$MAX_ITER" \
            --piqp-workers "$CPU_SOLVER_CORES" \
            --batch-sizes $batch_part \
            --condition-number "$CONDITION_NUMBER" \
            --redundancy-frac "$REDUNDANCY_FRAC" \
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
