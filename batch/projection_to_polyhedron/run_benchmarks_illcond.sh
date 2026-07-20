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
# results/ill_cond/<tag>_solve_time.pdf and <tag>_throughput.pdf, and
# plot_results_lineplot.py writes the line-plot variants
# (<tag>_solve_time_lineplot.pdf, <tag>_max_iter.pdf, <tag>_throughput.pdf,
# <tag>_solve_time_throughput.pdf) alongside. Each JSON now also stores the
# natively batched cuPIQP per-QP iteration counts
# (results[cupiqp-sparse][n_iter_per_qp]).
#
# qoco-gpu and moreau-torch cannot run in this env (cuDSS 0.8, needed by
# cuPIQP); both are built against cuDSS 0.7. So per config, right after the
# main sweep, they run in the "$QOCO_ENV" conda env (cuDSS 0.7) and their
# results are merged into that config's <tag>.json BEFORE the plots are drawn,
# so every figure includes the complete solver set. Disable with RUN_QOCO=0.
#
# After ALL configs finish, plot_iteration_distribution.py reads those per-QP
# counts and writes the combined box-plot figure
# results/ill_cond/iteration_distribution_native_vs_stacked.pdf plus a
# stats/validation table iteration_statistics_native_vs_stacked.log. It draws
# one panel per config THIS sweep ran (the shapes in CONFIGS, passed via
# --configs), so changing CONFIGS changes the figure -- nothing is hard-coded.
# (A violin-plot variant is available via --style violin but is not produced.)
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

# qoco-gpu and moreau-torch run in a SEPARATE conda env: both are built against
# cuDSS 0.7.x, but this env pins cuDSS 0.8 for cuPIQP (via nvmath) and the two
# cuDSS majors share a soname, so they cannot coexist in one process. After the
# main sweep we run them in "$QOCO_ENV" (which must provide qoco / moreau +
# cuDSS 0.7) and merge their results into each <tag>.json. Set RUN_QOCO=0 to
# skip this pass entirely.
QOCO_ENV="${QOCO_ENV:-qoco}"
RUN_QOCO="${RUN_QOCO:-1}"
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniforge3")"

# Run "python <args>" inside the qoco env with a CLEAN loader path. Clearing
# LD_LIBRARY_PATH stops this (cupiqp) env's cuDSS 0.8 from leaking in and
# shadowing the qoco env's cuDSS 0.7; the qoco env's own activation scripts
# re-establish its library path.
qoco_python() {
    LD_LIBRARY_PATH="" bash -c \
        "source '$CONDA_BASE/etc/profile.d/conda.sh'; conda activate '$QOCO_ENV'; exec python \"\$@\"" _ "$@"
}

# ----- edit this list to define the sweep -----
# Format: "n n_inequalities | b1 b2 b3 ..."
CONFIGS=(
    "10  30 | 128 256 512 1024 2048 4096 8192"
    "20  60 | 128 256 512 1024 2048 4096 8192"
    "40 120 | 128 256 512 1024 2048 4096 8192"
)
# ---------------------------------------------

SEED="${SEED:-0}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-50}"

# Ill-conditioning knobs (folded into the generated dataset). These reproduce
# the previous benchmark defaults for this sweep.
CONDITION_NUMBER="${CONDITION_NUMBER:-1e8}"
REDUNDANCY_FRAC="${REDUNDANCY_FRAC:-0.3}"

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

# Which cuDSS-0.7 solvers are actually runnable in the qoco env (qoco-gpu,
# moreau-torch -- whichever are importable there). Detected once, used per
# config right after the main sweep.
CUDSS07_SOLVERS=()
if [[ "$RUN_QOCO" -eq 1 ]]; then
    if qoco_python -c "import qoco" >/dev/null 2>&1; then
        CUDSS07_SOLVERS+=("qoco-gpu")
    fi
    if qoco_python -c "import moreau, torch" >/dev/null 2>&1; then
        CUDSS07_SOLVERS+=("moreau-torch")
    fi
    if [[ ${#CUDSS07_SOLVERS[@]} -eq 0 ]]; then
        echo "conda env '$QOCO_ENV' has neither qoco nor moreau importable; the"
        echo "cuDSS-0.7 solvers will be skipped. (Set the env up with cuDSS 0.7 +"
        echo "qoco / moreau, or pass RUN_QOCO=0 to silence this note.)"
    fi
fi

# Accumulate the swept (n,l) shapes here so the cross-config iteration figure
# draws exactly the configs this sweep ran, in this order (no hard-coded list).
PLOT_CONFIGS=()

idx=0
for cfg in "${CONFIGS[@]}"; do
    idx=$((idx + 1))

    shape_part="${cfg%%|*}"
    batch_part="${cfg##*|}"

    read -r n n_inequalities <<< "$shape_part"
    PLOT_CONFIGS+=("${n},${n_inequalities}")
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
            --batch-sizes $batch_part \
            --save "$out_json" \
            "${forwarded[@]}" \
            || echo "  WARNING: benchmark_projection.py exited non-zero (partial results kept)"

        # cuDSS-0.7 solvers (qoco-gpu, moreau-torch) for THIS config, right
        # after the main sweep: they run in the "$QOCO_ENV" conda env into a
        # temporary side JSON, which is then folded into the main <tag>.json,
        # so the plots below (and the iteration figure at the end) see the
        # complete solver set.
        if [[ ${#CUDSS07_SOLVERS[@]} -gt 0 && -f "$out_json" ]]; then
            qoco_json="${RESULTS_DIR}/${tag}_qoco.json"
            echo
            echo "  Running cuDSS-0.7 solvers (${CUDSS07_SOLVERS[*]}) in conda env '$QOCO_ENV' ..."
            qoco_python benchmark_projection.py \
                --data-file "$dataset" \
                --tol "$TOL" \
                --max-iter "$MAX_ITER" \
                --batch-sizes $batch_part \
                --solvers "${CUDSS07_SOLVERS[@]}" \
                --save "$qoco_json" \
                || echo "  WARNING: cuDSS-0.7 run failed for $tag"
            if [[ -f "$qoco_json" ]]; then
                "$PYTHON" merge_qoco_into_json.py "$out_json" "$qoco_json" \
                    && rm -f "$qoco_json"
            fi
        fi

        if [[ "$PLOT" -eq 1 && -f "$out_json" ]]; then
            "$PYTHON" plot_results.py "$out_json" --no-show
            "$PYTHON" plot_results_lineplot.py "$out_json" --no-show
        fi
    } 2>&1 | tee "$out_log"
done

# Cross-config iteration figure: native cuPIQP per-QP iteration distribution vs
# the stacked formulations, one panel per config THIS sweep ran (passed via
# --configs, in CONFIGS order -- no hard-coded shape list). Runs once, after
# every config's JSON is written, reading the per-QP iteration counts now stored
# in each JSON (results[cupiqp-sparse][n_iter_per_qp]). Writes a single PDF plus
# a .log stats/validation table.
if [[ "$PLOT" -eq 1 ]]; then
    echo
    echo "Generating native-vs-stacked iteration figure from $RESULTS_DIR ..."
    echo "  Panels (from CONFIGS): ${PLOT_CONFIGS[*]}"
    # Box-plot variant. Pass --style violin (or both) for the violin variant.
    "$PYTHON" plot_iteration_distribution.py "$RESULTS_DIR" \
        --configs "${PLOT_CONFIGS[@]}" \
        --out-pdf "$RESULTS_DIR/iteration_distribution_native_vs_stacked.pdf" \
        --out-log "$RESULTS_DIR/iteration_statistics_native_vs_stacked.log" \
        || echo "  WARNING: plot_iteration_distribution.py exited non-zero"
fi

echo
echo "Done. Outputs in $SCRIPT_DIR/$RESULTS_DIR/"
