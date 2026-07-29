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
# Per config: writes results/ill_cond/<tag>.json, then plot_results_barplot.py writes
# results/ill_cond/<tag>_solve_time_barplot.pdf and plot_results_lineplot.py
# writes <tag>_solve_time_throughput.pdf and its --no-stacked variant
# alongside. Each JSON also stores the natively batched cuPIQP per-QP
# iteration counts (results[cupiqp-sparse][n_iter_per_qp]).
#
# qoco-gpu and moreau cannot run in this env (cuDSS 0.8, needed by
# cuPIQP); both are built against cuDSS 0.7. So per config, right after the
# main sweep, they run in the "$CUDSS07_ENV" conda env (cuDSS 0.7) and their
# results are merged into that config's <tag>.json BEFORE the plots are drawn,
# so every figure includes the complete solver set. Disable with RUN_CUDSS07=0.
#
# After ALL configs finish, plot_iteration_panels.py and
# plot_combined_panels.py read those per-QP counts and write, per config,
# <tag>_iteration_panels.pdf (plus the iteration_panels.log stats table) and
# <tag>_combined_panels.pdf. The config list is discovered from the JSONs on
# disk -- nothing is hard-coded.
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

# qoco-gpu and moreau run in a SEPARATE conda env: both are built against
# cuDSS 0.7.x, but this env pins cuDSS 0.8 for cuPIQP (via nvmath) and the two
# cuDSS majors share a soname, so they cannot coexist in one process. After the
# main sweep we run them in "$CUDSS07_ENV" (which must provide qoco / moreau +
# cuDSS 0.7) and merge their results into each <tag>.json. Set RUN_CUDSS07=0 to
# skip this pass entirely.
CUDSS07_ENV="${CUDSS07_ENV:-cupiqp-benchmark-2}"
RUN_CUDSS07="${RUN_CUDSS07:-1}"
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniforge3")"

# Run "python <args>" inside the cuDSS-0.7 env with a CLEAN loader path. Clearing
# LD_LIBRARY_PATH stops this (cupiqp) env's cuDSS 0.8 from leaking in and
# shadowing the cuDSS-0.7 env's cuDSS 0.7; that env's own activation scripts
# re-establish its library path.
cudss07_python() {
    LD_LIBRARY_PATH="" bash -c \
        "source '$CONDA_BASE/etc/profile.d/conda.sh'; conda activate '$CUDSS07_ENV'; exec python \"\$@\"" _ "$@"
}

# ----- edit this list to define the sweep -----
# Format: "n n_inequalities | b1 b2 b3 ..."
CONFIGS=(
    "10  30 | 128 256 512 1024 2048 4096 8192"
    # "20  60 | 128 256 512 1024 2048 4096 8192"
    # "40 120 | 128 256 512 1024 2048 4096 8192"
)
# ---------------------------------------------

SEED="${SEED:-0}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-50}"

# Ill-conditioning knobs (folded into the generated dataset). These reproduce
# the previous benchmark defaults for this sweep.
CONDITION_NUMBER="${CONDITION_NUMBER:-1e8}"
REDUNDANCY_FRAC="${REDUNDANCY_FRAC:-0.2}"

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

# Which cuDSS-0.7 solvers are actually runnable in the cuDSS-0.7 env (qoco-gpu,
# moreau -- whichever are importable there). Detected once, used per
# config right after the main sweep.
CUDSS07_SOLVERS=()
if [[ "$RUN_CUDSS07" -eq 1 ]]; then
    if cudss07_python -c "import qoco" >/dev/null 2>&1; then
        CUDSS07_SOLVERS+=("qoco-gpu")
    fi
    if cudss07_python -c "import moreau, torch" >/dev/null 2>&1; then
        CUDSS07_SOLVERS+=("moreau-cudss" "moreau-qdldl" "moreau-stacked")
    fi
    if [[ ${#CUDSS07_SOLVERS[@]} -eq 0 ]]; then
        echo "conda env '$CUDSS07_ENV' has neither qoco nor moreau importable; the"
        echo "cuDSS-0.7 solvers will be skipped. (Set the env up with cuDSS 0.7 +"
        echo "qoco / moreau, or pass RUN_CUDSS07=0 to silence this note.)"
    fi
fi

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
            --batch-sizes $batch_part \
            --save "$out_json" \
            "${forwarded[@]}" \
            || echo "  WARNING: benchmark_projection.py exited non-zero (partial results kept)"

        # cuDSS-0.7 solvers (qoco-gpu, moreau) for THIS config, right
        # after the main sweep: they run in the "$CUDSS07_ENV" conda env into a
        # temporary side JSON, which is then folded into the main <tag>.json,
        # so the plots below (and the iteration figure at the end) see the
        # complete solver set.
        if [[ ${#CUDSS07_SOLVERS[@]} -gt 0 && -f "$out_json" ]]; then
            qoco_json="${RESULTS_DIR}/${tag}_qoco.json"
            echo
            echo "  Running cuDSS-0.7 solvers (${CUDSS07_SOLVERS[*]}) in conda env '$CUDSS07_ENV' ..."
            cudss07_python benchmark_projection.py \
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
            # Legends only on the first config; the later figures share them.
            leg_flag=""
            [[ "$idx" -gt 1 ]] && leg_flag="--no-legend"
            "$PYTHON" plot_results_barplot.py "$out_json" --no-show $leg_flag
            "$PYTHON" plot_results_lineplot.py "$out_json" --no-show $leg_flag
            "$PYTHON" plot_results_lineplot.py "$out_json" --no-show $leg_flag --no-stacked
        fi
    } 2>&1 | tee "$out_log"
done

# Cross-config panel figures (iteration panels + combined solve time /
# iteration panels), one figure per config. Run once, after every config's
# JSON is written, reading the per-QP iteration counts stored in each JSON
# (results[cupiqp-sparse][n_iter_per_qp]). Legends land on the first config
# only (handled inside the scripts).
if [[ "$PLOT" -eq 1 ]]; then
    echo
    echo "Generating panel figures from $RESULTS_DIR ..."
    cfg_jsons=()
    for f in "$RESULTS_DIR"/cfg*.json; do
        [[ -e "$f" ]] || continue
        case "$f" in
            *_qoco.json|*_moreau.json|*_msplit.json|*_qdldl.json|*_faer.json|*_cudss07.json)
                continue ;;
        esac
        cfg_jsons+=("$f")
    done
    if [[ ${#cfg_jsons[@]} -gt 0 ]]; then
        "$PYTHON" plot_iteration_panels.py "${cfg_jsons[@]}" \
            || echo "  WARNING: plot_iteration_panels.py exited non-zero"
        "$PYTHON" plot_combined_panels.py "${cfg_jsons[@]}" \
            || echo "  WARNING: plot_combined_panels.py exited non-zero"
    fi
fi

echo
echo "Done. Outputs in $SCRIPT_DIR/$RESULTS_DIR/"
