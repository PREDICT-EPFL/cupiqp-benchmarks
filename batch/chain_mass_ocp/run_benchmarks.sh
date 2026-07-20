#!/usr/bin/env bash
# Run the batched chain-of-mass OCP-QP benchmark over several problem sizes,
# generating a dataset per config first, then benchmarking and plotting.
#
# Each config is "M N | batch_sizes ...": M masses, horizon N, then the batch
# sweep. Per config we (re)generate a dataset (.npz) under results/datasets/ --
# the generator always regenerates by default, so a code change is never
# benchmarked against a stale dataset -- then run benchmark_chain_mass_batched.py
# against it. Results (JSON + log) and figures (PDF) are written under results/;
# plotting runs at the end of each config. (Pass --reuse to the generator, or
# edit this script, if you deliberately want to reuse an existing dataset.)
#
# qoco-gpu cannot run in this env (cuDSS 0.8, needed by cuPIQP); it is built
# against cuDSS 0.7. So after the main sweep a separate pass runs qoco-gpu in the
# "$QOCO_ENV" conda env (cuDSS 0.7) and merges its results into each <tag>.json,
# then re-plots that config (see the qoco-gpu pass near the end). Set RUN_QOCO=0
# to skip it.
#
# Override knobs via environment, e.g.:
#   N_REPEATS=5 ./run_benchmarks.sh
#   PYTHON=python3.12 ./run_benchmarks.sh
#   WEIGHT_PERTURB=0.3 ./run_benchmarks.sh                  # cost-weight spread
#   X0_BOUND_HI=3.0 ./run_benchmarks.sh                     # wider x0 range
set -euo pipefail

export LD_LIBRARY_PATH="/home/fenglong/Documents/solvers/hpipm:${LD_LIBRARY_PATH:-}"

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
RESULTS_DIR="results"
DATASET_DIR="${RESULTS_DIR}/datasets"
N_REPEATS="${N_REPEATS:-10}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-300}"
SEED="${SEED:-0}"
WEIGHT_PERTURB="${WEIGHT_PERTURB:-0.2}"
X0_BOUND_LO="${X0_BOUND_LO:-0.5}"
X0_BOUND_HI="${X0_BOUND_HI:-1.5}"
SOLVERS="${SOLVERS:-cupiqp-ocp cupiqp-sparse cuclarabel hpipm}"

# qoco-gpu runs in a SEPARATE conda env: it is built against cuDSS 0.7.x, but
# this env pins cuDSS 0.8 for cuPIQP (via nvmath) and the two cuDSS majors share
# a soname, so they cannot coexist in one process. After the main sweep we run
# qoco-gpu in "$QOCO_ENV" (which must provide qoco + cuDSS 0.7) and merge its
# results into each <tag>.json. Set RUN_QOCO=0 to skip this pass entirely.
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

mkdir -p "$DATASET_DIR"

# "M N | batch_sizes ..."
CONFIGS=(
    "3 10 | 64 128 256 512 1024 2048 4096 8192"
    "5 20 | 64 128 256 512 1024 2048 4096 8192"
    "10 30 | 64 128 256 512 1024 2048 4096 8192"
    # "20 80 | 64 128 256 512 1024 2048 4096 8192"
)

cfg_id=0
for cfg in "${CONFIGS[@]}"; do
    cfg_id=$((cfg_id + 1))
    shape="${cfg%%|*}"
    batches="${cfg##*|}"
    read -r M N <<< "$shape"
    read -r -a B_ARR <<< "$batches"
    B_min="${B_ARR[0]}"
    B_max="${B_ARR[${#B_ARR[@]}-1]}"

    tag=$(printf "cfg%02d_M%s_N%s_B%s-%s" "$cfg_id" "$M" "$N" "$B_min" "$B_max")
    dataset="${DATASET_DIR}/${tag}.npz"
    out_json="${RESULTS_DIR}/${tag}.json"
    out_log="${RESULTS_DIR}/${tag}.log"

    echo "============================================================"
    echo "Config $cfg_id: M=$M N=$N batches=[$batches]"
    echo "  dataset -> $dataset"
    echo "  output  -> $out_json"
    echo "============================================================"

    {
        # Generate (or reuse) the dataset for this config.
        $PYTHON generate_chain_mass_dataset.py \
            --num-masses "$M" --horizon "$N" --B-max "$B_max" \
            --seed "$SEED" --weight-perturb "$WEIGHT_PERTURB" \
            --x0-bound-lo "$X0_BOUND_LO" --x0-bound-hi "$X0_BOUND_HI" \
            --save "$dataset"

        $PYTHON benchmark_chain_mass_batched.py \
            --data-file "$dataset" \
            --batch-sizes ${B_ARR[@]} \
            --solvers $SOLVERS \
            --n-repeats "$N_REPEATS" --tol "$TOL" \
            --max-iter "$MAX_ITER" \
            --save "$out_json"
    } 2>&1 | tee "$out_log"

    # Plot at the end of each config (figures saved as PDF next to the JSON):
    # the per-config solve-time/throughput panels and the speedup-over-HPIPM
    # figure for this config, so a figure is available as soon as the config is
    # done rather than only after the whole sweep.
    $PYTHON plot_results.py "$out_json" --no-show
done

# ---------------------------------------------------------------------------
# qoco-gpu pass (separate conda env "$QOCO_ENV" with cuDSS 0.7). Runs qoco-gpu
# on each already-generated dataset and writes it DIRECTLY into the existing
# <tag>.json via benchmark_chain_mass_batched.py --merge (which folds in just
# qoco-gpu and leaves the other solvers intact -- no temporary side file), then
# re-plots that config so the figures include qoco-gpu. Skipped (with a note)
# if RUN_QOCO=0 or the env has no importable qoco.
# ---------------------------------------------------------------------------
if [[ "$RUN_QOCO" -eq 1 ]]; then
    if qoco_python -c "import qoco" >/dev/null 2>&1; then
        echo
        echo "Running qoco-gpu pass in conda env '$QOCO_ENV' (cuDSS 0.7) ..."
        cfg_id=0
        for cfg in "${CONFIGS[@]}"; do
            cfg_id=$((cfg_id + 1))
            shape="${cfg%%|*}"
            batches="${cfg##*|}"
            read -r M N <<< "$shape"
            read -r -a B_ARR <<< "$batches"
            B_min="${B_ARR[0]}"
            B_max="${B_ARR[${#B_ARR[@]}-1]}"
            tag=$(printf "cfg%02d_M%s_N%s_B%s-%s" "$cfg_id" "$M" "$N" "$B_min" "$B_max")
            dataset="${DATASET_DIR}/${tag}.npz"
            out_json="${RESULTS_DIR}/${tag}.json"

            if [[ ! -f "$dataset" || ! -f "$out_json" ]]; then
                echo "  [qoco] skip $tag (missing dataset or main JSON)"
                continue
            fi

            # Solve qoco-gpu only, in the qoco env, and merge it DIRECTLY into the
            # existing main JSON (--merge folds in just qoco-gpu, leaving every
            # other solver intact -- no temporary side file).
            qoco_python benchmark_chain_mass_batched.py \
                --data-file "$dataset" \
                --batch-sizes ${B_ARR[@]} \
                --solvers qoco-gpu \
                --n-repeats "$N_REPEATS" --tol "$TOL" \
                --max-iter "$MAX_ITER" \
                --save "$out_json" --merge \
                || echo "  WARNING: qoco-gpu run for $tag exited non-zero (partial results merged)"

            # Re-plot this config so its figures include the merged qoco-gpu data.
            $PYTHON plot_results.py "$out_json" --no-show
        done
    else
        echo
        echo "conda env '$QOCO_ENV' has no importable qoco; skipping qoco-gpu pass."
        echo "  (set it up with cuDSS 0.7 + qoco, or pass RUN_QOCO=0 to silence.)"
    fi
fi

echo "All configs done. Results and figures are under ${RESULTS_DIR}/."
