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
# qoco-gpu and moreau cannot run in this env (cuDSS 0.8, needed by
# cuPIQP); both are built against cuDSS 0.7. So per config, right after the
# main sweep, they run in the "$CUDSS07_ENV" conda env (cuDSS 0.7) and write
# DIRECTLY into that config's <tag>.json via --merge, BEFORE the plots are
# drawn -- so every figure includes the complete solver set. moreau uses its
# NATIVE batched interface with both KKT backends: moreau-cudss (GPU) and
# moreau-qdldl (CPU, pinned to ONE core -- same single-threaded protocol as
# the projection benchmark). Set RUN_CUDSS07=0 to skip them.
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

# qoco-gpu and moreau run in a SEPARATE conda env: both are built against
# cuDSS 0.7.x, but this env pins cuDSS 0.8 for cuPIQP (via nvmath) and the two
# cuDSS majors share a soname, so they cannot coexist in one process. Per
# config we run them in "$CUDSS07_ENV" (which must provide qoco / moreau + cuDSS
# 0.7) and merge their results into that config's <tag>.json. Set RUN_CUDSS07=0
# to skip this entirely.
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
        CUDSS07_SOLVERS+=("moreau-cudss" "moreau-qdldl")
    fi
    if [[ ${#CUDSS07_SOLVERS[@]} -eq 0 ]]; then
        echo "conda env '$CUDSS07_ENV' has neither qoco nor moreau importable; the"
        echo "cuDSS-0.7 solvers will be skipped. (Set the env up with cuDSS 0.7 +"
        echo "qoco / moreau, or pass RUN_CUDSS07=0 to silence this note.)"
    fi
fi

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

        # cuDSS-0.7 solvers (qoco-gpu, moreau) for THIS config, right
        # after the main sweep: they run in the "$CUDSS07_ENV" conda env and write
        # DIRECTLY into the existing main JSON (--merge folds them in, leaving
        # every other solver intact -- no temporary side file), so the plot
        # below sees the complete solver set.
        if [[ ${#CUDSS07_SOLVERS[@]} -gt 0 && -f "$out_json" ]]; then
            echo
            echo "  Running cuDSS-0.7 solvers (${CUDSS07_SOLVERS[*]}) in conda env '$CUDSS07_ENV' ..."
            cudss07_python benchmark_chain_mass_batched.py \
                --data-file "$dataset" \
                --batch-sizes ${B_ARR[@]} \
                --solvers "${CUDSS07_SOLVERS[@]}" \
                --n-repeats "$N_REPEATS" --tol "$TOL" \
                --max-iter "$MAX_ITER" \
                --save "$out_json" --merge \
                || echo "  WARNING: cuDSS-0.7 run for $tag exited non-zero (partial results merged)"
        fi
    } 2>&1 | tee "$out_log"

    # Plot at the end of each config (figures saved as PDF next to the JSON):
    # the per-config solve-time/throughput panels and the speedup-over-HPIPM
    # figure for this config, so a figure is available as soon as the config is
    # done rather than only after the whole sweep. Legends land on the first
    # config only; the later figures share them (paper-stacking layout).
    leg_flag=""
    [[ "$cfg_id" -gt 1 ]] && leg_flag="--no-legend"
    $PYTHON plot_results.py "$out_json" --no-show $leg_flag
done

echo "All configs done. Results and figures are under ${RESULTS_DIR}/."
