#!/usr/bin/env bash
# Run the batched chain-of-mass OCP-QP benchmark over two problem sizes and plot.
#
# Each config is "M N | batch_sizes ...": M masses, horizon N, then the batch
# sweep. Results (JSON + log) and figures (PDF) are written under results/.
# Plotting runs at the end of each config.
#
# Override knobs via environment, e.g.:
#   N_REPEATS=5 ./run_benchmarks.sh
#   PYTHON=python3.12 ./run_benchmarks.sh
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
RESULTS_DIR="results"
N_REPEATS="${N_REPEATS:-10}"
TOL="${TOL:-1e-6}"
MAX_ITER="${MAX_ITER:-300}"
SEED="${SEED:-0}"
SOLVERS="${SOLVERS:-cupiqp-ocp cupiqp-sparse piqp-multistage hpipm}"

mkdir -p "$RESULTS_DIR"

# "M N | batch_sizes ..."
CONFIGS=(
    "3 20 | 64 128 256 512 1024 2048"
    "5 40 | 64 128 256 512 1024 2048"
    "10 80 | 64 128 256 512 1024 2048"
    # "3 20 | 128"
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
    out_json="${RESULTS_DIR}/${tag}.json"
    out_log="${RESULTS_DIR}/${tag}.log"

    echo "============================================================"
    echo "Config $cfg_id: M=$M N=$N batches=[$batches]"
    echo "  -> $out_json"
    echo "============================================================"

    {
        $PYTHON benchmark_chain_mass_batched.py \
            --num-masses "$M" --horizon "$N" \
            --batch-sizes ${B_ARR[@]} \
            --solvers $SOLVERS \
            --n-repeats "$N_REPEATS" --tol "$TOL" \
            --max-iter "$MAX_ITER" --seed "$SEED" \
            --save "$out_json"
    } 2>&1 | tee "$out_log"

    # Plot at the end of each config (figures saved as PDF next to the JSON).
    $PYTHON plot_results.py "$out_json" --no-show
done

echo "All configs done. Results and figures are under ${RESULTS_DIR}/."
