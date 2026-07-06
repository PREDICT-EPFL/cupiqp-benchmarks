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
# Override knobs via environment, e.g.:
#   N_REPEATS=5 ./run_benchmarks.sh
#   PYTHON=python3.12 ./run_benchmarks.sh
#   WEIGHT_PERTURB=0.3 ./run_benchmarks.sh                  # cost-weight spread
#   X0_BOUND_HI=3.0 ./run_benchmarks.sh                     # wider x0 range
set -euo pipefail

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
SOLVERS="${SOLVERS:-cupiqp-ocp cupiqp-sparse piqp-multistage hpipm}"

mkdir -p "$DATASET_DIR"

# "M N | batch_sizes ..."
CONFIGS=(
    "3 20 | 64 128 256 512 1024 2048 4096"
    "5 40 | 64 128 256 512 1024 2048 4096"
    "10 80 | 64 128 256 512 1024 2048 4096"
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

    # Plot at the end of each config (figures saved as PDF next to the JSON).
    $PYTHON plot_results.py "$out_json" --no-show
done

echo "All configs done. Results and figures are under ${RESULTS_DIR}/."
