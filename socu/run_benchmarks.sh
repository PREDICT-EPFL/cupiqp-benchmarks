#!/usr/bin/env bash
# Sweep the socu-vs-cuDSS block-tridiagonal benchmark over several (N, n)
# configurations and a range of batch sizes. For each config
# benchmark_socu_vs_cudss.py times one full batched solve (factor + solve) for
# both backends, then plot_results.py renders results/<tag>_time.pdf.
#
# Requires the `cupiqp` conda env (socu, cupiqp, cupy, warp, nvmath). Either
# activate it first:
#     conda activate cupiqp
#     ./run_benchmarks.sh
# or run the whole script under the env without activating:
#     PYTHON="conda run -n cupiqp python" ./run_benchmarks.sh
#
# Per config: writes results/<tag>.json, results/<tag>.log and (unless
# --no-plot) results/<tag>_time.pdf.
#
# Usage:
#     ./run_benchmarks.sh               # all configs, with plots
#     ./run_benchmarks.sh --no-plot     # skip plotting (faster, headless)
#     ./run_benchmarks.sh --dtype f32   # extra flags forwarded to the python script
#
# Override the sweep knobs via env vars, e.g.
#     DTYPE=f32 SEED=1 ./run_benchmarks.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"

# ----- edit this list to define the sweep -----
# Format: "N n | b1 b2 b3 ..."   (N = horizon / number of blocks, n = block size)
# These are the (block size n, horizon N) = (5, 20), (10, 40), (20, 80) configs.
CONFIGS=(
    "20  5 | 64 128 256 512 1024 2048 4096 8192"
    "40 10 | 64 128 256 512 1024 2048 4096 8192"
    "80 20 | 64 128 256 512 1024 2048 4096 8192"
)
# ---------------------------------------------

# Precisions to sweep. Default: both double and single. Override e.g.
#     DTYPES=f64 ./run_benchmarks.sh
DTYPES="${DTYPES:-f64 f32}"
SEED="${SEED:-10}"
N_INNER="${N_INNER:-20}"
N_OUTER="${N_OUTER:-5}"
SOLVERS="${SOLVERS:-socu cudss}"

# Set XLA preallocation off in case any JAX-backed import grabs the GPU.
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

# Detect --no-plot among the forwarded args so we can skip the plot step
# without passing the (now-unknown) flag to the benchmark script.
PLOT=1
forwarded=()
for arg in "$@"; do
    if [[ "$arg" == "--no-plot" ]]; then
        PLOT=0
    else
        forwarded+=("$arg")
    fi
done

RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"

# Sweep each precision separately; each produces its own set of per-config
# results and its own combined publication figure socu_vs_cudss_<dtype>.pdf.
for DTYPE in $DTYPES; do
    all_json=()
    idx=0
    for cfg in "${CONFIGS[@]}"; do
        idx=$((idx + 1))

        shape_part="${cfg%%|*}"
        batch_part="${cfg##*|}"

        read -r N n <<< "$shape_part"
        read -ra batch_arr <<< "$batch_part"
        batch_min="${batch_arr[0]}"
        batch_max="${batch_arr[-1]}"

        tag=$(printf "cfg%02d_N%s_n%s_%s_B%s-%s" \
            "$idx" "$N" "$n" "$DTYPE" "$batch_min" "$batch_max")
        out_json="${RESULTS_DIR}/${tag}.json"
        out_log="${RESULTS_DIR}/${tag}.log"

        {
            echo "==============================================================="
            echo "  [${DTYPE}][${idx}] N=${N} (horizon), n=${n} (block size)"
            echo "  Batch sizes: ${batch_part}"
            echo "  dtype:       ${DTYPE}"
            echo "  Solvers:     ${SOLVERS}"
            echo "  Output:      ${out_json}"
            echo "==============================================================="

            $PYTHON benchmark_socu_vs_cudss.py \
                --N "$N" \
                --n "$n" \
                --batch-sizes $batch_part \
                --dtype "$DTYPE" \
                --seed "$SEED" \
                --n-inner "$N_INNER" \
                --n-outer "$N_OUTER" \
                --solvers $SOLVERS \
                --save "$out_json" \
                "${forwarded[@]}"

            if [[ "$PLOT" -eq 1 ]]; then
                $PYTHON plot_results.py "$out_json" --no-show
            fi
        } 2>&1 | tee "$out_log"

        all_json+=("$out_json")
    done

    # Combined publication figure across all configs for this precision.
    if [[ "$PLOT" -eq 1 ]]; then
        $PYTHON plot_results.py "${all_json[@]}" \
            --combined "${RESULTS_DIR}/socu_vs_cudss_${DTYPE}.pdf" --no-show
    fi
done

echo
echo "Done. Outputs in $SCRIPT_DIR/$RESULTS_DIR/"
