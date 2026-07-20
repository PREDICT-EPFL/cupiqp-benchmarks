#!/usr/bin/env bash
# Sweep the chain-mass OCP benchmark over horizon N for two chain sizes.
#
# For each M in {10, 20} the full horizon sweep N = 16, 32, 64, ..., 2048 is
# run in one invocation (benchmark_chain_mass.py double-loops M then N), and
# the result is written to results/benchmark_chain_mass_M<M>_N16-2048.json,
# then plotted to a sibling .pdf.
#
# Usage:
#     ./run_benchmarks.sh                       # both M, all solvers, with plots
#     ./run_benchmarks.sh --no-plot             # skip plotting (faster, headless)
#     ./run_benchmarks.sh --device gpu          # extra flags forwarded to
#     ./run_benchmarks.sh --solvers cupiqp-sparse cuclarabel
#                                               #   benchmark_chain_mass.py

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"

# ----- edit these to define the sweep -----
MASSES=(10 20)
HORIZONS=(32 64 128 256 512 1024 2048 4096)
# -------------------------------------------

# Detect --no-plot among the forwarded args so we can skip the plot step
# without passing the (unknown) flag to benchmark_chain_mass.py.
PLOT=1
forwarded=()
for arg in "$@"; do
    if [[ "$arg" == "--no-plot" ]]; then
        PLOT=0
    else
        forwarded+=("$arg")
    fi
done

mkdir -p results

n_min="${HORIZONS[0]}"
n_max="${HORIZONS[-1]}"

for M in "${MASSES[@]}"; do
    out_json="results/benchmark_chain_mass_M${M}_N${n_min}-${n_max}.json"

    echo "==============================================================="
    echo "  M=${M} masses,  horizon N: ${HORIZONS[*]}"
    echo "  Output: ${out_json}"
    echo "==============================================================="

    "$PYTHON" benchmark_chain_mass.py \
        --num_masses "$M" \
        --horizon "${HORIZONS[@]}" \
        --out_json "$out_json" \
        "${forwarded[@]}"

    if [[ "$PLOT" -eq 1 ]]; then
        "$PYTHON" plot_results.py --in "$out_json"
    fi
done

echo
echo "Done. Outputs in $SCRIPT_DIR/results/"
