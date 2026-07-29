#!/usr/bin/env bash
# Regenerate EVERY figure of the projection benchmark from the JSON files
# already on disk -- no solver is run. Use this after editing a plot script
# (styles, labels, layout) or after benchmark JSONs changed, to bring all
# PDFs back in sync with the data.
#
# The set of configs is DISCOVERED from results/ill_cond/cfg*.json (temporary
# side files from unfinished merges are skipped), so the script needs no
# editing when CONFIGS change in run_benchmarks_illcond.sh.
#
# Figures produced per config JSON:
#   plot_results_barplot.py   <tag>_solve_time_barplot.pdf (bars + max iter)
#   plot_results_lineplot.py  <tag>_solve_time_throughput.pdf
#                             <tag>_solve_time_throughput_no_stacked.pdf (--no-stacked)
#   plot_iteration_panels.py  <tag>_iteration_panels.pdf + iteration_panels.log
#   plot_combined_panels.py   <tag>_combined_panels.pdf
#
# Usage:
#     ./update_plots.sh                          # default results/ill_cond
#     RESULTS_DIR=results/well_cond ./update_plots.sh
#     PYTHON="conda run -n cupiqp python" ./update_plots.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"
RESULTS_DIR="${RESULTS_DIR:-results/ill_cond}"

# ---- discover the config JSONs (skip temporary merge side files) ----------
jsons=()
for f in "$RESULTS_DIR"/cfg*.json; do
    [[ -e "$f" ]] || continue
    case "$f" in
        *_qoco.json|*_moreau.json|*_msplit.json|*_qdldl.json|*_faer.json|*_cudss07.json)
            continue ;;
    esac
    jsons+=("$f")
done
if [[ ${#jsons[@]} -eq 0 ]]; then
    echo "No config JSONs found under $RESULTS_DIR -- nothing to plot." >&2
    exit 1
fi
echo "Found ${#jsons[@]} config JSON(s) under $RESULTS_DIR:"
printf '  %s\n' "${jsons[@]}"

# ---- per-config figures (legends only on the FIRST config) -----------------
first=1
for j in "${jsons[@]}"; do
    echo
    echo "== per-config figures: $j =="
    if [[ "$first" -eq 1 ]]; then
        "$PYTHON" plot_results_barplot.py "$j" --no-show
        "$PYTHON" plot_results_lineplot.py "$j" --no-show
        "$PYTHON" plot_results_lineplot.py "$j" --no-show --no-stacked
        first=0
    else
        "$PYTHON" plot_results_barplot.py "$j" --no-show --no-legend
        "$PYTHON" plot_results_lineplot.py "$j" --no-show --no-legend
        "$PYTHON" plot_results_lineplot.py "$j" --no-show --no-legend --no-stacked
    fi
done

# ---- cross-config panel figures --------------------------------------------
echo
echo "== iteration panels =="
"$PYTHON" plot_iteration_panels.py "${jsons[@]}"

echo
echo "== combined solve time + iteration panels =="
"$PYTHON" plot_combined_panels.py "${jsons[@]}"

echo
echo "All plots updated from $RESULTS_DIR."
