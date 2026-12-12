#!/usr/bin/env bash
# Reproduce the differentiable-MPC results of the paper: the learning figure, the time breakdown of one Adam step,
# the Adam-step time table and the HPIPM comparison.
#
#   bash benchmarks/reproduce_paper_diff_mpc_figure.sh
#
# Before running: pip install -e . and bash solver_interface/cpu_solvers/build_cpu_solvers.sh (HPIPM); the figure is
# typeset with LaTeX (a TeX installation with the mathptmx package). The script checks these first, then
#   1. trains the MPC weights with every solver (B = 256, 60 Adam steps of 40-step rollouts, profiled) and evaluates
#      them on the held-out rollouts                         -> outputs/development_b256_<solver>/
#   2. draws the learning figure and the time-breakdown table -> outputs/paper_tables_b256/learning_combined.pdf, time_breakdown_table.tex
#   3. times one Adam step at B = 64, 256, 1024 on identical QPs (initial weights, one fixed batch)
#                                                             -> outputs/adam_step_fixed40_<solver>.json / .md
#   4. times the forward solves of HPIPM (8 CPU threads) next to cuPIQP-multistage -> outputs/hpipm_forward_r40.json
#
# Run it on an otherwise idle machine: other GPU processes or CPU load distort the timings. It refuses to overwrite the
# results of an earlier run (move outputs/ away first).
# Environment variables:
#   PYTHON      Python of the benchmark environment       (default python)
#   HPIPM_CPUS  cores of the 8 HPIPM threads              (default 0-7, the performance cores of the paper's CPU)
#   SKIP_GPU_CHECK=1   run even if other processes use the GPU
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/diff_linear_mpc"
ROOT="$(cd "$HERE/../.." && pwd)"
PYTHON="${PYTHON:-python}"
HPIPM_CPUS="${HPIPM_CPUS:-0-7}"
CONFIG=development_b256
SOLVERS=(qpax cupiqp-multistage cupiqp-sparse cupiqp moreau)
export TF_CPP_MIN_LOG_LEVEL=3          # silences the XLA compile messages of QPAX

log() { printf '\n== %s\n' "$*"; }
cd "$HERE"

# 0. Environment ---------------------------------------------------------------------------------------------------
log "Checking the environment ($PYTHON)"
"$PYTHON" - "$ROOT" <<'PYEOF'
import importlib.util, os, shutil, sys
root = sys.argv[1]
problems = []
for pkg in ["cupiqp", "moreau", "qpax", "jax", "torch", "cvxpy", "matplotlib"]:
    if importlib.util.find_spec(pkg) is None:
        problems.append(f"Python package {pkg} is missing: run  pip install -e .")
if not os.path.exists(os.path.join(root, "solver_interface", "cpu_solvers", "hpipm_batched", "cpp", "build", "libhpipm_batched.so")):
    problems.append("libhpipm_batched.so is missing: run  bash solver_interface/cpu_solvers/build_cpu_solvers.sh")
if shutil.which("latex") is None:
    problems.append("latex is missing: the learning figure is typeset with LaTeX (e.g. sudo apt install texlive-latex-extra cm-super dvipng)")
if problems:
    print("\n".join(dict.fromkeys(problems)))
    sys.exit(1)
print("packages, the HPIPM baseline and LaTeX found")
PYEOF
existing=()
for S in "${SOLVERS[@]}"; do
  [[ -e "outputs/${CONFIG}_$S" ]] && existing+=("outputs/${CONFIG}_$S")
  [[ -e "outputs/adam_step_fixed40_$S.json" ]] && existing+=("outputs/adam_step_fixed40_$S.json")
done
for f in outputs/paper_tables_b256 outputs/hpipm_forward_r40.json; do
  [[ -e "$f" ]] && existing+=("$f")
done
if (( ${#existing[@]} )); then
  echo "Results of an earlier run exist; move them away first (e.g. mv outputs outputs_old):"
  printf '  %s\n' "${existing[@]}"
  exit 1
fi
if [[ "${SKIP_GPU_CHECK:-0}" != "1" ]] && command -v nvidia-smi >/dev/null; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
  if [[ -n "$busy" ]]; then
    echo "Other processes use the GPU and would distort the timings (set SKIP_GPU_CHECK=1 to run anyway):"
    echo "$busy"
    exit 1
  fi
fi
mkdir -p outputs/paper_tables_b256

# 1. Training and held-out evaluation, one process per solver -----------------------------------------------------
for S in "${SOLVERS[@]}"; do
  log "Training with $S -> outputs/${CONFIG}_$S"
  "$PYTHON" train.py --config "$CONFIG" --solver "$S" --profile --val-every 5 --out "outputs/${CONFIG}_$S"
  "$PYTHON" evaluate.py --run "outputs/${CONFIG}_$S" --split heldout
done

# 2. Learning figure and time-breakdown table ----------------------------------------------------------------------
log "Learning figure and time-breakdown table -> outputs/paper_tables_b256/"
"$PYTHON" plot_paper_learning.py --config "$CONFIG" --out outputs/paper_tables_b256
"$PYTHON" plot_paper_learning_combined.py --config "$CONFIG" --out outputs/paper_tables_b256

# 3. Time of one Adam step on identical QPs ------------------------------------------------------------------------
for S in "${SOLVERS[@]}"; do
  log "Adam step with $S -> outputs/adam_step_fixed40_$S.json"
  "$PYTHON" benchmark_adam_step.py --solvers "$S" --batch-sizes 64 256 1024 --steps 20 --rollout-steps 40 \
    --freeze-weights --tag "fixed40_$S"
done

# 4. HPIPM forward solves ------------------------------------------------------------------------------------------
log "HPIPM forward solves -> outputs/hpipm_forward_r40.json"
"$PYTHON" benchmark_hpipm_forward.py --rollout-steps 40 --cpus "$HPIPM_CPUS" --out outputs/hpipm_forward_r40.json

log "Done: outputs/paper_tables_b256/learning_combined.pdf, time_breakdown_table.tex, outputs/adam_step_fixed40_*.md, outputs/hpipm_forward_r40.json"
