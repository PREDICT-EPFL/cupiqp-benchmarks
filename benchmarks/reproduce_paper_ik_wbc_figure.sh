#!/usr/bin/env bash
# Reproduce the IK + WBC figure of the paper (batched solve time and iterations on Franka, ALOHA, G1,
# G1 with hands and the G1 WBC QPs):
#
#   bash benchmarks/reproduce_paper_ik_wbc_figure.sh
#
# Before running: pip install -e . , bash solver_interface/cpu_solvers/build_cpu_solvers.sh and
# bash benchmarks/ik/generate_data.sh and bash benchmarks/wbc/generate_data.sh. The script checks these first, then
#   1. times every solver on every problem set and batch size   -> benchmarks/ik/results/ik_<TAG>.json
#   2. records the iterations of every solve                    -> benchmarks/ik/results/ik_iterations_<TAG>.json
#   3. draws the figure     -> benchmarks/ik/results/figures/ik_scaling_time_and_iterations.pdf (and the other IK figures)
#
# Run it on an otherwise idle machine: other GPU processes or CPU load next to the pinned PIQP threads distort the timings.
# Environment variables:
#   PYTHON      Python of the benchmark environment            (default python)
#   PIQP_CPUS   cores of the 8 PIQP threads, one per core      (default 0-7, the performance cores of the paper's CPU)
#   TAG         suffix of the result files                     (default paper)
#   SKIP_GPU_CHECK=1   run even if other processes use the GPU
set -euo pipefail

IK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ik"
ROOT="$(cd "$IK/../.." && pwd)"
PYTHON="${PYTHON:-python}"
PIQP_CPUS="${PIQP_CPUS:-0-7}"
TAG="${TAG:-paper}"
ROBOTS=(franka_droid aloha_tape g1 g1_hands g1_wbc)
BATCH_SIZES=(64 128 256 512 1024 2048 4096 8192 16384)
SOLVERS=(cupiqp-dense cupiqp-sparse moreau qpax piqp-omp-sparse)

log() { printf '\n== %s\n' "$*"; }
cd "$ROOT"

# 0. Environment ---------------------------------------------------------------------------------------------------
log "Checking the environment ($PYTHON)"
"$PYTHON" - "$ROOT" <<'PYEOF'
import importlib.util, os, sys
root = sys.argv[1]
problems = []
for pkg in ["cupiqp", "moreau", "qpax", "jax", "piqp", "torch"]:
    if importlib.util.find_spec(pkg) is None:
        problems.append(f"Python package {pkg} is missing: run  pip install -e .")
if not os.path.exists(os.path.join(root, "solver_interface", "cpu_solvers", "piqp_batched", "cpp", "build", "libpiqp_batched.so")):
    problems.append("libpiqp_batched.so is missing: run  bash solver_interface/cpu_solvers/build_cpu_solvers.sh")
data = [f"benchmarks/ik/data/{r}.npz" for r in ["franka_droid", "aloha_tape", "g1", "g1_hands"]] + ["benchmarks/wbc/data/unified.npz"]
for path in data:
    if not os.path.exists(os.path.join(root, path)):
        problems.append(f"{path} is missing: run  bash {os.path.dirname(os.path.dirname(path))}/generate_data.sh")
if problems:
    print("\n".join(dict.fromkeys(problems)))
    sys.exit(1)
print("packages, the PIQP baseline and the data found")
PYEOF
if [[ "${SKIP_GPU_CHECK:-0}" != "1" ]] && command -v nvidia-smi >/dev/null; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
  if [[ -n "$busy" ]]; then
    echo "Other processes use the GPU and would distort the timings (set SKIP_GPU_CHECK=1 to run anyway):"
    echo "$busy"
    exit 1
  fi
fi

# 1. Timings -------------------------------------------------------------------------------------------------------
log "Timings -> benchmarks/ik/results/ik_$TAG.json"
"$PYTHON" "$IK/run_ik_benchmark.py" --robots "${ROBOTS[@]}" --batch-sizes "${BATCH_SIZES[@]}" \
  --solvers "${SOLVERS[@]}" --piqp-cpus "$PIQP_CPUS" --json "ik_$TAG.json"

# 2. Iterations ----------------------------------------------------------------------------------------------------
log "Iterations -> benchmarks/ik/results/ik_iterations_$TAG.json"
"$PYTHON" "$IK/run_ik_iterations.py" --robots "${ROBOTS[@]}" --batch-sizes "${BATCH_SIZES[@]}" \
  --piqp-cpus "$PIQP_CPUS" --json "ik_iterations_$TAG.json"

# 3. Figure --------------------------------------------------------------------------------------------------------
log "Figures -> benchmarks/ik/results/figures/"
"$PYTHON" "$IK/plot_ik_scaling.py" "$IK/results/ik_$TAG.json" --iterations "$IK/results/ik_iterations_$TAG.json"
