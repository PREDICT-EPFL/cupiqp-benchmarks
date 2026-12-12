#!/usr/bin/env bash
# Generate the QP data of the WBC benchmark from the LAFAN1 G1 retargeting, in one go.
#
# Written to benchmarks/wbc/data/:
#   unified.npz     Unitree G1 whole-body control QPs (n = 76) of every contact mode, with the reference solutions
#   summary.json    filtering counts, parameters and the frames whose QP is infeasible (dropped)
#
# What it does (skipped if unified.npz exists; FORCE=1 redoes it):
#   1. downloads the G1 split of the LAFAN1 Retargeting Dataset (CC BY-NC-ND 4.0, CSV only) into raw/ (download_lafan1.py);
#   2. builds one QP per valid frame and solves it with Clarabel as the reference (generate_wbc_problems.py).
#
# It needs internet access and uses only the CPU. Environment variables:
#   PYTHON   Python of the benchmark environment (pip install -e .)   (default python)
#   FORCE    1 = regenerate existing data                              (default 0)
#
#   bash benchmarks/wbc/generate_data.sh
set -euo pipefail

WBC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"

if [[ "${FORCE:-0}" != "1" && -s "$WBC/data/unified.npz" ]]; then
  echo "wbc/data/unified.npz exists, skipping (FORCE=1 regenerates it)"
  exit 0
fi
"$PYTHON" "$WBC/download_lafan1.py"
"$PYTHON" "$WBC/generate_wbc_problems.py"
