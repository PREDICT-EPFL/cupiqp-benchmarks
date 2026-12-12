#!/usr/bin/env bash
# Generate every QP data set of the IK benchmark from real motion data, in one go.
#
# Written to benchmarks/ik/data/:
#   g1.npz, talos.npz, g1_hands.npz   Unitree G1, Talos and G1 with hands (n = 35, 36, 49): LAFAN1 motion capture retargeted by GMR
#   franka_droid.npz      Franka Panda: DROID teleoperation (one Parquet shard)
#   aloha_tape.npz        two ViperX 300S arms: ALOHA Static Tape teleoperation
# (and a .json with the settings next to franka_droid and aloha_tape)
#
# What it does (each step is skipped if its output exists; FORCE=1 redoes everything):
#   1. creates a Python environment (default ~/.venv_gmr) with pin, pin-pink, mink, mujoco, qpsolvers[daqp],
#      CPU torch, pandas, pyarrow, huggingface_hub and the GMR package;
#   2. clones GMR (MIT) and downloads the LAFAN1 BVH files (CC BY-NC-ND 4.0, ~140 MB);
#   3. downloads the numeric Parquet files of the DROID and ALOHA datasets from Hugging Face
#      (no videos; ~90 MB);
#   4. records the QPs of GMR on LAFAN1 for G1, Talos and G1 with hands (generate_retargeting_ik_problems.py);
#   5. builds the DROID and ALOHA QPs (generate_teleop_ik_problems.py).
#
# It needs internet access and uses only the CPU. Settings can be overridden through environment variables:
#   IK_DATA_VENV   Python environment of GMR     (default ~/.venv_gmr)
#   GMR_DIR        where GMR is cloned           (default ~/Documents/solvers/GMR)
#   PROCESSES      parallel processes for GMR    (default 12)
#   COUNT_GMR      QPs kept per humanoid         (default 16384)
#   COUNT_TELEOP   QPs per DROID / ALOHA data set (default 20000)
#   FORCE          1 = regenerate existing data  (default 0)
#
#   bash benchmarks/ik/generate_data.sh
set -euo pipefail

IK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${IK_DATA_VENV:-$HOME/.venv_gmr}"
GMR_DIR="${GMR_DIR:-$HOME/Documents/solvers/GMR}"
PROCESSES="${PROCESSES:-12}"
COUNT_GMR="${COUNT_GMR:-16384}"
COUNT_TELEOP="${COUNT_TELEOP:-20000}"
FORCE="${FORCE:-0}"
RAW="$IK/raw"
PY="$VENV/bin/python"

log() { printf '\n== %s\n' "$*"; }
have() { [[ "$FORCE" != "1" && -s "$1" ]]; }

# 1. Python environment -----------------------------------------------------------------------------------------
log "Python environment: $VENV"
if [[ ! -x "$PY" ]]; then
  python3 -m venv "$VENV"
fi
if ! "$PY" -c "import pinocchio, pink, mink, mujoco, qpsolvers, daqp, torch, pandas, pyarrow, huggingface_hub" 2>/dev/null; then
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q numpy scipy rich tqdm natsort psutil loop_rate_limiters imageio opencv-python-headless \
      redis protobuf mink mujoco "qpsolvers[daqp]" pin pin-pink robot_descriptions pandas pyarrow huggingface_hub
  "$PY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu      # GMR imports torch (CPU is enough)
fi

# 2. GMR and the LAFAN1 motion capture -----------------------------------------------------------------------------
log "GMR and LAFAN1: $GMR_DIR"
if [[ ! -d "$GMR_DIR/general_motion_retargeting" ]]; then
  mkdir -p "$(dirname "$GMR_DIR")"
  git clone --depth 1 https://github.com/YanjieZe/GMR "$GMR_DIR"
fi
"$PY" -m pip install -q --no-deps -e "$GMR_DIR"
if [[ "$FORCE" == "1" || -z "$(ls "$GMR_DIR"/data/*.bvh 2>/dev/null | head -1)" ]]; then
  mkdir -p "$GMR_DIR/data"
  curl -L --fail -o "$GMR_DIR/data/lafan1.zip" \
      "https://github.com/ubisoft/ubisoft-laforge-animation-dataset/raw/master/lafan1/lafan1.zip"
  unzip -qo "$GMR_DIR/data/lafan1.zip" -d "$GMR_DIR/data"
fi

# 3. Numeric Parquet files of DROID and ALOHA (no videos) --------------------------------------------------------------
log "DROID and ALOHA Parquet files: $RAW"
if [[ "$FORCE" == "1" || ! -s "$RAW/droid/data/chunk-000/file-000.parquet" ]]; then
  "$PY" - "$RAW" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
raw = sys.argv[1]
snapshot_download("lerobot/droid_1.0.1", repo_type="dataset", local_dir=f"{raw}/droid",
                  allow_patterns=["data/chunk-000/file-000.parquet", "meta/info.json", "meta/tasks.parquet", "README.md"])
PYEOF
fi
if [[ "$FORCE" == "1" || ! -s "$RAW/aloha_static_tape/data/chunk-000/file-000.parquet" ]]; then
  "$PY" - "$RAW" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
raw = sys.argv[1]
snapshot_download("lerobot/aloha_static_tape", repo_type="dataset", local_dir=f"{raw}/aloha_static_tape",
                  allow_patterns=["data/**", "meta/**", "README.md"])
PYEOF
fi

# 4. G1 and Talos: QPs of GMR on LAFAN1 ----------------------------------------------------------------------------
log "G1 and Talos (GMR on LAFAN1)"
if have "$IK/data/g1.npz" && have "$IK/data/talos.npz" && have "$IK/data/g1_hands.npz"; then
  echo "ik/data/g1.npz, talos.npz and g1_hands.npz exist, skipping"
else
  "$PY" "$IK/generate_retargeting_ik_problems.py" --lafan1 "$GMR_DIR/data" --count "$COUNT_GMR" --processes "$PROCESSES"
fi

# 5. Franka (DROID) and two ALOHA arms ---------------------------------------------------------------------------------
log "Franka (DROID) and ALOHA"
if have "$IK/data/franka_droid.npz" && have "$IK/data/aloha_tape.npz"; then
  echo "ik/data/franka_droid.npz and aloha_tape.npz exist, skipping"
else
  "$PY" "$IK/generate_teleop_ik_problems.py" --count "$COUNT_TELEOP"
fi

log "Done"
"$PY" - "$IK" <<'PYEOF'
import os, sys
import numpy as np
here = sys.argv[1]
for name in ["franka_droid", "aloha_tape", "g1", "talos", "g1_hands"]:
    d = np.load(os.path.join(here, "data", f"{name}.npz"))
    print(f"ik/data/{name}.npz: {d['q'].shape[0]} QPs, n = {d['q'].shape[1]}, {d['h'].shape[1]} inequality rows")
PYEOF
