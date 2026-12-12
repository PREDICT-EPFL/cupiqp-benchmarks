#!/usr/bin/env bash
# For each clip: solve its most dynamic 10 s window with cuPIQP, plot forces and torques, and render the MuJoCo video with the contact forces.
#   bash benchmarks/wbc/render_all_motions.sh [clip ...]
# Uses the python on PATH (set PY to use another one).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python}"
CLIPS=("$@")
if [[ ${#CLIPS[@]} -eq 0 ]]; then
  CLIPS=(jumps1_subject1 jumps1_subject5 fight1_subject2 fight1_subject5 fightAndSports1_subject1 fightAndSports1_subject4 dance2_subject1)
fi
mkdir -p "$HERE/results/figures"
for clip in "${CLIPS[@]}"; do
  echo "== $clip"
  "$PY" "$HERE/wbc_trajectory.py" --clip "$clip" 2>&1 | grep -E "most dynamic|frames solved|wrote"
  "$PY" "$HERE/plot_wbc_trajectory.py" "$HERE/results/trajectory_$clip.npz" --out "$HERE/results/figures/forces_$clip.pdf" 2>&1 | grep -E "wrote|Error"
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 "$PY" "$HERE/render_wbc_video.py" "$HERE/results/trajectory_$clip.npz" \
      --out "$HERE/results/figures/video_$clip.mp4" 2>&1 | grep -E "wrote|Error"
done
