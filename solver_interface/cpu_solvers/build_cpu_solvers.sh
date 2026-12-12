#!/usr/bin/env bash
# Clone and build the batched CPU baselines (PIQP and HPIPM with OpenMP), so that
# solver_interface.cpu_solvers finds their shared libraries:
#
#   bash solver_interface/cpu_solvers/build_cpu_solvers.sh
#
# Builds
#   solver_interface/cpu_solvers/piqp_batched/cpp/build/libpiqp_batched.so    (PIQP v0.6.2, fetched by CMake)
#   solver_interface/cpu_solvers/hpipm_batched/cpp/build/libhpipm_batched.so  (HPIPM + BLASFEO, cloned into external/)
#
# Needs git, cmake, make, gcc/g++ with OpenMP and Eigen 3 (Ubuntu: sudo apt install build-essential cmake libeigen3-dev).
# Environment variables:
#   EXTERNAL        where BLASFEO and HPIPM are cloned and built  (default: <repository root>/external)
#   BLASFEO_TARGET  BLASFEO kernel set (default X64_INTEL_HASWELL, any AVX2 x86 CPU; see blasfeo/Makefile.rule)
#   HPIPM_TARGET    HPIPM target (default AVX; GENERIC for CPUs without AVX)
#   JOBS            parallel build jobs (default: number of cores)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
EXTERNAL="${EXTERNAL:-$ROOT/external}"
BLASFEO_TARGET="${BLASFEO_TARGET:-X64_INTEL_HASWELL}"
HPIPM_TARGET="${HPIPM_TARGET:-AVX}"
JOBS="${JOBS:-$(nproc)}"
BLASFEO_COMMIT=0ab5db32      # versions used for the paper
HPIPM_COMMIT=e4e34b3

log() { printf '\n== %s\n' "$*"; }

clone() {   # url dir commit
  if [[ ! -d "$2/.git" ]]; then
    git clone "$1" "$2"
  fi
  git -C "$2" fetch --quiet origin
  git -C "$2" checkout --quiet "$3"
}

mkdir -p "$EXTERNAL"

log "BLASFEO ($BLASFEO_TARGET) in $EXTERNAL/blasfeo"
clone https://github.com/giaf/blasfeo.git "$EXTERNAL/blasfeo" "$BLASFEO_COMMIT"
make -C "$EXTERNAL/blasfeo" -j"$JOBS" static_library TARGET="$BLASFEO_TARGET"

log "HPIPM ($HPIPM_TARGET) in $EXTERNAL/hpipm"
clone https://github.com/giaf/hpipm.git "$EXTERNAL/hpipm" "$HPIPM_COMMIT"
# libhpipm.so links the static BLASFEO library, so it needs no other shared library at run time.
make -C "$EXTERNAL/hpipm" -j"$JOBS" shared_library TARGET="$HPIPM_TARGET" BLASFEO_PATH="$EXTERNAL/blasfeo"

log "piqp_batched"
cmake -S "$HERE/piqp_batched/cpp" -B "$HERE/piqp_batched/cpp/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$HERE/piqp_batched/cpp/build" -j"$JOBS"

log "hpipm_batched"
cmake -S "$HERE/hpipm_batched/cpp" -B "$HERE/hpipm_batched/cpp/build" -DCMAKE_BUILD_TYPE=Release \
  -DHPIPM_DIR="$EXTERNAL/hpipm" -DBLASFEO_INCLUDE_DIR="$EXTERNAL/blasfeo/include"
cmake --build "$HERE/hpipm_batched/cpp/build" -j"$JOBS"

log "Done"
ls -l "$HERE/piqp_batched/cpp/build/libpiqp_batched.so" "$HERE/hpipm_batched/cpp/build/libhpipm_batched.so"
