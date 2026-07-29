#!/usr/bin/env bash
# Set up the two conda environments the cuPIQP benchmarks need, from scratch:
#
#   cupiqp-benchmark-1  (MAIN)  cuDSS 0.8 -- cuPIQP (via nvmath), torch, jax,
#                               qpax, jaxopt, piqp, osqp, clarabel, cuclarabel
#                               (Julia), HPIPM (compiled from source)
#   cupiqp-benchmark-2          cuDSS 0.7 -- qoco-gpu and moreau, which are
#                               built against cuDSS 0.7.x and CANNOT share a
#                               process (or env) with cuDSS 0.8: the two
#                               majors have the same soname (libcudss.so.0)
#
# The benchmark drivers run everything in env 1 and shell out to env 2 only
# for the cuDSS-0.7 solvers (see the cuDSS-0.7 pass in the run_benchmarks
# scripts). After this script finishes:
#
#     conda activate cupiqp-benchmark-1
#     CUDSS07_ENV=cupiqp-benchmark-2 ./batch/projection_to_polyhedron/run_benchmarks_illcond.sh
#     CUDSS07_ENV=cupiqp-benchmark-2 ./batch/chain_mass_ocp/run_benchmarks.sh
#
# Sources that are NOT on PyPI are cloned into $SRC_DIR and installed from
# the working tree:
#   - cuPIQP        https://github.com/PREDICT-EPFL/cupiqp  (pip install ./cupiqp)
#   - BLASFEO+HPIPM https://github.com/giaf/{blasfeo,hpipm} (compiled, then the
#                   python interface installed; libhpipm.so is put on the env's
#                   LD_LIBRARY_PATH via an activation hook)
#
# Knobs (environment variables):
#     ENV1=cupiqp-benchmark-1   name of the main (cuDSS 0.8) env
#     ENV2=cupiqp-benchmark-2   name of the cuDSS 0.7 env
#     SRC_DIR=$PWD/external     where cupiqp/blasfeo/hpipm are cloned
#     BLASFEO_TARGET=X64_INTEL_HASWELL   BLASFEO arch target for the make
#                                    flow (AVX2+FMA, right for most modern
#                                    x86-64; GENERIC is the portable
#                                    fallback, X64_INTEL_SKYLAKE_X for
#                                    AVX-512 machines)
#     SKIP_JULIA=1              skip the cuclarabel Julia packages
#     SKIP_HPIPM=1              skip the BLASFEO/HPIPM build
#     SKIP_ENV2=1               skip the cuDSS-0.7 env entirely
#     USE_PIP=1                 force plain pip even when uv is installed
#     DRY_RUN=1                 print the commands without running them

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ENV1="${ENV1:-cupiqp-benchmark-1}"
ENV2="${ENV2:-cupiqp-benchmark-2}"
SRC_DIR="${SRC_DIR:-$SCRIPT_DIR/external}"
BLASFEO_TARGET="${BLASFEO_TARGET:-X64_INTEL_HASWELL}"
PYTHON_VERSION="3.12"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
CUDSS_08="nvidia-cudss-cu13==0.8.0.10"   # required by cuPIQP via nvmath-python
CUDSS_07="nvidia-cudss-cu13==0.7.1.6"    # required by qoco-cuda and moreau-cuda13

# Echo every command; run it unless DRY_RUN is set.
run() {
    echo "+ $*"
    [[ -n "${DRY_RUN:-}" ]] || "$@"
}

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not on PATH." >&2
    exit 1
fi
CONDA_BASE="$(conda info --base)"

# Create a conda env (if absent); installs go through the env's own
# interpreter, so no activation is needed inside this script.
ensure_env() {
    local name="$1"
    if conda env list | awk '{print $1}' | grep -qx "$name"; then
        echo "conda env '$name' already exists -- reusing it."
    else
        run conda create -n "$name" -c conda-forge "python=$PYTHON_VERSION" -y
    fi
}

# Package installer: uv (much faster resolution/downloads) when available,
# plain pip otherwise. Both target an explicit interpreter, so the same
# call shape works for either env:  install <python> <pip args...>
if [[ -z "${USE_PIP:-}" ]] && command -v uv >/dev/null 2>&1; then
    echo "installer: uv ($(uv --version 2>/dev/null | awk '{print $2}'))"
    install() {
        local py="$1"; shift
        run uv pip install --python "$py" "$@"
    }
else
    echo "installer: pip"
    install() {
        local py="$1"; shift
        run "$py" -m pip install "$@"
    }
fi

mkdir -p "$SRC_DIR"

# Clone a repo into $SRC_DIR (skipped when the checkout is already there).
clone() {
    local url="$1" dir="$2"
    if [[ -d "$SRC_DIR/$dir/.git" ]]; then
        echo "$dir already cloned at $SRC_DIR/$dir -- reusing it."
    else
        run git clone "$url" "$SRC_DIR/$dir"
    fi
}

# ===========================================================================
# Env 1: cupiqp-benchmark-1 (MAIN, cuDSS 0.8)
# ===========================================================================
echo; echo "================ [$ENV1] main env, cuDSS 0.8 ================"
ensure_env "$ENV1"
PY1="$CONDA_BASE/envs/$ENV1/bin/python"

# ---- core scientific stack (cupy/torch/jax/nvtx are HARD deps of the
# ---- benchmark code -- see batch/solver_interface/base.py) ----------------
install "$PY1" numpy scipy nvtx cupy-cuda13x
install "$PY1" torch --index-url "$TORCH_INDEX"
install "$PY1" "jax[cuda13]"

# ---- cuDSS 0.8 (cuPIQP's nvmath-python hard-requires the 0.8 major) -------
install "$PY1" "$CUDSS_08"

# ---- cuPIQP itself, from source ------------------------------------------
# (pulls nvmath-python, socu, warp-lang; cupy was installed above)
clone https://github.com/PREDICT-EPFL/cupiqp.git cupiqp
install "$PY1" "$SRC_DIR/cupiqp"

# ---- PyPI QP solvers -------------------------------------------------------
#   piqp      CPU reference (sparse + dense)
#   osqp      single-QP benchmarks
#   clarabel  CPU Clarabel (single-QP benchmarks)
#   qpax      batched GPU (JAX)
#   jaxopt    batched GPU BoxOSQP (JAX)
install "$PY1" piqp osqp clarabel qpax jaxopt

# ---- cuclarabel: juliacall + Clarabel.jl (CuClarabel branch) + CUDA.jl ----
if [[ -z "${SKIP_JULIA:-}" ]]; then
    echo; echo "== cuclarabel: Julia 1.11 + Clarabel.jl (CuClarabel) + CUDA.jl =="
    echo "   (first run downloads CUDA.jl and precompiles -- can take 5-10 min)"
    # juliacall is PINNED to 0.9.31: the Clarabel.jl CuClarabel branch pins
    # PythonCall.jl compat to 0.9.31, and juliacall requires the EXACT matching
    # PythonCall.jl version -- a newer juliacall makes the resolve
    # unsatisfiable.
    install "$PY1" "juliacall==0.9.31"

    # Give this env its OWN Julia project (instead of juliapkg's shared
    # fallback under the conda base), so its Clarabel/CUDA state neither
    # conflicts with nor perturbs any other env's Julia packages. The same
    # variable is exported by the activation hook below, so benchmark runs
    # resolve to the same project.
    JULIA_PROJECT_DIR="$CONDA_BASE/envs/$ENV1/julia_env"
    run env PYTHON_JULIAPKG_PROJECT="$JULIA_PROJECT_DIR" \
        "$PY1" -c "import juliapkg; juliapkg.require_julia('~1.11'); juliapkg.resolve()"
    JULIA_SNIPPET=$(cat <<'PYEOF'
from juliacall import Main as jl
jl.seval('''
import Pkg
Pkg.add(url="https://github.com/oxfordcontrol/Clarabel.jl", rev="CuClarabel")
Pkg.add("CUDA")
''')
PYEOF
    )
    run env PYTHON_JULIAPKG_PROJECT="$JULIA_PROJECT_DIR" "$PY1" -c "$JULIA_SNIPPET"

    ACT_DIR="$CONDA_BASE/envs/$ENV1/etc/conda/activate.d"
    DEACT_DIR="$CONDA_BASE/envs/$ENV1/etc/conda/deactivate.d"
    run mkdir -p "$ACT_DIR" "$DEACT_DIR"
    if [[ -z "${DRY_RUN:-}" ]]; then
        cat > "$ACT_DIR/zz_juliapkg_project.sh" <<EOF
export PYTHON_JULIAPKG_PROJECT="$JULIA_PROJECT_DIR"
EOF
        cat > "$DEACT_DIR/zz_juliapkg_project.sh" <<'EOF'
unset PYTHON_JULIAPKG_PROJECT
EOF
    fi
    echo "   activation hook: $ACT_DIR/zz_juliapkg_project.sh -> $JULIA_PROJECT_DIR"
fi

# ---- HPIPM (CPU OCP-QP reference): compile BLASFEO + HPIPM, then install
# ---- the python interface --------------------------------------------------
if [[ -z "${SKIP_HPIPM:-}" ]]; then
    echo; echo "== HPIPM: BLASFEO (static) -> libhpipm.so -> hpipm_python =="
    clone https://github.com/giaf/blasfeo.git blasfeo
    clone https://github.com/giaf/hpipm.git hpipm

    # BLASFEO static library (position-independent), linked INTO libhpipm.so
    # below. The make flow needs a CONCRETE target (X64_AUTOMATIC only exists
    # in BLASFEO's CMake flow); BLASFEO_TARGET=GENERIC is the portable
    # fallback if the default fails on this machine.
    run make -C "$SRC_DIR/blasfeo" static_library -j"$(nproc)" \
        TARGET="$BLASFEO_TARGET"

    # HPIPM shared library against that BLASFEO, then the python interface.
    run make -C "$SRC_DIR/hpipm" shared_library -j"$(nproc)" \
        BLASFEO_PATH="$SRC_DIR/blasfeo"
    install "$PY1" "$SRC_DIR/hpipm/interfaces/python/hpipm_python"

    # hpipm_python dlopens libhpipm.so at solve time: put the built lib on the
    # env's LD_LIBRARY_PATH via conda activation hooks, so no per-shell export
    # is needed.
    ACT_DIR="$CONDA_BASE/envs/$ENV1/etc/conda/activate.d"
    DEACT_DIR="$CONDA_BASE/envs/$ENV1/etc/conda/deactivate.d"
    run mkdir -p "$ACT_DIR" "$DEACT_DIR"
    if [[ -z "${DRY_RUN:-}" ]]; then
        cat > "$ACT_DIR/zz_hpipm_path.sh" <<EOF
export _OLD_HPIPM_LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$SRC_DIR/hpipm/lib:\${LD_LIBRARY_PATH:-}"
EOF
        cat > "$DEACT_DIR/zz_hpipm_path.sh" <<'EOF'
export LD_LIBRARY_PATH="${_OLD_HPIPM_LD_LIBRARY_PATH:-}"
unset _OLD_HPIPM_LD_LIBRARY_PATH
EOF
    fi
    echo "   activation hook: $ACT_DIR/zz_hpipm_path.sh -> $SRC_DIR/hpipm/lib"
fi

# ===========================================================================
# Env 2: cupiqp-benchmark-2 (cuDSS 0.7: qoco-gpu + moreau)
# ===========================================================================
if [[ -z "${SKIP_ENV2:-}" ]]; then
    echo; echo "================ [$ENV2] cuDSS 0.7 env (qoco-gpu, moreau) ================"
    ensure_env "$ENV2"
    PY2="$CONDA_BASE/envs/$ENV2/bin/python"

    # Same hard deps as env 1 (the solver_interface package imports them all);
    # jax is only needed for import here (the JAX solvers never run in this
    # env), so the small CPU wheel suffices.
    install "$PY2" numpy scipy nvtx cupy-cuda13x jax
    install "$PY2" torch --index-url "$TORCH_INDEX"

    # cuDSS 0.7 FIRST, pinned, then the two solvers built against it.
    install "$PY2" "$CUDSS_07"
    install "$PY2" qoco qoco-cuda
    install "$PY2" moreau moreau-cuda13

    # qoco-cuda dlopens "libcudss.so.1", but the pip cuDSS package ships
    # "libcudss.so.0": give it a properly named symlink and put the directory
    # on LD_LIBRARY_PATH via activation hooks.
    CUDSS_LIB_DIR="$CONDA_BASE/envs/$ENV2/lib/python$PYTHON_VERSION/site-packages/nvidia/cu13/lib"
    if [[ -z "${DRY_RUN:-}" ]]; then
        if [[ -f "$CUDSS_LIB_DIR/libcudss.so.0" ]]; then
            ln -sf libcudss.so.0 "$CUDSS_LIB_DIR/libcudss.so.1"
            echo "   symlinked $CUDSS_LIB_DIR/libcudss.so.1 -> libcudss.so.0"
        else
            echo "WARNING: $CUDSS_LIB_DIR/libcudss.so.0 not found; qoco-gpu will" >&2
            echo "         fail to dlopen libcudss.so.1 -- check the cuDSS install." >&2
        fi
    fi
    ACT_DIR2="$CONDA_BASE/envs/$ENV2/etc/conda/activate.d"
    DEACT_DIR2="$CONDA_BASE/envs/$ENV2/etc/conda/deactivate.d"
    run mkdir -p "$ACT_DIR2" "$DEACT_DIR2"
    if [[ -z "${DRY_RUN:-}" ]]; then
        cat > "$ACT_DIR2/zz_cudss_path.sh" <<EOF
export _OLD_CUDSS_LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDSS_LIB_DIR:\${LD_LIBRARY_PATH:-}"
EOF
        cat > "$DEACT_DIR2/zz_cudss_path.sh" <<'EOF'
export LD_LIBRARY_PATH="${_OLD_CUDSS_LD_LIBRARY_PATH:-}"
unset _OLD_CUDSS_LD_LIBRARY_PATH
EOF
    fi
    echo "   activation hook: $ACT_DIR2/zz_cudss_path.sh -> $CUDSS_LIB_DIR"
fi

# ===========================================================================
echo
echo "Done. Quick sanity checks:"
echo "    conda activate $ENV1"
echo "    python -c 'import cupiqp, cupy, torch, jax, piqp, hpipm_python'"
echo "    conda activate $ENV2"
echo "    python -c 'import qoco, moreau, torch'"
echo
echo "Run the benchmarks from env 1, pointing the cuDSS-0.7 pass at env 2:"
echo "    conda activate $ENV1"
echo "    CUDSS07_ENV=$ENV2 ./batch/projection_to_polyhedron/run_benchmarks_illcond.sh"
echo "    CUDSS07_ENV=$ENV2 ./batch/chain_mass_ocp/run_benchmarks.sh"
