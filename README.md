# cuPIQP benchmarks

Benchmark suite for [cuPIQP](https://github.com/PREDICT-EPFL/cupiqp) and
competing CPU/GPU QP solvers. The benchmarks are kept in this standalone repo
(separate from the `cupiqp` package itself) and import `cupiqp` as an
installed dependency.

Two families of benchmarks, each driven through a unified solver interface:

- `batch/` -- large batches of small-to-medium QPs (projection, OCP,
  whole-body control, differentiable backward pass).
- `single_large_scale/` -- single large-scale QPs (portfolio, Huber fitting,
  chain-mass OCP).

---

## Environment setup

Everything is provisioned by one script (requires `conda` on the PATH; uses
**uv** for the installs when available, plain pip otherwise):

```bash
./setup_env.sh
```

It creates **two** conda environments from scratch. Two are needed because
cuDSS 0.7 and 0.8 have the same soname (`libcudss.so.0`) and therefore cannot
coexist in one process or env:

| env | cuDSS | contents |
|---|---|---|
| `cupiqp-benchmark-1` (MAIN) | 0.8 | cuPIQP (via nvmath), cupy, torch, jax, qpax, jaxopt, piqp, osqp, clarabel, cuclarabel (Julia), HPIPM (compiled from source) |
| `cupiqp-benchmark-2` | 0.7 | qoco-gpu and moreau, which are built against cuDSS 0.7.x |

The benchmark drivers run everything in env 1 and shell out to env 2 only for
the cuDSS-0.7 solvers (the `run_benchmarks*.sh` scripts have a dedicated
cuDSS-0.7 pass whose results are merged into the same JSON).

Sources that are not on PyPI are cloned into `external/` and installed from
the working tree:

- **cuPIQP** -- `https://github.com/PREDICT-EPFL/cupiqp` (`pip install ./cupiqp`)
- **BLASFEO + HPIPM** -- `https://github.com/giaf/{blasfeo,hpipm}`, compiled,
  then the python interface installed; `libhpipm.so` is put on the env's
  `LD_LIBRARY_PATH` via a conda activation hook.

### Knobs

All optional, via environment variables (see the script header for details):

```bash
ENV1=cupiqp-benchmark-1     # name of the main (cuDSS 0.8) env
ENV2=cupiqp-benchmark-2     # name of the cuDSS 0.7 env
SRC_DIR=$PWD/external       # where cupiqp/blasfeo/hpipm are cloned
BLASFEO_TARGET=X64_INTEL_HASWELL  # BLASFEO arch (GENERIC = portable fallback)
SKIP_JULIA=1                # skip the cuclarabel Julia packages
SKIP_HPIPM=1                # skip the BLASFEO/HPIPM build
SKIP_ENV2=1                 # skip the cuDSS-0.7 env entirely
USE_PIP=1                   # force plain pip even when uv is installed
DRY_RUN=1                   # print the commands without running them
```

### Notes on the tricky pieces (handled by the script)

- **cuclarabel** uses Clarabel.jl on the `CuClarabel` branch via juliacall.
  juliacall is pinned to `0.9.31` and Julia to `~1.11` (the branch does not
  resolve on 1.12). Env 1 gets its own Julia project via a
  `PYTHON_JULIAPKG_PROJECT` activation hook. The first run downloads CUDA.jl
  and precompiles (5-10 min).
- **qoco-gpu** dlopens `libcudss.so.1` while the pip cuDSS package ships
  `libcudss.so.0`; the script symlinks the right name in env 2 and puts the
  directory on `LD_LIBRARY_PATH` via an activation hook.

### Extra dependencies not covered by the script

- `batch/whole_body_control/` additionally needs the robot models:
  `pin robot_descriptions meshcat` (meshcat is also what `visualize.py` uses).
- The `qpth` batched baseline needs `pip install qpth` (env 1).
- The `cuopt` single-QP baseline needs `pip install cuopt-cu12` (env 1). Recent
  cuOpt wheels pull a strict `numba<X` requirement that conflicts with the
  latest NumPy; if you hit `ImportError: Numba needs NumPy 2.2 or less`, pin
  numpy: `pip install "numpy<2.3"`.

---

## Sanity checks

```bash
conda activate cupiqp-benchmark-1
python -c 'import cupiqp, cupy, torch, jax, piqp, hpipm_python'

conda activate cupiqp-benchmark-2
python -c 'import qoco, moreau, torch'
```

For the single-QP interface (solvers whose deps are missing are silently
dropped; solvers whose deps import but fail at runtime print a
`FAILED: <ExceptionType>` row when run and the rest continue):

```bash
conda activate cupiqp-benchmark-1
python -c "
import sys; sys.path.insert(0, 'single_large_scale')
from single_solver_interface import available_solvers
print('CPU:', [c().name for c in available_solvers('cpu')])
print('GPU:', [c().name for c in available_solvers('gpu')])
"
```

---

## Run a benchmark

Always run from env 1; the sweep scripts take the cuDSS-0.7 env name via
`CUDSS07_ENV` (defaults to `cupiqp-benchmark-2`) for the qoco-gpu / moreau
pass:

```bash
conda activate cupiqp-benchmark-1

# Batched: projection onto a polyhedron (sweep of shapes, with plots)
CUDSS07_ENV=cupiqp-benchmark-2 ./batch/projection_to_polyhedron/run_benchmarks_wellcond.sh
CUDSS07_ENV=cupiqp-benchmark-2 ./batch/projection_to_polyhedron/run_benchmarks_illcond.sh

# Batched: chain-mass OCP
CUDSS07_ENV=cupiqp-benchmark-2 ./batch/chain_mass_ocp/run_benchmarks.sh

# Batched: backward (gradient) pass of the projection, differentiable solvers
CUDSS07_ENV=cupiqp-benchmark-2 ./batch/projection_backward/run_benchmarks.sh

# Batched: whole-body control for every robot (anymal_c, h1, iiwa14), with plots
./batch/whole_body_control/run_all_robots.sh
# quick smoke run:
BATCH_SIZES="64 256" N_REPEATS=3 ./batch/whole_body_control/run_all_robots.sh

# Portfolio optimization (single QP), GPU solvers
python single_large_scale/portfolio/benchmark_portfolio.py --device gpu

# Huber fitting, CPU only, custom sweep
python single_large_scale/huber_fitting/benchmark_huber.py \
    --device cpu --m 1000 5000 20000 --n_runs 5

# Chain-mass OCP (M masses, N horizon stages), GPU solvers
python single_large_scale/chain_mass_ocp/benchmark_chain_mass.py \
    --device gpu --num_masses 20 --horizon 100 200 400

# Pick specific solvers
python single_large_scale/huber_fitting/benchmark_huber.py \
    --solvers cupiqp-sparse cuclarabel --m 5000 20000
```

JSON results and plots land next to each script (in a local `results/` dir).

---

## Reference: which solver needs what

| Solver | Python | Native lib / Julia | env |
|---|---|---|---|
| `osqp` | `osqp` | - | 1 |
| `piqp-sparse` / `piqp-dense` | `piqp` | - | 1 |
| `clarabel` (CPU) | `clarabel` | - | 1 |
| `cupiqp-sparse` / `cupiqp-dense` | `cupiqp`, `cupy` | CUDA toolkit, cuDSS 0.8 (via nvmath) | 1 |
| `hpipm` | `hpipm_python` | `libhpipm.so` (compiled by `setup_env.sh`) | 1 |
| `cuclarabel` | `juliacall==0.9.31` | Julia 1.11 + Clarabel.jl (`CuClarabel` branch) + CUDA.jl | 1 |
| `cuopt` | `cuopt-cu12` | - | 1 |
| `qpax` (batched) | `jax[cuda13]`, `qpax` | - | 1 |
| `jaxopt` (batched) | `jax[cuda13]`, `jaxopt` | - | 1 |
| `qpth` (batched) | `torch`, `qpth` | - | 1 |
| `qoco-gpu` | `qoco`, `qoco-cuda` | cuDSS 0.7 (`libcudss.so.1` symlink) | 2 |
| `moreau` / `moreau-*` (batched) | `moreau`, `moreau-cuda13`, `torch` | cuDSS 0.7 | 2 |
