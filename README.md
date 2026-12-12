# cuPIQP benchmarks

Benchmarks of the paper on [cuPIQP](https://github.com/PREDICT-EPFL/cupiqp), a natively batched GPU
QP solver. Every benchmark solves batches of QPs from robotics and compares cuPIQP with GPU
solvers (Moreau, QPAX) and with batched CPU solvers (PIQP, HPIPM on pinned OpenMP threads).
All experiments run in float64.

The code of the previous benchmark suite (projection, portfolio, Huber fitting, chain-mass OCP,
socu) is on the `deprecated` branch.

## Requirements

An NVIDIA GPU with a CUDA 13 driver, and git, CMake, GCC with OpenMP and Eigen 3 for the CPU
baselines (Ubuntu: `sudo apt install build-essential cmake libeigen3-dev`). Install the Python packages,
then clone and build the batched PIQP and HPIPM libraries:

```bash
pip install -e .
bash solver_interface/cpu_solvers/build_cpu_solvers.sh
```

## Data

The problem data is not stored in the repository (the LAFAN1, DROID and ALOHA data have their
own licenses); it is generated locally into the `data/` folders.

```bash
bash benchmarks/ik/generate_data.sh     # IK QPs (downloads DROID, ALOHA, LAFAN1; GMR retargeting)
bash benchmarks/wbc/generate_data.sh    # WBC QPs (downloads the LAFAN1 G1 retargeting)
```

## Running the paper benchmarks

Run all commands from the repository root, one benchmark at a time, on an otherwise idle machine: concurrent GPU processes or CPU load
next to the pinned OpenMP threads distort the timings.

IK and WBC figure (tolerances `eps_abs = 1e-6`, `eps_rel = 1e-7`, QPAX at `1e-4`, at most 100
iterations; PIQP on the eight performance cores 0-7, set `PIQP_CPUS` for another CPU). The script checks
the environment, the CPU baseline and the data, refuses to run while other processes use the GPU, then
runs the timings, the iteration counts and the plot (`benchmarks/ik/results/figures/ik_scaling_time_and_iterations.pdf`):

```bash
bash benchmarks/reproduce_paper_ik_wbc_figure.sh
```

Differentiable MPC: the learning figure, the time breakdown of one Adam step, the Adam-step time
table and the HPIPM comparison (HPIPM on cores 0-7, set `HPIPM_CPUS` for another CPU; the figure
needs LaTeX). The script checks the environment, refuses to run while other processes use the GPU
or when results of an earlier run exist, and writes everything into `benchmarks/diff_linear_mpc/outputs/`:

```bash
bash benchmarks/reproduce_paper_diff_mpc_figure.sh
```
