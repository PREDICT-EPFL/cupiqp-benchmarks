# Batched Chain-of-Mass OCP-QP Benchmark

Benchmarks cuPIQP's structure-exploiting **OCP solver** (`cupiqp-ocp`,
`cupiqp.OcpSolver`) against the generic **sparse GPU solver** (`cupiqp-sparse`,
`cupiqp.SparseSolver`) on a large batch of chain-of-mass optimal-control QPs.
**HPIPM** (CPU, run serially over the batch) is included as a trusted correctness
reference, not as a parallel batched competitor.

## Problem

The chain-of-mass system is a linearized mass-spring-damper chain of `M` masses,
reused from `single_large_scale/chain_mass_ocp`. Each problem is the OCP

```
min  sum_{k=0}^{N-1} ( 0.5 x_k' Q x_k + 0.5 u_k' R u_k ) + 0.5 x_N' QN x_N
s.t. x_0 = x0,
     x_{k+1} = Ad x_k + Bd u_k,            k = 0 .. N-1,
     -nx_max <= x_k <= nx_max,             k = 1 .. N,
     -nu_max <= u_k <= nu_max,             k = 0 .. N-1,
```

with state dimension `nx = 2 M`, input dimension `nu = M - 1`, terminal cost `QN`
from the discrete algebraic Riccati equation, and box bounds only (no general
inequalities). Every problem in the batch shares the dynamics, terminal cost, and
bounds. To make the batch a family of *nearby* problems rather than exact copies,
each batch element is perturbed:

- **Stage cost weights `Q`, `R`**: each diagonal entry is scaled by `1 + eps`,
  where `eps` is a zero-mean Gaussian clipped to `[-weight_perturb, weight_perturb]`
  (default `weight_perturb = 0.2`, i.e. up to +/-20%). The scaling is constant
  across the stages of a given problem; `QN` is left at its nominal value. Set to
  0 to disable (identical weights for every problem).
- **Initial state `x0`**: a per-element magnitude bound is drawn
  `~ U(x0_bound_lo, x0_bound_hi)` (default `0.5`, `1.5`) and the initial state is
  `x0 ~ U(-bound, bound)^nx`. This matches the single-problem chain-mass
  generator and the PIQP multistage benchmarks; widen the range (raise
  `x0_bound_hi`) to spread `x0` over a larger set.

The flat sparse QP and the `OcpBatchSpec` encode the *same* per-element problems,
so all solvers (and the HPIPM reference) solve identical problems and remain
directly comparable.

All solvers solve the equivalent flat QP in the stacked variable order
`z = [x_0; u_0; x_1; u_1; ...; x_N]`.

## Solvers

| Name              | Backend                         | Notes                                  |
|-------------------|---------------------------------|----------------------------------------|
| `cupiqp-ocp`      | `cupiqp.OcpSolver`, GPU         | Native batch axis; exploits OCP structure. |
| `cupiqp-sparse`   | `cupiqp.SparseSolver`, GPU      | Treats each OCP as a generic sparse QP. |
| `piqp-multistage` | `piqp.SparseSolver`, CPU        | `kkt_solver = sparse_multistage` (exploits OCP block structure); serial over the batch. |
| `hpipm`           | HPIPM (`hpipm_python`), CPU     | Serial over the batch; correctness reference. |

## Validation

No KKT residual check is run (densifying the OCP KKT system is far too expensive
at large batch sizes). Correctness is validated pragmatically by comparing each
GPU solver's primal solution against HPIPM's, reporting both absolute and
relative max disagreement (`max_primal_abs_diff_vs_hpipm`,
`max_primal_rel_diff_vs_hpipm`) plus each solver's self-reported success status.
This is a sanity check, not a proof of optimality.

## Data flow

Generation is a separate step from benchmarking (same pattern as
`projection_to_polyhedron`):

```
generate_chain_mass_dataset.py  ->  <dataset>.npz   (canonical problem family)
benchmark_chain_mass_batched.py --data-file <dataset>.npz
    -> load, build the leading B problems (prefix) into (data, spec)
    -> run every solver at each batch size, write JSON
```

The `.npz` stores the shared CSR patterns for the flat `P`/`A`, the per-element
`P` values, and the OCP-spec arrays (shared `Ad, Bd, QN`; per-element cost
diagonals `Q_diag, R_diag`; per-element `x0`). The box bounds and the zero
`c`/`b` vectors are rebuilt on load, so the whole batch is generated once and
each batch-size run slices a prefix of the same problem family.

## Files

- `generate_chain_mass_dataset.py` -- generator; writes the dataset `.npz`
  (always regenerates by default; `--reuse` to reuse a parameter-matching file).
- `chain_mass_batched_problem.py` -- `generate_batched_chain_mass` (in-memory
  batch), `OcpBatchSpec`, and the dataset `load_chain_mass_dataset` /
  `build_batched_chain_mass_data` (rebuild `(data, spec)` from a `.npz`).
- `ocp_batched_solver.py` -- `CupiqpOcpBatchedSolver` wrapping `cupiqp.OcpSolver`.
- `hpipm_batched_solver.py` -- `HpipmOcpBatchedSolver` (serial CPU reference).
- `piqp_batched_solver.py` -- `PiqpMultistageBatchedSolver` (PIQP CPU, `sparse_multistage` KKT, serial).
- `validation.py` -- `primal_diff_vs_ref` (abs/rel agreement vs HPIPM).
- `benchmark_chain_mass_batched.py` -- driver; loads a dataset, writes JSON.
- `plot_results.py` -- writes `{prefix}_performance.pdf` (solve time,
  throughput, and speedup over cuPIQP-OCP in three panels) and
  `{prefix}_iterations.pdf` (max IPM iterations).
- `run_benchmarks.sh` -- generates a dataset per config, benchmarks, and plots.

## Running

Full sweep (generates a dataset per config, then benchmarks and plots):

```bash
./run_benchmarks.sh
```

Single run (generate the dataset once, then benchmark against it):

```bash
python generate_chain_mass_dataset.py \
    --num-masses 3 --horizon 20 --B-max 2048 \
    --seed 0 --weight-perturb 0.2 --x0-bound-lo 0.5 --x0-bound-hi 1.5 \
    --save results/datasets/cfg01_M3_N20_B64-2048.npz
python benchmark_chain_mass_batched.py \
    --data-file results/datasets/cfg01_M3_N20_B64-2048.npz \
    --batch-sizes 64 128 256 512 1024 2048 \
    --solvers cupiqp-ocp cupiqp-sparse piqp-multistage hpipm \
    --n-repeats 10 --save results/cfg01_M3_N20_B64-2048.json
python plot_results.py results/cfg01_M3_N20_B64-2048.json --no-show
```

The problem-family settings (`--weight-perturb`, `--x0-bound-lo`,
`--x0-bound-hi`, `--seed`) live on the *generator* now. Environment knobs for
`run_benchmarks.sh`: `PYTHON`, `N_REPEATS`, `TOL`, `MAX_ITER`, `SEED`, `SOLVERS`,
`WEIGHT_PERTURB`, `X0_BOUND_LO`, `X0_BOUND_HI`.
