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
inequalities). Every problem in the batch shares the dynamics, costs, and bounds;
they differ only in the **initial state `x0`**, drawn at random per batch element.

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

## Files

- `chain_mass_batched_problem.py` -- batch generator: flat `SparseBatchedQPDataHost`
  plus `OcpBatchSpec` (per-stage matrices + batched `x0`).
- `ocp_batched_solver.py` -- `CupiqpOcpBatchedSolver` wrapping `cupiqp.OcpSolver`.
- `hpipm_batched_solver.py` -- `HpipmOcpBatchedSolver` (serial CPU reference).
- `piqp_batched_solver.py` -- `PiqpMultistageBatchedSolver` (PIQP CPU, `sparse_multistage` KKT, serial).
- `validation.py` -- `primal_diff_vs_ref` (abs/rel agreement vs HPIPM).
- `benchmark_chain_mass_batched.py` -- driver; writes JSON.
- `plot_results.py` -- solve-time and throughput PDFs.
- `run_benchmarks.sh` -- sweeps two problem sizes and plots.

## Running

Full sweep (two configs, plots at the end):

```bash
./run_benchmarks.sh
```

Single run:

```bash
python benchmark_chain_mass_batched.py \
    --num-masses 3 --horizon 20 \
    --batch-sizes 64 128 256 512 1024 2048 \
    --solvers cupiqp-ocp cupiqp-sparse piqp-multistage hpipm \
    --n-repeats 10 --save results/cfg01_M3_N20_B64-2048.json
python plot_results.py results/cfg01_M3_N20_B64-2048.json --no-show
```

Environment knobs for `run_benchmarks.sh`: `PYTHON`, `N_REPEATS`, `TOL`,
`MAX_ITER`, `SEED`, `SOLVERS`.
