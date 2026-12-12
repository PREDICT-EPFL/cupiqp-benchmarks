# socu vs cuDSS: single large block-tridiagonal solve

The single-instance counterpart of the batched benchmark one directory up. Here
the batch size is fixed to **1** and the problem itself grows, isolating how the
two solvers scale with problem dimension rather than with the batch.

## Problem

Each instance is a symmetric positive-definite block-tridiagonal matrix
`Psi x = b` with `N` diagonal blocks of size `n x n` (dimension `N*n`), exactly
as in the batched benchmark. Two independent sweeps:

1. **`vary_n`** -- fixed horizon `N = 1024`, growing block size `n in {10, 20, 30}`.
2. **`vary_N`** -- fixed block size `n = 20`, growing horizon `N in {10, 20, 50, 100, 200, 500, 1000}`.

## Solvers

| name    | backend                                                                 |
|---------|-------------------------------------------------------------------------|
| `socu`  | `socu.block_tridiag_solver.create_cholesky_factor_launch` + `create_cholesky_solve_launch` (Warp, CUDA graph) |
| `cudss` | cuDSS via nvmath-python's `DirectSolver`, declared SPD (lower view)     |

The problem generation, solver setup, and the timed factor / triangular-solve
runners are **reused verbatim** from the batched benchmark module
(`../benchmark_socu_vs_cudss.py`). The only difference here is the correctness
reference: a dense `(N*n) x (N*n)` matrix would be tens of GB at these sizes
(~7.5 GB at `N=1024, n=30`), so this benchmark assembles a **sparse** reference
(scipy CSR) whose matvec is cheap, and hands it to the reused runners for the
first-batch-member residual check. The socu path is NumPy + Warp; CuPy is used
only to drive cuDSS.

## What is timed

Identical to the batched benchmark: pure **factorization** (`factor_ms`) and
pure **triangular solve** (`solve_ms`) time are measured separately, with the
buffer restore performed **before** each timed call and excluded from the
measurement. The reported total is `factor_ms + solve_ms`. A residual check on
the first batch member is recorded in the JSON.

## Running

```bash
conda activate cupiqp
./run_benchmarks.sh                 # both sweeps x {f64, f32}, with plots
./run_benchmarks.sh --no-plot       # skip plotting
DTYPES=f64 ./run_benchmarks.sh      # double precision only
```

Or a single sweep directly:

```bash
python benchmark_single_large.py --mode vary_n --fixed 1024 --values 10 20 30 \
    --dtype f64 --save results/vary_n_N1024_f64.json
python benchmark_single_large.py --mode vary_N --fixed 20 \
    --values 10 20 50 100 200 500 1000 --dtype f64 --save results/vary_N_n20_f64.json
python plot_results.py results/vary_n_N1024_f64.json results/vary_N_n20_f64.json \
    --combined results/single_large_f64.pdf --no-show
```

## Outputs

Per sweep in `results/`:

- `<tag>.json` -- factorization / solve / total timings and residuals;
- `<tag>.log`  -- full run transcript;
- `<tag>_dim.pdf` -- factorization and triangular-solve time (ms) vs the swept
  dimension (log-log) over a speedup panel.

The sweep also writes one combined publication figure per precision,
`single_large_<dtype>.pdf`, with one column per sweep (left: `vary_n` at
`N=1024`; right: `vary_N` at `n=20`), top row = factorization and
triangular-solve time, bottom row = the two speedups (cuDSS / socu).
