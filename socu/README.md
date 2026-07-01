# socu vs cuDSS: batched block-tridiagonal solve

Benchmarks [socu](https://github.com/PREDICT-EPFL/socu) -- a structure-exploiting
batched block-tridiagonal Cholesky solver built on NVIDIA Warp -- against
[cuDSS](https://docs.nvidia.com/cuda/cudss/) -- a general-purpose sparse direct
solver -- on batches of symmetric positive-definite block-tridiagonal linear
systems.

## Problem

Each batch member is a system `Psi_k x_k = b_k`, where `Psi_k` is a symmetric
positive-definite block-tridiagonal matrix with `N` diagonal blocks of size
`n x n` (so `Psi_k` is `(N*n) x (N*n)`):

```
Psi = [ D_1  E_1^T                    ]
      [ E_1  D_2   E_2^T              ]
      [      E_2   D_3   ...          ]
      [                ...   E_{N-1}^T]
      [             E_{N-1}     D_N   ]
```

This is the reduced KKT system of a multistage optimal-control problem, where
`N` is the horizon and `n` is the per-stage state-plus-input dimension. The
configurations benchmarked here, `(n, N) = (5, 20)`, `(10, 40)` and `(20, 80)`,
are representative MPC sizes.

Systems are generated as `Psi = F F^T` with `F` lower block-bidiagonal
(diagonal blocks `tril(randn) + 10 I`, subdiagonal blocks `randn`), which yields
well-conditioned SPD block-tridiagonal matrices without ever forming the dense
`(N*n) x (N*n)` matrix.

## Solvers

| name    | backend                                                                 |
|---------|-------------------------------------------------------------------------|
| `socu`  | `socu.block_tridiag_solver.create_cholesky_factor_launch` + `create_cholesky_solve_launch` (Warp, CUDA graph) |
| `cudss` | cuDSS uniform batching via nvmath-python's `DirectSolver`, declared SPD (lower view) |

The socu path uses NumPy host arrays and Warp device arrays only; CuPy is used
solely to drive the cuDSS backend through nvmath.

Both solve the identical batch of systems; the cuDSS path assembles each `Psi_k`
as a generic sparse CSR matrix (lower triangle only) with a batch-shared
sparsity pattern, so cuDSS sees no block structure. The system is declared
symmetric positive definite (`DirectSolverMatrixType.SPD`), so cuDSS uses a
Cholesky factorization. cuDSS is driven directly through nvmath-python; cuPIQP's
`CudssSparseDirectSolver` is used only as a reference for the uniform-batching
setup and is not imported.

## What is timed

We report **pure solver execution time**, separated into two phases for the
whole batch, in milliseconds:

  - **factorization** (`factor_ms`) -- the Cholesky factorization only. For socu
    this is `create_cholesky_factor_launch`; for cuDSS it is the
    `CUDSS_PHASE_FACTORIZATION` execute. Excludes matrix refresh/copy.
  - **triangular solve** (`solve_ms`) -- the forward and backward substitution
    together, with the factor already in place. For socu this is
    `create_cholesky_solve_launch`; for cuDSS it is the `CUDSS_PHASE_SOLVE`
    execute. Excludes right-hand-side refresh/copy.

Both backends factorize in place and the solve overwrites its right-hand side,
so a refresh from a pristine device copy is required to keep every timed call a
valid operation. That restore happens **before** each timed call and is
excluded from the measurement, so the numbers reflect linear algebra only, not
the differing refresh/copy mechanics of the two backends. Each timed call is
bracketed by backend-specific synchronization (Warp for socu, the CuPy stream
for cuDSS); we report the median per-call time over `--n-inner` x `--n-outer`
timed calls. The reported total is `factor_ms + solve_ms`. A residual check on
the first batch member is recorded in the JSON for each solver.

## Running

```bash
conda activate cupiqp
./run_benchmarks.sh                 # all configs x {f64, f32}, batch 64..8192
./run_benchmarks.sh --no-plot       # skip plotting
DTYPES=f64 ./run_benchmarks.sh      # double precision only
DTYPES="f64 f32" ./run_benchmarks.sh  # both (default)
```

By default the script sweeps both double (`f64`) and single (`f32`) precision
and writes a separate combined figure per precision (see Outputs). Override the
set of precisions with the `DTYPES` environment variable.

Or a single config directly:

```bash
python benchmark_socu_vs_cudss.py --N 40 --n 10 \
    --batch-sizes 64 128 256 512 1024 2048 4096 8192 --save results/cfg.json
python plot_results.py results/cfg.json --no-show
```

## Outputs

Per config in `results/`:

- `<tag>.json` -- raw factorization / solve / total timings, throughput, and
  residuals;
- `<tag>.log`  -- full run transcript;
- `<tag>_time.pdf` -- factorization and triangular-solve time (ms) vs batch size
  (log-log) over a panel with the factorization and triangular-solve speedups
  (cuDSS / socu).

The sweep also writes one combined publication figure per precision,
`socu_vs_cudss_<dtype>.pdf` (e.g. `socu_vs_cudss_f64.pdf`,
`socu_vs_cudss_f32.pdf`), with one column per configuration (top: factorization
and triangular-solve time; bottom: the two speedups).
