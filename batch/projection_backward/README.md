# Polytope-projection backward (gradient) benchmark

Differentiable companion to `../projection_to_polyhedron/`. It loads the **same
sparse dataset** the forward benchmark uses (produced by
`../projection_to_polyhedron/generate_projection_dataset.py`), so both benchmarks
run on an identical problem family: B Euclidean projections, each onto its own
random polytope that shares one structural sparsity pattern with the rest of the
batch (`P = I`, `c = -q`, `G x <= h_u`, no equality or box constraints). On top
of timing the forward solve it times the **backward pass** that returns the
gradient of the projected point with respect to the linear cost `c`:

    given an upstream cotangent  v = dL/dx,   grad_c = (dx/dc)^T v

i.e. the reverse-mode vector-Jacobian product of the solution map `c -> x(c)`,
one `(n,)` vector per batch member. A single fixed random cotangent `v` -- seeded
from the dataset's own seed -- is shared across all solvers so their `grad_c` are
directly comparable.

Sparse solvers (`cupiqp-sparse*`, `moreau*`) consume the sparse dataset
directly; every other solver (`cupiqp-dense*`, `qpax*`) receives a dense view
of the same data.

## Solvers

Only differentiable batched solvers are included (the non-differentiable forward
baselines -- PIQP, cuClarabel, qoco-gpu -- are excluded):

Each backend appears with and without gradient smoothing (the `*-smooth`
variants), so the smoothing cost can be read off directly:

| solver | forward | backward (grad w.r.t. `c`) |
| --- | --- | --- |
| `cupiqp-dense` / `-smooth`  | `DenseSolver.solve()`  | `enable_grad=True`, `solver.backward(grad_x).c` (reuses the cached KKT factor; `-smooth` sets `gradient_smoothing`) |
| `cupiqp-sparse` / `-smooth` | `SparseSolver.solve()` | same API as dense |
| `qpax` / `qpax-smooth`      | `solve_qp_primal` (vmapped, jitted) | `jax.vjp` transpose pass only; smoothing amount is qpax's `target_kappa` |
| `moreau` / `moreau-smooth`  | `moreau.torch.Solver.solve()` (conic form) | `solver.backward(dx)` implicit-differentiation adjoint; **full data backward, reporting `dq`** (see below); `-smooth` sets `diff_method='smoothed'` (barrier smoothing) |

The moreau pair is built against cuDSS 0.7 and cannot share a process with
cuPIQP (cuDSS 0.8, same soname), so `run_benchmarks.sh` runs it in the
`cupiqp-benchmark-2` conda env right after the main sweep and merges its
results into the config's JSON. The main sweep dumps its cuPIQP-dense
reference gradients to a side `.npz` (`--grad-ref-save`) that the moreau pass
loads (`--grad-ref-load`), so the cross-solver gradient check below still
covers moreau. **Timing caveat:** because moreau runs in a different
process/environment (different torch/CUDA library builds) its timings are not
from exactly the same runtime as the in-process solvers -- treat small-margin
timing differences between moreau and the others as not meaningful.

**Moreau backward is a full data backward.** moreau's
`Solver.backward(dx)` has no `dq`-only entry point: it always computes the
gradients w.r.t. ALL problem data -- `(dP_values, dq, dA_values, db)` -- and
this benchmark keeps only `dq`. For these projection QPs `A` contains the
dense inequality stack, so at large `B` the `dA_values` work moreau performs
(and we discard) can dominate. Its backward column therefore measures more
work than cuPIQP's `grad_c`-only adjoint and MUST NOT be read as a
like-for-like `grad_c` implementation comparison; it is reported as "full
data backward, reporting `dq`".

### Forward / backward timing split

Two forward timings are recorded per solver. `forward_median` comes from a
STANDALONE phase (repeated `forward()` with no interleaved backward) -- the
clean primal-solve time; `forward_after_backward_median` comes from the
interleaved `forward(); backward()` training loop, where a stateful solver's
backward pass may leave workspace/cache state that changes the next solve. A
gap between the two flags such contamination (observed for moreau); the
figures use the standalone number.

cuPIQP's `solve()` builds the KKT factorization that `backward()` reuses, so its
backward column is the adjoint solve alone -- and crucially, even with smoothing
enabled the relaxed-KKT Newton work runs **inside `backward()`**, so the
forward/backward split stays directly measurable.

The qpax wrapper measures the reverse pass alone too -- `forward()` runs
`jax.vjp` over the jitted primal solve and `backward()` applies only the
transpose VJP -- **but the split is not comparable to cuPIQP's**. qpax performs
its relaxed-KKT smoothing inside the custom-VJP *forward* rule, so its `forward`
column already contains the linearization and smoothing-preparation work that,
for cuPIQP, lives in `backward`. The `backward` column is still a real,
nonzero cost; it is just not the same decomposition.

For this reason the **forward+backward total-time figure** draws qpax as a single
solid bar of the total differentiable time (no forward/backward notch), while the
cuPIQP bars keep the solid-forward / hatched-backward notch. The dedicated
backward-time figure (`*_backward_time.pdf`) still shows the measured backward
column for every solver, including qpax.

## Gradient correctness

cuPIQP differentiates the **exact** KKT system; qpax's explicit backend applies
relaxed-KKT **gradient smoothing** (a fixed `target_kappa`) so its gradients stay
smooth across active-set changes, biasing them by `O(kappa)` near active
constraints. **qpax is therefore expected to differ from cuPIQP by design** -- it
is not an error.

The benchmark reports each solver's `grad_c` relative to the `cupiqp-dense`
reference **sharing its relaxation** -- exact solvers vs `cupiqp-dense`, smoothed
solvers vs `cupiqp-dense-smooth` -- as an aggregate relative Frobenius error
(`grad_fro_rel`) plus the fraction of per-member gradients agreeing within `1e-3`
(`agree`). Matching the relaxation turns the number into a consistency check:
`cupiqp-dense` vs `cupiqp-sparse` (same exact equations) and
`cupiqp-dense-smooth` vs `cupiqp-sparse-smooth` (same relaxed equations) should
each agree to solver tolerance, while qpax's deviation -- even at the same
`kappa` -- reflects that its relaxed system differs (qpax has no proximal
regularization and a different iteration budget).

moreau's `exact` mode differentiates the exact optimality conditions and should
track `cupiqp-dense` closely (up to active-set ties on degenerate problems).
`moreau-smooth` uses a barrier smoothing `h_i = z_i^2 / (z_i^2 + mu)` -- a
DIFFERENT relaxation than cuPIQP's relaxed-KKT re-solve -- so its deviation
from `cupiqp-dense-smooth` is expected even at the same nominal `mu`; its
`grad_fro_rel` column is indicative, not a matched-relaxation consistency
check.

## Usage

```bash
conda activate cupiqp        # required: cupy, qpax, cupiqp live here

# 1. generate a dataset (the generator lives with the forward benchmark)
python ../projection_to_polyhedron/generate_projection_dataset.py \
    --n 10 --n-inequalities 20 --B-max 512 --seed 10 \
    --save results/datasets/backward.npz

# 2. run + save JSON against that dataset
python benchmark_projection_backward.py \
    --data-file results/datasets/backward.npz \
    --batch-sizes 64 128 256 512 --save results/backward.json

# 3. figures from the saved JSON
python plot_results.py results/backward.json --no-show
```

`run_benchmarks.sh` wraps all three steps over a sweep of `(n, n_inequalities)`
configs (generate dataset -> benchmark -> plot per config). Problem geometry
(`--condition-number`, `--redundancy-frac`, `--density`) is baked into the
dataset at generation time, so those knobs live on the generator, not on this
benchmark script.

`nsys profile python3 benchmark_projection_backward.py ...` captures the
per-solver `::forward` / `::backward` NVTX ranges.

## Files

- `../diff_solver_interface/` -- the differentiable solver interfaces (shared
  package next to `../batched_solver_interface/`): one module per solver family
  (`interface_<solver>.py`), all built on `base.py`: the `BatchedDiffQPSolver`
  ABC (lifecycle `_prepare_data -> setup -> forward -> backward ->
  _collect_result`, with `benchmark()` timing each) and `BackwardBenchResult`.
  The `DIFF_SOLVER_CLASSES` registry lives in `__init__.py`.
- `benchmark_projection_backward.py` -- driver: loads a sparse dataset (via the
  forward benchmark's `load_dataset` / `build_sparse_data`), times
  forward/backward, cross-checks `grad_c`, writes JSON incrementally.
- `run_benchmarks.sh` -- sweep: generates a dataset per config, benchmarks, plots.
- `plot_results.py` -- forward-bars / backward-bars / gradient-error-markers
  figure and a backward-throughput figure.
