# Review: `batch/solver_interface`

## Overall assessment

The package mostly implements the intended design: a PIQP-native batched QP layout

```text
min 0.5 x' P x + c' x
s.t. A x = b
     h_l <= G x <= h_u
     x_l <= x <= x_u
```

with per-solver adapters converting that layout to each backend. The best part of
the design is that `BatchedQPSolver.benchmark()` separates input conversion,
setup, solve timing, result collection, and independent KKT scoring. That is the
right foundation for fair comparisons.

However, I would not call the current code fully correct or fully fair yet. There
are a few correctness hazards in direct use of the unified interface, and a few
benchmark fairness inconsistencies depending on which driver script calls it.

## Findings

### Medium: solver storage requirements should be explicit at the interface boundary

It is reasonable that dense-native solvers only accept dense data:

- `CupiqpDenseBatchedSolver._to_native()` assumes dense arrays.
- `QpaxBatchedSolver._prepare_data()` assumes dense arrays.
- `QpthBatchedSolver._prepare_data()` assumes dense arrays.

That matches their native backend APIs and is not itself a correctness problem.
The interface gap is that the package presents a unified solver abstraction, but
the storage requirements are only implicit in annotations/comments and are not
validated consistently. A user calling the classes directly with the wrong
storage layout can get object arrays, conversion failures, or misleading backend
errors instead of a clear interface error.

`JaxoptBatchedSolver` is the clearest concrete mismatch: its `_prepare_data()` is
annotated as `SparseBatchedQPDataHost`, but then calls `jnp.array(data.P)` and
`jnp.array(data.A)`, which only makes sense for dense `(B, *, n)` arrays, not
`UniformBatchedCsrMatrixHost`.

Recommendation: keep dense-native solvers dense, but make that contract explicit
with runtime checks such as `isinstance(data, DenseBatchedQPDataHost)` and clear
errors. `JaxoptBatchedSolver` should have its annotation and behavior brought
into agreement.

### High: `kkt_tol=None` in some benchmark callers makes success counts unfair

`BatchedQPSolver.benchmark()` defaults to an independent KKT check, which is good
and fair. But at least these callers disable it:

- `batch/chain_mass_ocp/benchmark_chain_mass_batched.py`
- `batch/huber_portfolio/benchmark_batched_qp.py`

With `kkt_tol=None`, `n_optimal` falls back to each solver's own status logic.
Those semantics differ across solvers: PIQP/cuPIQP expose statuses, qpth/jaxopt
do not expose reliable per-problem statuses, and stacked mega-QP solvers report
one status for the entire batch. That makes success counts and failure filtering
not directly comparable.

Recommendation: keep independent KKT scoring enabled everywhere unless there is
a documented reason not to. If a driver must disable it, the output should say
that optimality counts are solver-reported and not comparable.

### Medium: primal-only solvers can pass the independent KKT check on feasibility alone

The base KKT verdict uses `max(primal, dual, gap)` with `np.nanmax`; if a solver
does not provide duals, dual residual and gap are `nan`, so the verdict reduces
to primal feasibility. This is documented in `base.py` and
`batch/kkt_residuals.py`, but it is still a fairness gap for solvers like qpth
and jaxopt that return only `x`.

This means a feasible but non-optimal point can be counted as optimal for a
primal-only solver. That is especially relevant for projection problems, where
feasibility alone is often too weak.

Recommendation: report a separate field such as `kkt_certified=True/False`, or
count primal-only results as "feasible" rather than "optimal". For fair speed
tables, require duals/gap for `n_optimal`, or compare objective error against a
trusted reference when duals are unavailable.

### Medium: timing fairness depends on solver-specific setup/JIT conventions

The lifecycle intentionally excludes host-to-native conversion from timing, times
setup once, then excludes one warm-up solve. That is reasonable, but the setup
boundary is not equivalent across backends:

- JAX/qpax/jaxopt compilation is triggered on first `solve()`, so it is excluded
  by the warm-up rather than included in `setup_time_ms`.
- cuPIQP setup/factor preconditions are timed in `setup_time_ms`.
- Moreau uses `auto_tune=True`, so the first solve includes tuning work that is
  excluded by the benchmark warm-up.
- qoco performs host-to-device transfer inside `setup()`, while many other
  wrappers do that in `_prepare_data()` outside timing.
- cuClarabel caches Julia initialization at class level, which avoids charging
  repeated Julia startup to later benchmark cells.

These choices may be defensible for steady-state throughput, but they are not a
single universal timing policy.

Recommendation: name the benchmark mode explicitly, for example
`steady_state_solve_ms`, and document which costs are excluded per solver. If
setup-time comparisons are reported, include a second "cold start" mode or a
table of excluded costs.

### Medium: stacked solver iteration/status reporting is only a proxy

The stacked solvers (`cupiqp-sparse-stacked`, `moreau-torch-stacked`,
`cuclarabel`, `qoco-gpu`) solve one block-diagonal mega-QP. They correctly
reshape primal and dual vectors back to `(B, *)` for the KKT check, but
`n_iter_max`, `n_terminated`, and initial status fields come from one global
solve and are replicated over the batch.

The independent KKT pass corrects `n_optimal`, but iteration statistics remain
not comparable with native batched solvers where each problem has its own
trajectory.

Recommendation: mark stacked iteration counts as `stack_iterations` or omit them
from per-QP iteration distribution comparisons unless the plot explicitly
separates native-batched and stacked semantics.

### Low: optional dependency probing and imports are inconsistent

`base.py` correctly uses `find_spec()` for optional solver packages, but several
modules still try optional heavy imports at module import time (`cupy`, `nvtx`,
`scipy`, and attempted `torch`/`jax`). The comments say Torch/JAX are optional
and only touched inside methods, but the modules do attempt imports at import
time and assign `None` on `ModuleNotFoundError`.

This is mostly workable, but `__init__.py` imports every interface module, so a
missing hard import such as `cupy` or `nvtx` can prevent importing the package at
all even if the user only wants PIQP or type definitions.

Recommendation: make all non-core solver dependencies lazy inside methods, or
split imports so `from solver_interface import Piqp...` does not require GPU
libraries.

### Medium: `typedef.py` and `kkt_residuals.py` belong with the solver interface, but move them deliberately

Moving `batch/typedef.py` and `batch/kkt_residuals.py` into `batch/solver_interface/` is a good structural change. They define the canonical data/result contract and the independent quality check used by `BatchedQPSolver`, so keeping them beside the solver adapters would make the package boundary clearer.

The move needs import cleanup, because many files currently import `typedef` as a top-level module, and `base.py` imports `batch.kkt_residuals`. If moved, prefer package-relative imports inside `solver_interface`, for example `from .typedef import ...` and `from .kkt_residuals import ...`, while either updating external callers to import through `solver_interface` or leaving a short compatibility shim at `batch/typedef.py` during the transition.

Recommendation: move both files together, update `solver_interface/__init__.py` to re-export the data/result/KKT APIs, and keep compatibility wrappers only if existing benchmark scripts still rely on `from typedef import ...`.

### High: KKT residual docs claim multiplier sign checking, but the code does not enforce it

`BatchedKKTResidual.dual_residual` is documented as stationarity plus multiplier-sign violation. The implementation computes stationarity, but it does not add a penalty when reported inequality multipliers are negative. Because stationarity can still look good with a negative multiplier, this can incorrectly certify a primal-dual result that violates dual feasibility.

Recommendation: include `min(z, 0)` violations for `z_u`, `z_l`, `z_xu`, and `z_xl` in the dual residual, or change the documentation and review criteria to state that multiplier sign is not checked. The better fix is to check it, since the PIQP-native result contract says these multipliers are nonnegative.

### Medium: `typedef.py` should validate shape and layout invariants

The dataclasses currently accept inconsistent data silently: mismatched batch sizes, `A` without `b`, `G` without matching bound widths, non-square `P`, wrong vector lengths, or sparse `values.shape[1] != pattern.nnz`. These errors then fail later inside solver wrappers or the KKT checker, often with backend-specific messages.

Recommendation: add `__post_init__` validation to `UniformBatchedCsrMatrixHost`, `DenseBatchedQPDataHost`, `SparseBatchedQPDataHost`, and `BatchedQPResult`. This would make the unified interface much safer and would catch benchmark data bugs before timing starts.

### Low: a few data-layer docs are stale or misleading

`DenseBatchedQPDataHost.to_sparse()` says it builds the master CSR pattern from problem 0, but `_extract_sparse_batch()` correctly uses the union of all batch nonzero patterns. The implementation is the right one; the docstring should be updated.

`UniformBatchedCsrMatrixHost.to_cupiqp_sparse_format()` always converts values to `cp.float64`. That may be intentional if sparse cuPIQP benchmarking is always double precision, but it conflicts with the solver-level `dtype` option and should either accept a dtype argument or document the forced double precision.


## Solver API verification against docs/source

### Moreau

The current `MoreauBatchedSolver` call sequence matches Moreau docs for the
batched API: construct `CompiledSolver` with shared CSR row offsets/column
indices and cones, call `setup(P_values, A_values)` with `(B, nnz)` values,
then call `solve(qs, bs)` with `(B, n)` and `(B, m)` arrays. The conic
encoding used by `_moreau_member_cone_stack()` also matches Moreau form
`A x + s = b`, `s in K`, with equalities in a zero cone and finite upper,
lower, and box bounds mapped into nonnegative-cone rows.

The important caveat is `P`. Moreau `CompiledSolver` docs/source says `P` must
be full symmetric, not just upper triangular. The wrapper currently passes the
PIQP sparse `P` pattern as-is. That is correct only if the PIQP-native sparse
data has already stored both triangles for every off-diagonal. Add an explicit
validation or expansion step before `CompiledSolver` so a future upper-triangular
PIQP-style input cannot silently solve the wrong objective. Also note that the
installed Moreau Python wrapper coerces `P_values`, `A_values`, `q`, and `b` to
`float64`, so the solver `dtype="float32"` option is currently misleading for
Moreau.

`auto_tune=True` is consistent with Moreau batched solve guidance, but the first
solve includes tuning. Because the benchmark excludes one warm-up solve, the
reported solve time is a steady-state number, not cold-start time.

### qpax

The `QpaxBatchedSolver` call shape matches qpax documented dense API:
`solve_qp(Q, q, A, b, G, h, solver_tol=...)` with JAX `vmap`/`jit` over the
batch. The inequality conversion to `Gx <= h` is correct for upper, lower, and
box bounds, including the sign convention for lower-side multipliers after
mapping `-Gx <= -h_l`.

The wrapper finite inert-row replacement for infinite bounds is acceptable. qpax
itself removes `inf` inequality rows in its explicit PDIP implementation, but
replacing non-finite rows with `0*x <= 1` keeps one static batched shape and then
masks the corresponding slack/dual outputs back to zero. That is a fair choice
for JAX compilation.

The main qpax-specific quality note is precision: qpax docs warn that float32
needs a looser tolerance, around `1e-5` or larger. The wrapper default
`tol_abs=1e-6` can be too strict for `dtype="float32"`; either raise the default
for float32 or document that float32 qpax runs should pass a larger tolerance.

### qpth

The qpth wrapper uses the right high-level problem form and argument order for
`QPFunction`: batched `Q, p, G, h, A, b` for `0.5 z^T Q z + p^T z`, `Gz <= h`,
`Az = b`. Dense-only data is also appropriate because qpth is a dense batched QP
layer.

However, the current infinity handling is likely wrong. `interface_qpth.py`
passes `+inf` and `-inf` bounds directly into `h` and comments that qpth treats
`+inf` rows as inactive. I did not find that behavior in qpth docs/source; the
PDIP implementation uses `h` algebraically when initializing slacks and residuals
such as `Gx + s - h`. Infinite bounds can therefore create infinite slacks or
residuals instead of inactive rows. qpth should use the same inert-row conversion
as qpax, or build a finite uniform inequality matrix before calling
`QPFunction`.

qpth is not installed in the current `cupiqp` environment, so this is based on
the upstream docs/source rather than a local runtime check.

### cuClarabel

The cuClarabel wrapper cone conversion is structurally consistent with Clarabel
documented form `A x + s = b`, `s in K`: equalities are grouped in a zero cone,
finite inequality and bound rows are grouped in a nonnegative cone, and returned
duals are unpermuted back into the original PIQP-native order before splitting
upper/lower components.

Clarabel documentation says only the upper triangular part of `P` is needed. The
local CuClarabel branch also states that all data matrices are sparse and that
only upper triangular `P` is used; its problem-data layer applies `triu(P)`. Even
so, the Python wrapper currently sends a GPU CSR matrix built from `data.P`
directly. For robustness and parity with qoco-gpu, convert `P` to `sp.triu(P)`
before the GPU CSR bridge so the wrapper does not rely on hidden Julia-side
normalization.

Status accounting is coarse: `_collect_result()` treats a problem as terminated
only when the status string contains `solved`, and then assigns batch-level
counts from a per-problem solve. Independent KKT scoring mitigates this for
`n_optimal`, but termination/inaccuracy statuses should be tracked explicitly if
they are reported.

### qoco-gpu

The qoco-gpu stacked call is aligned with QOCO documented standard form:
`min 0.5 x^T P x + c^T x` subject to `Gx <=_C h`, `Ax=b`. The wrapper passes
`P` as upper triangular CSC, builds finite nonnegative-orthant inequalities,
uses `l=m_big`, `nsoc=0`, and supplies `A,b,G,h` in the documented `setup()`
order. That part looks correct.

The result-status caveat is that `_collect_result()` checks whether the status
string contains `solved`, so `QOCO_SOLVED_INACCURATE` may be counted as solved.
This is acceptable only when independent KKT scoring remains enabled. With
`kkt_tol=None`, qoco-gpu can over-report optimal batch members relative to
solvers whose inaccurate statuses are handled differently.

QOCO exposes update APIs for same-sparsity matrix/vector data. The current
wrapper rebuilds setup for each stacked problem, which is not a correctness
issue, but it should be documented as a setup-performance limitation if setup
costs are compared.

### Documentation checked

- Moreau batching/API docs: `https://docs.moreau.so/guide/batching.html`,
  `https://docs.moreau.so/api/core.html`
- qpax 0.0.12 docs: `https://pypi.org/project/qpax/0.0.12/`
- qpth docs/source: `https://locuslab.github.io/qpth/`,
  `https://raw.githubusercontent.com/locuslab/qpth/master/qpth/qp.py`
- Clarabel docs and local CuClarabel source: `https://clarabel.org/stable/python/getting_started_py/`,
  `https://clarabel.org/stable/julia/getting_started_jl/`
- QOCO docs/API: `https://qoco-org.github.io/qoco/`,
  `https://qoco-org.github.io/qoco/qoco/api/C.html`

## Positive notes

- The PIQP-native data model is clear and consistent across `BatchedQPData` and
  `BatchedQPResult`.
- Dense-to-sparse conversion uses the union sparsity pattern across the batch,
  avoiding the common "problem 0 pattern" bug.
- The KKT checker is solver-agnostic and works on both dense and shared-pattern
  sparse matrices without densifying sparse OCP-sized problems.
- Dual and slack unpacking for two-sided constraints is generally careful:
  lower-bound rows are encoded with negated operators, and multipliers are
  mapped back as nonnegative lower-side multipliers.
- `benchmark_chunks()` is a good design for streaming large pools while keeping
  per-chunk update and solve costs separate.

## Verdict

The code is directionally well designed and mostly correct for the current
benchmark drivers. The main fixes are to document/enforce each solver's native
storage contract, avoid solver-reported success counts in benchmark drivers, and
make primal-only solver results visibly less certified than full primal-dual KKT
results.
