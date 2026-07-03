"""
Generate a sparse polytope-projection dataset and save it to a ``.npz`` file.

This is the canonical data source for ``benchmark_projection.py``. The projection
QP for batch element i is

    minimize    0.5 x_i^T x_i - q_i^T x_i
    subject to  G_i x_i <= h_u_i

with P = I, c = -q, and no equality / box constraints. Each batch element is a
different polytope that shares ONE structural sparsity pattern with the rest of
the batch (only the stored values differ), matching the ``UniformBatchedCsrMatrix``
format the sparse solvers consume.

Key properties (see the sibling ``issue.md`` for the full rationale):

* ``G`` uses a single shared structural mask, so the CSR structural density stays
  ~= ``density`` for every batch size (independent per-element masks would blow the
  shared pattern up to nearly dense via the union of nonzeros).
* Any conditioning scale ``D`` is folded into the stored ``G`` values, so the
  matrix the solver sees is the same one used to compute ``b``, ``inside_mask``,
  validation, and dense-solver inputs -- a single source of truth.
* Redundant (near-parallel) rows are added sparse-safely: a duplicate row inherits
  its parent row's nonzero columns and perturbs only the stored values.
* No dense ``A`` array is stored (it would be gigabytes at large configs); dense
  views are reconstructed from the sparse ``G`` per batch slice when needed.
* No box bounds: the projection objective is strictly convex, so it is well posed
  without a box.
"""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp


# Verification/labelling tolerance = this factor times the solver tolerance,
# matching benchmark_projection._VERIFY_TOL_FACTOR (IPM convergence is in the
# KKT residual, so the feasibility label is judged a bit looser than the solver).
_VERIFY_TOL_FACTOR = 20.0


def generate_sparse_projection(n, n_inequalities, B_max, seed, density,
                               condition_number=1.0, redundancy_frac=0.0,
                               tol=1e-6, slack_lo=0.05, slack_hi=0.5,
                               in_radius_hi=0.95,
                               out_radius_lo=3.0, out_radius_hi=6.0):
    """Build the sparse projection dataset as a dict of numpy arrays.

    Returns a dict with the shared CSR patterns/values for ``P`` and ``G``, the
    dense vectors (``c``, ``h_u``, ``qs``), the ``inside_mask`` label, and
    metadata / density diagnostics.
    """
    if condition_number < 1.0:
        raise ValueError(f"condition_number={condition_number} must be >= 1.0")
    if not (0.0 <= redundancy_frac < 1.0):
        raise ValueError(f"redundancy_frac={redundancy_frac} must be in [0, 1)")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density={density} must be in (0, 1]")

    m = int(n_inequalities)
    rng = np.random.default_rng(seed)

    # ---- Redundancy split: the last n_dup rows are near-duplicates of parents
    #      chosen from the normal-row prefix. Cap so >= n+1 normal rows remain.
    n_dup_target = int(redundancy_frac * m)
    n_dup_cap = max(0, m - (n + 1))
    n_dup = min(n_dup_target, n_dup_cap)
    n_normal = m - n_dup

    # ---- One shared structural mask for the normal rows. Every row gets at
    #      least one nonzero so no row is structurally empty.
    if density >= 1.0:
        normal_mask = np.ones((n_normal, n), dtype=bool)
    else:
        normal_mask = rng.random((n_normal, n)) < density
        for r in np.flatnonzero(~normal_mask.any(axis=1)):
            normal_mask[r, rng.integers(0, n)] = True

    # Parent row (fixed across the batch, so the pattern stays shared) for each
    # duplicate row; the duplicate inherits the parent's nonzero columns.
    parent_of_dup = rng.integers(0, n_normal, size=n_dup)

    # ---- Assemble the sorted-CSR pattern row by row (normal rows first, then
    #      duplicates). Columns within each row are ascending, so the flat
    #      concatenation is already a valid canonical CSR ordering.
    row_cols = [np.flatnonzero(normal_mask[r]) for r in range(n_normal)]
    for d in range(n_dup):
        row_cols.append(row_cols[int(parent_of_dup[d])])

    indptr = np.zeros(m + 1, dtype=np.int32)
    for r in range(m):
        indptr[r + 1] = indptr[r] + len(row_cols[r])
    nnz = int(indptr[-1])
    indices = np.concatenate(row_cols).astype(np.int32)

    # ---- Per-batch values: normal rows are i.i.d. Gaussian; duplicate rows are
    #      their parent's values plus a tiny perturbation on the SAME columns.
    values = np.empty((B_max, nnz))
    for r in range(n_normal):
        s0, s1 = indptr[r], indptr[r + 1]
        values[:, s0:s1] = rng.standard_normal((B_max, s1 - s0))
    eps = 1e-6
    for d in range(n_dup):
        r = n_normal + d
        p = int(parent_of_dup[d])
        s0, s1 = indptr[r], indptr[r + 1]
        ps0, ps1 = indptr[p], indptr[p + 1]
        values[:, s0:s1] = (values[:, ps0:ps1]
                            + eps * rng.standard_normal((B_max, s1 - s0)))

    # ---- Conditioning: the per-batch column scale D shapes only the polytope
    #      geometry (the b support function and the query scaling). The stored G
    #      stays the UNSCALED Gaussian, so the constraint matrix conditioning is
    #      unchanged -- this is an anisotropic-geometry stress test, not a
    #      genuinely ill-conditioned constraint matrix (which would make the KKT
    #      system cond ~= condition_number and needlessly blow up IPM iterations).
    #      G is still the single source of truth: b, inside_mask, validation, and
    #      the solver inputs all use this same stored (unscaled) G.
    if condition_number > 1.0:
        log_half = 0.5 * np.log10(condition_number)
        D = 10.0 ** rng.uniform(-log_half, +log_half, size=(B_max, n))
    else:
        D = np.ones((B_max, n))

    # ---- b = D-weighted support function of each row, ||G_row * D||_2 + slack,
    #      so the inscribed ellipsoid { D z : ||z|| <= 1 } lies inside {G x <= b}.
    #      Computed from the stored (unscaled) G and D; G itself is not scaled.
    #      Every row is nonempty, so reduceat over the CSR row segments is valid.
    sq = values * values
    scaled_sq = (values * D[:, indices]) ** 2
    row_norms = np.sqrt(np.add.reduceat(scaled_sq, indptr[:-1], axis=1))  # (B_max, m)
    slack = rng.uniform(slack_lo, slack_hi, (B_max, m))
    h_u = row_norms + slack                                   # b

    # ---- Queries: D-scaled so the "inside" half lands in the inscribed
    #      ellipsoid (r < in_radius_hi => inside), the "outside" half beyond it.
    rng_q = np.random.default_rng(seed + 1)
    n_in = B_max // 2
    z = rng_q.standard_normal((B_max, n))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    radii = np.empty(B_max)
    radii[:n_in] = rng_q.uniform(0.0, in_radius_hi, n_in)
    radii[n_in:] = rng_q.uniform(out_radius_lo, out_radius_hi, B_max - n_in)
    qs = D * (z * radii[:, None])
    qs = qs[rng_q.permutation(B_max)]

    # ---- inside_mask from half-space feasibility using the stored (unscaled) G,
    #      with the same relative tolerance/scale the after-solve verification uses.
    prod_terms = values * qs[:, indices]
    products = np.add.reduceat(prod_terms, indptr[:-1], axis=1)   # (B_max, m)
    label_tol = _VERIFY_TOL_FACTOR * tol
    g_fro = np.sqrt(sq.sum(axis=1))                              # (B_max,) unscaled G
    b_inf = np.max(h_u, axis=1)                                  # (B_max,)
    scale = np.maximum(g_fro, b_inf)
    inside_mask = (products - h_u <= label_tol * scale[:, None]).all(axis=1)

    # ---- P = I: diagonal CSR pattern, all-ones values.
    P_pattern = sp.eye(n, format="csr")
    P_values = np.ones((B_max, n))

    c = -qs

    structural_density = nnz / float(m * n)
    actual_value_density = np.count_nonzero(values) / float(B_max * m * n)

    return dict(
        # metadata
        n=n, n_inequalities=m, B_max=B_max, seed=seed, density=density,
        condition_number=condition_number, redundancy_frac=redundancy_frac,
        n_dup_effective=n_dup, tol=tol,
        structural_density=structural_density,
        actual_value_density=actual_value_density, G_nnz=nnz,
        # sparse P
        P_indptr=P_pattern.indptr.astype(np.int32),
        P_indices=P_pattern.indices.astype(np.int32),
        P_values=P_values, P_shape=np.array([n, n]),
        # sparse G
        G_indptr=indptr, G_indices=indices, G_values=values,
        G_shape=np.array([m, n]),
        # vectors + labels
        c=c, h_u=h_u, qs=qs, inside_mask=inside_mask,
    )


def _check_dataset(ds):
    """Regression assertions on a freshly generated dataset (issue step 12)."""
    n = int(ds["n"]); m = int(ds["n_inequalities"]); B_max = int(ds["B_max"])
    density = float(ds["density"])
    structural = float(ds["structural_density"])
    # Shared-pattern structural density must track the requested density, NOT
    # blow up toward 1.0 the way independent per-element masks + union would.
    assert abs(structural - density) < max(0.05, 0.25 * density), (
        f"structural density {structural:.4g} strayed from requested "
        f"{density:.4g}; shared-pattern generation is broken")
    assert int(ds["P_indptr"][-1]) == n, "P must be diagonal with nnz == n"
    assert ds["G_values"].shape == (B_max, int(ds["G_nnz"]))
    assert ds["P_values"].shape == (B_max, n)


def _dataset_matches(path, args) -> bool:
    """True iff an existing ``.npz`` at ``path`` was generated with exactly the
    requested parameters, so it is safe to reuse (avoids silently reusing a
    stale dataset when a generation knob changes). If you change the generation
    formula itself (not just parameters), rerun with --force to regenerate."""
    if not path.exists():
        return False
    try:
        with np.load(path) as z:
            want = {
                "n": args.n, "n_inequalities": args.n_inequalities,
                "B_max": args.B_max, "seed": args.seed,
            }
            for k, v in want.items():
                if k not in z.files or int(z[k]) != int(v):
                    return False
            close = {
                "density": args.density,
                "condition_number": args.condition_number,
                "redundancy_frac": args.redundancy_frac, "tol": args.tol,
            }
            for k, v in close.items():
                if k not in z.files or not np.isclose(float(z[k]), float(v)):
                    return False
    except Exception:
        return False
    return True


def main():
    p = argparse.ArgumentParser(
        description="Generate a sparse polytope-projection dataset (.npz).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--n", type=int, required=True, help="Polytope dimension.")
    p.add_argument("--n-inequalities", dest="n_inequalities", type=int, required=True,
                   help="Inequality rows per polytope (>= 2n keeps it bounded w.h.p.).")
    p.add_argument("--B-max", dest="B_max", type=int, required=True,
                   help="Largest batch size to generate (runs slice a prefix).")
    p.add_argument("--density", type=float, default=1.0,
                   help="Fraction of nonzeros in the shared G pattern, in (0, 1].")
    p.add_argument("--condition-number", dest="condition_number", type=float,
                   default=1.0, help="cond(D) folded into G (1.0 = well conditioned).")
    p.add_argument("--redundancy-frac", dest="redundancy_frac", type=float,
                   default=0.0, help="Fraction of rows made near-parallel duplicates.")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--tol", type=float, default=1e-6,
                   help="Solver tolerance the inside/outside label is scaled to.")
    p.add_argument("--save", type=Path, required=True, help="Output .npz path.")
    p.add_argument("--force", action="store_true",
                   help="Regenerate even if a matching dataset already exists.")
    args = p.parse_args()

    if not args.force and _dataset_matches(args.save, args):
        print(f"reusing existing dataset (params match) -> {args.save}")
        return

    ds = generate_sparse_projection(
        n=args.n, n_inequalities=args.n_inequalities, B_max=args.B_max,
        seed=args.seed, density=args.density,
        condition_number=args.condition_number,
        redundancy_frac=args.redundancy_frac, tol=args.tol,
    )
    _check_dataset(ds)

    n = int(ds["n"]); m = int(ds["n_inequalities"])
    print(f"projection dataset: n={n}, m={m}, B_max={int(ds['B_max'])}, "
          f"seed={int(ds['seed'])}")
    print(f"  density requested       = {float(ds['density']):.4g}")
    print(f"  G value nnz fraction    = {float(ds['actual_value_density']):.4g}")
    print(f"  G shared CSR structural = {float(ds['structural_density']):.4g}")
    print(f"  G nnz = {int(ds['G_nnz'])} / {m * n}  (P nnz = {n})")
    print(f"  condition_number={float(ds['condition_number']):g}, "
          f"redundancy_frac={float(ds['redundancy_frac']):g} "
          f"(=> {int(ds['n_dup_effective'])}/{m} near-parallel rows)")
    print(f"  inside/outside queries  = {int(ds['inside_mask'].sum())} / "
          f"{int((~ds['inside_mask']).sum())}")

    args.save.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.save, **ds)
    print(f"  saved dataset -> {args.save}")


if __name__ == "__main__":
    main()
