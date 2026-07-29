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


def generate_sparse_projection(n, n_inequalities, B_max, seed, density,
                               condition_number=1.0, redundancy_frac=0.0,
                               tol=1e-6, slack_lo=0.05, slack_hi=0.5,
                               inside_frac=0.3,
                               gamma_in_hi=0.95,
                               gamma_out_lo=1.05, gamma_out_hi=2.0):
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
    scaled_sq = (values * D[:, indices]) ** 2
    row_norms = np.sqrt(np.add.reduceat(scaled_sq, indptr[:-1], axis=1))  # (B_max, m)
    slack = rng.uniform(slack_lo, slack_hi, (B_max, m))
    h_u = row_norms + slack                                   # b

    # ---- Queries: boundary-relative construction. For each element i, sample
    #      a unit direction z uniformly on S^{n-1} and walk along the ray
    #      x(r) = r * (D_i z) to the polytope boundary of {x : G_i x <= b_i}:
    #
    #          r_max = min over rows j with a_j^T (D_i z) > tol
    #                  of  b_j / (a_j^T (D_i z)).
    #
    #      The origin is interior (b > 0 by construction), so r_max is the first
    #      boundary crossing; rows with a_j^T (D_i z) <= tol never limit motion
    #      along the positive ray and are ignored. The query is then
    #
    #          q = gamma * r_max * (D_i z)
    #
    #      with gamma ~ U(0, gamma_in_hi) for exactly floor(inside_frac * B_max)
    #      interior queries and gamma ~ U(gamma_out_lo, gamma_out_hi) for the
    #      rest. Inside/outside is therefore DEFINED relative to the polytope
    #      itself -- not the inscribed ellipsoid -- and no rejection sampling is
    #      needed. Queries are shuffled afterwards so the interior and exterior
    #      samples are not stored in contiguous blocks.
    rng_q = np.random.default_rng(seed + 1)
    z = rng_q.standard_normal((B_max, n))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    u = D * z                                        # ray directions D_i z

    # a_j^T (D_i z) for every row of every element, vectorized over the shared
    # CSR pattern (same reduceat trick as the b computation above). Only rows
    # with a strictly positive product limit motion along the positive ray;
    # the threshold is a tiny division guard, NOT the solver tolerance -- a row
    # with a small positive product still constrains the ray (its candidate
    # b_j / (a_j^T D z) is just large) and must stay in the min, otherwise a
    # "gamma < 1" query could land outside the polytope.
    ray_tol = 1e-12
    ray_terms = values * u[:, indices]
    ray_prods = np.add.reduceat(ray_terms, indptr[:-1], axis=1)   # (B_max, m)
    with np.errstate(divide="ignore"):
        r_cand = np.where(ray_prods > ray_tol, h_u / ray_prods, np.inf)
    r_max = r_cand.min(axis=1)                                    # (B_max,)
    # Bounded polytope (m >= 2n w.h.p.): every ray must hit a facet.
    assert np.isfinite(r_max).all(), (
        "a query ray never hits the polytope boundary (unbounded direction); "
        "increase n_inequalities")

    n_in = int(np.floor(inside_frac * B_max))
    gamma = np.empty(B_max)
    gamma[:n_in] = rng_q.uniform(0.0, gamma_in_hi, n_in)
    gamma[n_in:] = rng_q.uniform(gamma_out_lo, gamma_out_hi, B_max - n_in)
    intended_inside = np.zeros(B_max, dtype=bool)
    intended_inside[:n_in] = True

    # Shuffle the interior/exterior ASSIGNMENT across batch elements (gamma and
    # label together), so the two groups are not contiguous blocks. Each query
    # must stay paired with its OWN polytope -- element i's q is built from
    # element i's boundary r_max -- so the queries themselves are not permuted
    # against the batch.
    perm = rng_q.permutation(B_max)
    gamma = gamma[perm]
    intended_inside = intended_inside[perm]

    qs = (gamma * r_max)[:, None] * u

    # ---- Validation: the construction must place every intended interior query
    #      inside {G x <= b} and every intended exterior query strictly outside.
    prod_terms = values * qs[:, indices]
    products = np.add.reduceat(prod_terms, indptr[:-1], axis=1)   # (B_max, m)
    viol = products - h_u
    assert (viol[intended_inside] <= tol).all(), (
        "an intended interior query violates G q <= b + tol")
    assert (viol[~intended_inside].max(axis=1) > tol).all(), (
        "an intended exterior query does not violate any inequality")

    # The label IS the construction (validated above); no feasibility-threshold
    # labelling is needed.
    inside_mask = intended_inside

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
        n_dup_effective=n_dup, tol=tol, inside_frac=inside_frac,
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
                "inside_frac": args.inside_frac,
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
                   help="Numerical tolerance for the ray/feasibility comparisons.")
    p.add_argument("--inside-frac", dest="inside_frac", type=float, default=0.3,
                   help="Fraction of queries placed INSIDE the polytope "
                        "(floor(inside_frac * B_max) interior queries; the rest "
                        "are placed outside, boundary-relative).")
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
        inside_frac=args.inside_frac,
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
