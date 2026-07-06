"""
Generate a batched chain-of-mass OCP-QP dataset and save it to a ``.npz`` file.

This is the canonical data source for ``benchmark_chain_mass_batched.py``. It
builds a batch of ``B_max`` chain-of-mass optimal-control QPs that share the
dynamics, terminal cost, and box bounds, and are perturbed per batch element in
their stage cost weights ``Q, R`` and their initial state ``x0`` (see
``chain_mass_batched_problem.generate_batched_chain_mass`` for the perturbation
model). Splitting generation out means the expensive batch is built once and
every batch-size run slices a prefix of the same problem family.

The stored fields mirror the two representations the solvers consume:

* the flat stacked sparse QP -- the shared CSR patterns for ``P`` and ``A`` plus
  the per-element ``P`` values and the shared ``A`` values, and
* the OCP spec -- the shared dynamics ``Ad, Bd`` and terminal cost ``QN`` plus
  the per-element cost diagonals ``Q_diag, R_diag`` and initial state ``x0``.

The box bounds and the zero ``c``/``b`` vectors are not stored; they are rebuilt
on load from the shared template with the stage-0 state pinned to ``x0``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_BATCH_DIR = _HERE.parent
if str(_BATCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BATCH_DIR))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from chain_mass_batched_problem import generate_batched_chain_mass  # noqa: E402


def build_dataset(M, N, B_max, seed, weight_perturb, x0_bound_lo, x0_bound_hi) -> dict:
    """Generate the batch and pack it into a dict of numpy arrays for ``.npz``.

    Returns the metadata scalars, the shared CSR patterns/values for ``P`` and
    ``A``, and the OCP-spec arrays. ``load_chain_mass_dataset`` reads these back.
    """
    data, spec = generate_batched_chain_mass(
        M, N, B_max, seed=seed, weight_perturb=weight_perturb,
        x0_bound_lo=x0_bound_lo, x0_bound_hi=x0_bound_hi)

    return dict(
        # metadata
        M=M, N=N, nx=spec.nx, nu=spec.nu, B_max=B_max, seed=seed,
        weight_perturb=weight_perturb,
        x0_bound_lo=x0_bound_lo, x0_bound_hi=x0_bound_hi,
        nx_max=spec.nx_max, nu_max=spec.nu_max,
        # shared OCP data
        Ad=spec.Ad, Bd=spec.Bd, QN=spec.QN,
        # per-element OCP data (diagonal cost blocks + initial state)
        Q_diag=np.ascontiguousarray(np.diagonal(spec.Q, axis1=1, axis2=2)),
        R_diag=np.ascontiguousarray(np.diagonal(spec.R, axis1=1, axis2=2)),
        x0=spec.x0,
        # flat sparse P: shared pattern, per-element values
        P_indptr=data.P.pattern.indptr.astype(np.int32),
        P_indices=data.P.pattern.indices.astype(np.int32),
        P_shape=np.array(data.P.pattern.shape),
        P_values=data.P.values,
        # flat sparse A: shared pattern and shared (single-row) values
        A_indptr=data.A.pattern.indptr.astype(np.int32),
        A_indices=data.A.pattern.indices.astype(np.int32),
        A_shape=np.array(data.A.pattern.shape),
        A_values=np.ascontiguousarray(data.A.values[0]),
    )


def _check_dataset(ds):
    """Sanity assertions on a freshly built dataset before saving."""
    M, N = int(ds["M"]), int(ds["N"])
    nx, nu, B_max = int(ds["nx"]), int(ds["nu"]), int(ds["B_max"])
    D = N * (nx + nu) + nx
    assert nx == 2 * M and nu == M - 1, "state/input dims inconsistent with M"
    assert ds["P_shape"][0] == D and ds["P_shape"][1] == D, "flat P is not D x D"
    assert ds["P_values"].shape[0] == B_max, "P values missing the batch axis"
    assert ds["Q_diag"].shape == (B_max, nx) and ds["R_diag"].shape == (B_max, nu)
    assert ds["x0"].shape == (B_max, nx)
    # Perturbed weights must stay strictly positive (positive definite cost).
    assert (ds["Q_diag"] > 0).all() and (ds["R_diag"] > 0).all()


def _dataset_matches(path, args) -> bool:
    """True iff an existing ``.npz`` at ``path`` was generated with exactly the
    requested parameters. Only consulted under ``--reuse``; note it checks
    parameters, not the generation formula, so an existing file made by older
    code with the same parameters still counts as a match. The default (always
    regenerate) is what keeps a code change from being benchmarked against a
    stale dataset -- use ``--reuse`` only when you deliberately want the old
    data."""
    if not path.exists():
        return False
    try:
        with np.load(path) as z:
            want = {"M": args.num_masses, "N": args.horizon, "B_max": args.B_max,
                    "seed": args.seed}
            for k, v in want.items():
                if k not in z.files or int(z[k]) != int(v):
                    return False
            close = {"weight_perturb": args.weight_perturb,
                     "x0_bound_lo": args.x0_bound_lo,
                     "x0_bound_hi": args.x0_bound_hi}
            for k, v in close.items():
                if k not in z.files or not np.isclose(float(z[k]), float(v)):
                    return False
    except Exception:
        return False
    return True


def main():
    p = argparse.ArgumentParser(
        description="Generate a batched chain-of-mass OCP-QP dataset (.npz).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--num-masses", dest="num_masses", type=int, required=True,
                   help="Number of masses M (state dim nx=2M, input dim nu=M-1).")
    p.add_argument("--horizon", type=int, required=True, help="OCP horizon N.")
    p.add_argument("--B-max", dest="B_max", type=int, required=True,
                   help="Largest batch size to generate (runs slice a prefix).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight-perturb", dest="weight_perturb", type=float, default=0.2,
                   help="Max relative perturbation of the stage cost weights Q, R "
                        "(clipped Gaussian; 0 disables). Must be in [0, 1).")
    p.add_argument("--x0-bound-lo", dest="x0_bound_lo", type=float, default=0.5,
                   help="Lower end of the per-element initial-state magnitude "
                        "range (bound ~ U(lo, hi), then x0 ~ U(-bound, bound)).")
    p.add_argument("--x0-bound-hi", dest="x0_bound_hi", type=float, default=1.5,
                   help="Upper end of the per-element initial-state magnitude "
                        "range. Raise it to spread x0 over a wider set.")
    p.add_argument("--save", type=Path, required=True, help="Output .npz path.")
    p.add_argument("--reuse", action="store_true",
                   help="Reuse an existing dataset at --save if its parameters "
                        "match, instead of regenerating. Default: always "
                        "regenerate (overwrite), so a code change is never "
                        "benchmarked against a stale dataset.")
    args = p.parse_args()

    if args.reuse and _dataset_matches(args.save, args):
        print(f"reusing existing dataset (params match) -> {args.save}")
        return

    ds = build_dataset(
        M=args.num_masses, N=args.horizon, B_max=args.B_max, seed=args.seed,
        weight_perturb=args.weight_perturb,
        x0_bound_lo=args.x0_bound_lo, x0_bound_hi=args.x0_bound_hi)
    _check_dataset(ds)

    M, N = int(ds["M"]), int(ds["N"])
    nx, nu = int(ds["nx"]), int(ds["nu"])
    print(f"chain-of-mass dataset: M={M} (nx={nx}, nu={nu}), N={N}, "
          f"B_max={int(ds['B_max'])}, seed={int(ds['seed'])}")
    print(f"  flat dim D          = {N * (nx + nu) + nx}")
    print(f"  flat P nnz          = {int(ds['P_values'].shape[1])}")
    print(f"  weight_perturb      = {float(ds['weight_perturb'])} (relative)")
    print(f"  x0 bound range      = [{float(ds['x0_bound_lo'])}, {float(ds['x0_bound_hi'])}]")

    args.save.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.save, **ds)
    print(f"  saved dataset -> {args.save}")


if __name__ == "__main__":
    main()
