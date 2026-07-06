"""
Solution validation for the batched chain-of-mass benchmark.

Correctness here is checked pragmatically: each GPU solver's flat primal solution
is compared element-by-element against HPIPM's solution (the trusted CPU
reference). This is a cheap sanity check on agreement, not a proof of optimality
and not a KKT residual check (densifying the OCP KKT system would be far too
expensive at large batch sizes).
"""

import numpy as np


def primal_diff_vs_ref(x: np.ndarray, x_ref: np.ndarray):
    """Max primal disagreement of ``x`` vs reference ``x_ref`` over the batch.

    Both arrays are the flat stacked primal solutions, shape ``(B, D)``. Returns
    ``(abs_diff, rel_diff)``:

    * ``abs_diff = max_b ||x_b - x_ref_b||_inf``
    * ``rel_diff = max_b ( ||x_b - x_ref_b||_inf / max(1, ||x_ref_b||_inf) )``

    The relative form is reported alongside the absolute one because the absolute
    error alone is misleading across different problem sizes and state/input
    scales.
    """
    x = np.asarray(x, dtype=np.float64)
    x_ref = np.asarray(x_ref, dtype=np.float64)
    if x.shape != x_ref.shape:
        raise ValueError(
            f"shape mismatch: x has {x.shape}, reference has {x_ref.shape}.")
    per_elem = np.linalg.norm(x - x_ref, ord=np.inf, axis=1)        # (B,)
    ref_scale = np.maximum(1.0, np.linalg.norm(x_ref, ord=np.inf, axis=1))
    abs_diff = float(per_elem.max())
    rel_diff = float((per_elem / ref_scale).max())
    return abs_diff, rel_diff
