"""Huber-fitting QP problem generation.

Builds the robust least-squares (Huber loss) QP instance benchmarked by
``benchmark_huber.py``. Kept in its own module so that the benchmark CLI
(``benchmark_huber.py``) and the subprocess worker (``_huber_worker.py``)
can both import the problem without importing each other.

See ``generate_huber_problem`` for the QP formulation and how the random
regression data is drawn.
"""

import sys
import os

import numpy as np
import scipy.sparse as sp

current_dir = os.path.dirname(os.path.abspath(__file__))
# single_large_scale/ -- holds single_solver_interface.py
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from single_solver_interface import SingleQPData


def generate_huber_problem(m, n, seed=0, density=0.125,
                           outlier_frac=0.05) -> SingleQPData:
    """Build the Huber fitting QP for random regression data.

    Generation matches ClarabelBenchmarks' ``huber_fitting.jl``
    (https://github.com/oxfordcontrol/ClarabelBenchmarks) so that the
    *problem instance* is comparable across the two test harnesses:

      * sparse-normal regression matrix ``A`` of density 0.125;
      * ground-truth coefficients ``x_true = randn(n) / sqrt(n)``;
      * inlier noise (95% of rows) ``0.5 * randn``;
      * outlier noise (5% of rows)  ``10  * rand`` (uniform, positive).

    Parameters
    ----------
    m : int
        Number of residuals (observations).
    n : int
        Number of features.
    seed : int
        RNG seed.
    density : float
        Density of the regression matrix A. ClarabelBenchmarks uses 0.125.
    outlier_frac : float
        Fraction of observations corrupted by heavy-tailed noise.
        ClarabelBenchmarks uses 0.05.

    Returns
    -------
    SingleQPData with sparse P, A and dense c, b, x_l, x_u. Variable layout
    is z = [x (n); u (m); r (m); s (m)], total N = n + 3m.
    """
    rng = np.random.default_rng(seed)

    # Regression matrix A: sprandn(m, n, 0.125) -- standard-normal nnz
    # values on a Bernoulli sparsity pattern.
    A_data = sp.random(m, n, density=density, format='csr',
                       random_state=rng,
                       data_rvs=rng.standard_normal).astype(np.float64)

    # x_true = randn(n) / sqrt(n)  (dense gaussian, scaled by 1/sqrt(n)).
    x_true = rng.standard_normal(n) / np.sqrt(n)

    # Noise: 95% rows N(0, 0.25), 5% rows U[0, 10].
    inlier_mask = rng.random(m) >= outlier_frac      # 1 - outlier_frac inliers
    noise = np.where(
        inlier_mask,
        0.5 * rng.standard_normal(m),
        10.0 * rng.random(m),
    )
    b = A_data @ x_true + noise

    N = n + 3 * m

    # P = blkdiag(0_n, 2 I_m, 0_m, 0_m) -- factor 2 because objective is
    # 0.5 z^T P z and we want u^T u term.
    P_diag = np.zeros(N)
    P_diag[n:n + m] = 2.0
    P = sp.diags(P_diag, format='csr')

    # c = [0_n; 0_m; 2*1_m; 2*1_m]
    c = np.zeros(N)
    c[n + m:] = 2.0

    # A_eq = [A | -I_m | -I_m | +I_m]   (m x N)
    eye_m = sp.eye(m, format='csr')
    A_eq = sp.hstack([A_data, -eye_m, -eye_m, eye_m], format='csr')

    # Bounds: r, s >= 0; x and u unbounded
    x_l = np.full(N, -np.inf)
    x_u = np.full(N, +np.inf)
    x_l[n + m:] = 0.0

    return SingleQPData(
        P=P, c=c,
        A=A_eq, b=b,
        x_l=x_l, x_u=x_u,
    )
