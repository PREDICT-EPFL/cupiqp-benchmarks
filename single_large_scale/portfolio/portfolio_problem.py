"""Portfolio-optimization QP problem generation.

Builds the mean-variance portfolio QP (low-rank-plus-diagonal risk model)
benchmarked by ``benchmark_portfolio.py``. Kept in its own module so that
the benchmark CLI (``benchmark_portfolio.py``) and the subprocess worker
(``_portfolio_worker.py``) can both import the problem without importing
each other.

See ``generate_portfolio_problem`` for the QP formulation and how the random
factor-model data is drawn.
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


def generate_portfolio_problem(n, k, seed=271324, density=0.3,
                               gamma=1.0) -> SingleQPData:
    """Build the portfolio-optimization QP for random factor-model data.

    Generation matches ClarabelBenchmarks'
    ``portfolio_optimization.jl``
    (https://github.com/oxfordcontrol/ClarabelBenchmarks) so that the
    problem instance is comparable across the two test harnesses:

      * ``F``: ``sprandn(n, k, density=0.3)`` factor loadings (standard
        normal nonzeros, Bernoulli sparsity);
      * ``D``: ``Diagonal(rand(n) * sqrt(k))`` asset-specific risk;
      * ``mu``: ``randn(n)`` expected returns;
      * ``gamma``: risk-aversion scalar (default 1);
      * **objective**: ``x^T D x + y^T y - 1/(2 gamma) mu^T x`` -- note
        the missing ``1/2`` factor on the quadratic terms compared to
        the OSQP-docs example, so the standard-form Hessian is
        ``P = 2 * blockdiag(D, I_k)``;
      * **per-size seed**: ``rng = MersenneTwister(271324 + n)``. We
        mirror this by seeding numpy's RNG with ``seed + n`` so that the
        problem instance scales reproducibly with n.

    Parameters
    ----------
    n : int
        Number of assets.
    k : int
        Number of factors (rank of the factor-model decomposition).
    seed : int
        RNG seed *base*; the actual seed is ``seed + n`` so that each
        problem size gets a fresh instance, matching
        ClarabelBenchmarks' ``MersenneTwister(271324 + n)`` convention.
    density : float
        Density of the factor-loading matrix F. ClarabelBenchmarks
        default 0.3.
    gamma : float
        Risk-aversion parameter (>0).

    Returns
    -------
    SingleQPData with sparse P (block-diag) and sparse A. Variable layout
    is z = [x (n); y (k)], total N = n + k.
    """
    # Per-n seed (mirrors ClarabelBenchmarks' ``MersenneTwister(271324 + n)``).
    rng = np.random.default_rng(seed + n)

    # F: n x k Bernoulli-sparse matrix with standard-normal nonzeros,
    # matching ``sprandn(rng, n, k, density)`` in ClarabelBenchmarks.
    F = sp.random(n, k, density=density, format='csc',
                  random_state=rng,
                  data_rvs=rng.standard_normal).astype(np.float64)

    # D: diag(rand(n) * sqrt(k))   -- asset-specific risk.
    d_diag = rng.random(n) * np.sqrt(k)
    D = sp.diags(d_diag, format='csc')

    mu = rng.standard_normal(n)

    N = n + k

    # Standard-form Hessian P. ClarabelBenchmarks writes the objective
    # without the conventional 1/2 factor (``x'Dx + y'y``), so in
    # ``min 0.5 z^T P z + c^T z`` form we need ``P = 2 * blockdiag(D, I_k)``.
    P = 2.0 * sp.block_diag([D, sp.eye(k, format='csc')], format='csc')

    # c = [-mu / (2 gamma); zeros(k)].
    c = np.hstack([-mu / (2.0 * gamma), np.zeros(k)])

    # Equality A: [[F^T, -I_k];
    #              [1^T,  0  ]]   shape (k+1, n+k).
    A_eq = sp.bmat([[F.T,                          -sp.eye(k, format='csc')],
                    [sp.csc_matrix(np.ones((1, n))), None]],
                   format='csc')
    b_eq = np.hstack([np.zeros(k), 1.0])

    # Box bounds: x in [0, 1], y unbounded.
    x_l = np.hstack([np.zeros(n),       np.full(k, -np.inf)])
    x_u = np.hstack([np.ones(n),        np.full(k, +np.inf)])

    return SingleQPData(
        P=P, c=c,
        A=A_eq, b=b_eq,
        x_l=x_l, x_u=x_u,
    )
