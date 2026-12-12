"""Batched QP solver interfaces, grouped by the KKT structure they exploit.

    from solver_interface import load_solver, QPDataHost

    solver = load_solver("cupiqp-dense")(tol_abs=1e-5)
    result = solver.benchmark(data, n_repeats=10)

Subpackages: ``dense`` (cuPIQP dense, qpax, PIQP dense), ``sparse`` (cuPIQP
sparse, Moreau, PIQP sparse) and ``multistage`` (cuPIQP multistage, HPIPM). The batched
CPU baselines (PIQP and HPIPM with OpenMP) they wrap are in ``cpu_solvers``. Importing
this package imports none of the solver libraries; ``load_solver`` imports only
the module of the solver asked for.
"""

from .base import (QPDataHost, SparseQPDataHost, OcpDataHost, GeneralOcpDataHost, QPResult, QPSolverInterface, SOLVERS,
                   SOLVER_COLORS, load_solver)

__all__ = ["QPDataHost", "SparseQPDataHost", "OcpDataHost", "GeneralOcpDataHost", "QPResult", "QPSolverInterface", "SOLVERS",
           "SOLVER_COLORS", "load_solver"]
