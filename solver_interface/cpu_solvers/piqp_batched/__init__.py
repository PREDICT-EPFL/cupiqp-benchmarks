"""Batched PIQP with OpenMP: numpy interface to the C++ library in ``cpp/``.

    from solver_interface.cpu_solvers.piqp_batched import DenseBatchedSolver, SparseBatchedSolver, csr_from_dense

Build the library once (see ``cpp/CMakeLists.txt``):

    cmake -S solver_interface/cpu_solvers/piqp_batched/cpp -B solver_interface/cpu_solvers/piqp_batched/cpp/build -G Ninja
    cmake --build solver_interface/cpu_solvers/piqp_batched/cpp/build
"""

from ._common import (BatchedResult, SOLVED, MAX_ITER_REACHED, PRIMAL_INFEASIBLE, DUAL_INFEASIBLE,
                      NUMERICS, UNSOLVED, INVALID_SETTINGS, STATUS_NAMES)
from .dense import DenseBatchedSolver
from .sparse import SparseBatchedSolver, csr_from_dense

__all__ = ["DenseBatchedSolver", "SparseBatchedSolver", "csr_from_dense", "BatchedResult",
           "SOLVED", "MAX_ITER_REACHED", "PRIMAL_INFEASIBLE", "DUAL_INFEASIBLE", "NUMERICS",
           "UNSOLVED", "INVALID_SETTINGS", "STATUS_NAMES"]
