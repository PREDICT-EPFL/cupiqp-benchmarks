"""Batched HPIPM with OpenMP: numpy interface to the C++ library in ``cpp/``.

    from solver_interface.cpu_solvers.hpipm_batched import OcpBatchedSolver

Build the library once (see ``cpp/CMakeLists.txt``):

    cmake -S solver_interface/cpu_solvers/hpipm_batched/cpp -B solver_interface/cpu_solvers/hpipm_batched/cpp/build -G Ninja
    cmake --build solver_interface/cpu_solvers/hpipm_batched/cpp/build
"""

from .ocp import OcpBatchedSolver, BatchedResult, MODES, SUCCESS, MAX_ITER, MIN_STEP, NAN_SOL, INCONS_EQ

__all__ = ["OcpBatchedSolver", "BatchedResult", "MODES", "SUCCESS", "MAX_ITER", "MIN_STEP", "NAN_SOL", "INCONS_EQ"]
