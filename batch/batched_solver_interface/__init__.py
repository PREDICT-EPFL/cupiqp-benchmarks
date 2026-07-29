"""Public API of the batched QP solver interfaces.

One module per solver family (``interface_<solver>.py``), all built on the
shared ``BatchedQPSolver`` lifecycle in ``base.py``. Import everything from
the package, not from the submodules:

    from batched_solver_interface import CupiqpSparseBatchedSolver, SOLVER_COLORS

The batched QP data / result types are re-exported from ``typedef`` for
convenience, so downstream code needs only this one import.
"""

from typedef import (
    OcpBatchSpec,
    SparseBatchedQPDataHost,
    DenseBatchedQPDataHost,
    UniformBatchedCsrMatrixHost,
    BatchedQPData,
    BatchedQPResult,
)
from .base import (
    BatchedQPSolver,
    SOLVER_COLORS,
    _CUPIQP_AVAILABLE,
    _QPAX_AVAILABLE,
    _QPTH_AVAILABLE,
    _PIQP_AVAILABLE,
    _MOREAU_AVAILABLE,
    _JAXOPT_AVAILABLE,
    _QOCO_AVAILABLE,
)
from .interface_cupiqp import (
    CupiqpBatchedSolverBase,
    CupiqpDenseBatchedSolver,
    CupiqpSparseBatchedSolver,
    CupiqpSparseStackedBatchedSolver,
    CupiqpOcpBatchedSolver,
)
from .interface_qpax import QpaxBatchedSolver
from .interface_qpth import QpthBatchedSolver
from .interface_hpipm import HpipmOcpBatchedSolver
from .interface_piqp import (
    PiqpMultistageBatchedSolver,
    PiqpCpuBatchedSolverBase,
    PiqpSparseCpuBatchedSolver,
    PiqpDenseCpuBatchedSolver,
    PiqpCpuSingleSolverBase,
    PiqpSparseCpuSingleSolver,
    PiqpDenseCpuSingleSolver,
)
from .interface_moreau import (
    MoreauBatchedSolver,
    MoreauCudssBatchedSolver,
    MoreauQdldlBatchedSolver,
    MoreauStackedBatchedSolver,
)
from .interface_jaxopt import JaxoptBatchedSolver
from .interface_cuclarabel import CuClarabelBatchedSolver, _CUCLARABEL_AVAILABLE
from .interface_qocogpu import QocoGpuBatchedSolver

__all__ = [
    # data / result types (re-exported from typedef)
    "SparseBatchedQPDataHost",
    "DenseBatchedQPDataHost",
    "UniformBatchedCsrMatrixHost",
    "BatchedQPData",
    "BatchedQPResult",
    "OcpBatchSpec",
    # core
    "BatchedQPSolver",
    "SOLVER_COLORS",
    # availability flags
    "_CUPIQP_AVAILABLE",
    "_QPAX_AVAILABLE",
    "_QPTH_AVAILABLE",
    "_PIQP_AVAILABLE",
    "_MOREAU_AVAILABLE",
    "_JAXOPT_AVAILABLE",
    "_QOCO_AVAILABLE",
    "_CUCLARABEL_AVAILABLE",
    # solver interfaces
    "CupiqpBatchedSolverBase",
    "CupiqpDenseBatchedSolver",
    "CupiqpSparseBatchedSolver",
    "CupiqpSparseStackedBatchedSolver",
    "CupiqpOcpBatchedSolver",
    "QpaxBatchedSolver",
    "QpthBatchedSolver",
    "HpipmOcpBatchedSolver",
    "PiqpMultistageBatchedSolver",
    "PiqpCpuBatchedSolverBase",
    "PiqpSparseCpuBatchedSolver",
    "PiqpDenseCpuBatchedSolver",
    "PiqpCpuSingleSolverBase",
    "PiqpSparseCpuSingleSolver",
    "PiqpDenseCpuSingleSolver",
    "MoreauBatchedSolver",
    "MoreauCudssBatchedSolver",
    "MoreauQdldlBatchedSolver",
    "MoreauStackedBatchedSolver",
    "JaxoptBatchedSolver",
    "CuClarabelBatchedSolver",
    "QocoGpuBatchedSolver",
]
