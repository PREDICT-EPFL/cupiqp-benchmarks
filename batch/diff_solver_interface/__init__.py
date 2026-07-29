"""Public API of the differentiable batched QP solver interfaces.

One module per solver family (``interface_<solver>.py``), all built on the
shared ``BatchedDiffQPSolver`` lifecycle in ``base.py`` (see its docstring for
the forward/backward measurement semantics). Import everything from the
package, not from the submodules:

    from diff_solver_interface import DIFF_SOLVER_CLASSES, SOLVER_COLORS
"""

from .base import (
    BatchedDiffQPSolver,
    BackwardBenchResult,
    SOLVER_COLORS,
    _CUPIQP_AVAILABLE,
    _QPAX_AVAILABLE,
    _MOREAU_AVAILABLE,
    _GRADIENT_SMOOTHING_MU,
)
from .interface_cupiqp import (
    CupiqpDenseDiffSolver,
    CupiqpDenseSmoothDiffSolver,
    CupiqpSparseDiffSolver,
    CupiqpSparseSmoothDiffSolver,
)
from .interface_qpax import (
    QpaxDiffSolver,
    QpaxSmoothDiffSolver,
)
from .interface_moreau import MoreauDiffSolver, MoreauSmoothDiffSolver

# Registry consumed by the benchmark driver. Each base solver appears with and
# without gradient smoothing so the backward-time plot can pair them. NOTE:
# the moreau solvers are built against cuDSS 0.7 and cannot share a process
# with cuPIQP (cuDSS 0.8) -- run_benchmarks.sh runs them in a separate conda
# env and merges the results.
DIFF_SOLVER_CLASSES = {
    "cupiqp-dense":         CupiqpDenseDiffSolver,
    "cupiqp-dense-smooth":  CupiqpDenseSmoothDiffSolver,
    "cupiqp-sparse":        CupiqpSparseDiffSolver,
    "cupiqp-sparse-smooth": CupiqpSparseSmoothDiffSolver,
    "qpax":                 QpaxDiffSolver,
    "qpax-smooth":          QpaxSmoothDiffSolver,
    "moreau":               MoreauDiffSolver,
    "moreau-smooth":        MoreauSmoothDiffSolver,
}

__all__ = [
    # core
    "BatchedDiffQPSolver",
    "BackwardBenchResult",
    "SOLVER_COLORS",
    # availability flags
    "_CUPIQP_AVAILABLE",
    "_QPAX_AVAILABLE",
    "_MOREAU_AVAILABLE",
    # shared gradient smoothing knob
    "_GRADIENT_SMOOTHING_MU",
    # solver interfaces
    "CupiqpDenseDiffSolver",
    "CupiqpDenseSmoothDiffSolver",
    "CupiqpSparseDiffSolver",
    "CupiqpSparseSmoothDiffSolver",
    "QpaxDiffSolver",
    "QpaxSmoothDiffSolver",
    "MoreauDiffSolver",
    "MoreauSmoothDiffSolver",
    # registry
    "DIFF_SOLVER_CLASSES",
]
