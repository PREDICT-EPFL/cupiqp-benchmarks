"""The ``hpipm_python`` OCP classes in double or single precision.

``hpipm_python`` only wraps the double precision C API (``d_ocp_qp_*``) of
``libhpipm``, which also exports the single precision API (``s_ocp_qp_*``). The
single precision classes are built here at import time from the installed
wrapper sources by switching the C function prefix, the ctypes scalar type and
the numpy dtype; no HPIPM code is copied into this repository.
"""

import importlib.util
import os
import re

_WRAPPER_FILES = {
    "dim": ("hpipm_ocp_qp_dim", "hpipm_ocp_qp_dim"),
    "qp": ("hpipm_ocp_qp", "hpipm_ocp_qp"),
    "sol": ("hpipm_ocp_qp_sol", "hpipm_ocp_qp_sol"),
    "arg": ("hpipm_ocp_qp_solver_arg", "hpipm_ocp_qp_solver_arg"),
    "solver": ("hpipm_ocp_qp_solver", "hpipm_ocp_qp_solver"),
}


def _single_precision_source(src: str) -> str:
    src = src.replace("d_ocp_qp", "s_ocp_qp").replace("c_double", "c_float")
    src = src.replace("np.float64", "np.float32")
    # float buffers created without a dtype (float64 by default) -> float32
    return re.sub(r"np\.zeros\((\([^()]*\))\)", r"np.zeros(\1, dtype=np.float32)", src)


def load_hpipm_classes(dtype: str):
    """Return ``(dim, qp, sol, solver_arg, solver)`` classes for ``float64`` or ``float32``."""
    if dtype == "float64":
        from hpipm_python import (hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol,
                                  hpipm_ocp_qp_solver_arg, hpipm_ocp_qp_solver)
        return (hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol,
                hpipm_ocp_qp_solver_arg, hpipm_ocp_qp_solver)
    if dtype != "float32":
        raise ValueError(f"unsupported dtype {dtype!r}")
    pkg = os.path.dirname(importlib.util.find_spec("hpipm_python").origin)
    classes = []
    for key in ("dim", "qp", "sol", "arg", "solver"):
        module, cls = _WRAPPER_FILES[key]
        with open(os.path.join(pkg, "wrapper", module + ".py")) as f:
            src = _single_precision_source(f.read())
        namespace = {"__name__": module + "_float32"}
        exec(compile(src, module + "_float32", "exec"), namespace)
        classes.append(namespace[cls])
    return tuple(classes)
