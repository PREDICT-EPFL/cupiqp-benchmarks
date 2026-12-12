"""Shared pieces of the dense and sparse batched PIQP solvers."""

import ctypes
from dataclasses import dataclass

import numpy as np

from . import _ffi

# PIQP status codes (same values as piqp::Status).
SOLVED = 1
MAX_ITER_REACHED = -1
PRIMAL_INFEASIBLE = -2
DUAL_INFEASIBLE = -3
NUMERICS = -8
UNSOLVED = -9
INVALID_SETTINGS = -10

STATUS_NAMES = {SOLVED: "solved", MAX_ITER_REACHED: "max iterations reached",
                PRIMAL_INFEASIBLE: "primal infeasible", DUAL_INFEASIBLE: "dual infeasible",
                NUMERICS: "numerics", UNSOLVED: "unsolved", INVALID_SETTINGS: "invalid settings"}


@dataclass
class BatchedResult:
    """Outcome of ``solve()``; the arrays are overwritten by the next ``solve()``.

    ``x`` has shape (B, n) in the solver's dtype; ``status`` and ``iter`` have shape (B,). ``status``
    holds PIQP status codes (``SOLVED`` = 1).
    """
    x: np.ndarray
    status: np.ndarray
    iter: np.ndarray

    @property
    def n_solved(self) -> int:
        return int((self.status == SOLVED).sum())


def vec(name, a, shape, dtype=np.float64):
    """C-contiguous array of ``dtype`` and the given shape, or None."""
    if a is None:
        return None
    a = np.ascontiguousarray(a, dtype=dtype)
    if a.shape != shape:
        raise ValueError(f"{name} has shape {a.shape}, expected {shape}")
    return a


class BatchedBase:
    """Handle, settings and thread configuration shared by both backends."""

    _kind = None

    def __init__(self, num_threads: int = 8, cpus=None, eps_abs: float = 1e-8, eps_rel: float = 1e-9,
                 eps_duality_gap_abs: float = None, eps_duality_gap_rel: float = None,
                 max_iter: int = 250, dtype: str = "float64", dynamic_schedule: bool = False,
                 dynamic_chunk: int = 1):
        if dtype not in ("float64", "float32"):
            raise ValueError(f"dtype must be 'float64' or 'float32', got {dtype!r}")
        self.dtype = np.dtype(dtype)
        if cpus is not None:
            cpus = [int(c) for c in cpus]
            num_threads = len(cpus)
        if num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        self.num_threads = int(num_threads)
        self.cpus = cpus
        self._settings = _ffi.Settings(
            eps_abs=eps_abs, eps_rel=eps_rel,
            eps_duality_gap_abs=eps_abs if eps_duality_gap_abs is None else eps_duality_gap_abs,
            eps_duality_gap_rel=eps_rel if eps_duality_gap_rel is None else eps_duality_gap_rel,
            max_iter=int(max_iter), dtype=int(dtype == "float32"), dynamic_schedule=int(bool(dynamic_schedule)),
            dynamic_chunk=max(1, int(dynamic_chunk)))
        cpu_arr = (ctypes.c_int * len(cpus))(*cpus) if cpus else None
        create = getattr(_ffi.lib(), f"piqp_{self._kind}_create")
        self._handle = create(ctypes.byref(self._settings), self.num_threads, cpu_arr)
        if not self._handle:
            raise RuntimeError(_ffi.last_error())
        self._is_setup = False
        self.B = self.n = None
        self.result = None

    def _vec(self, name, a, shape):
        """``a`` as a C-contiguous array of the solver's dtype and the given shape (or None)."""
        return vec(name, a, shape, self.dtype)

    def _check(self, code):
        if code != 0:
            raise RuntimeError(_ffi.last_error())

    def close(self):
        """Release the solvers and threads. Safe to call twice."""
        if getattr(self, "_handle", None):
            getattr(_ffi.lib(), f"piqp_{self._kind}_destroy")(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _make_result(self):
        self.result = BatchedResult(x=np.empty((self.B, self.n), dtype=self.dtype),
                                    status=np.empty(self.B, dtype=np.int32),
                                    iter=np.empty(self.B, dtype=np.int32))
