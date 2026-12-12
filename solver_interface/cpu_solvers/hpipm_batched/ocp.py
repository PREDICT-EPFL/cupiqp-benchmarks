"""Batched HPIPM with OpenMP for optimal control problems (numpy interface to the C++ library in ``cpp/``)."""

import ctypes
from dataclasses import dataclass

import numpy as np

from . import _ffi

MODES = {"speed_abs": 0, "speed": 1, "balance": 2, "robust": 3}
# HPIPM status codes
SUCCESS, MAX_ITER, MIN_STEP, NAN_SOL, INCONS_EQ = 0, 1, 2, 3, 4


@dataclass
class BatchedResult:
    """Outcome of ``solve()``; the arrays are overwritten by the next ``solve()``.

    ``x`` (B, n) is the flat solution [x_0; u_0; ...; x_N]; ``status`` and ``iter`` have shape (B,); ``status`` 0 is success.
    """
    x: np.ndarray
    status: np.ndarray
    iter: np.ndarray

    @property
    def n_solved(self) -> int:
        return int((self.status == SUCCESS).sum())


class OcpBatchedSolver:
    """Solve a batch of OCPs with one HPIPM solver per OpenMP thread.

    The problem is the one of ``cpp/include/hpipm_batched.h`` (dynamics, costs with optional cross terms ``S``, input bounds,
    optional state bounds, general constraints ``lg <= C x + D u <= ug`` with an optional state part ``C`` and the initial state ``x0``). Every field is given without a batch axis (shared by the batch) or with a
    leading batch axis. With ``cpus`` (core ids) thread ``k`` is pinned to ``cpus[k]`` and the number of threads is
    ``len(cpus)``. ``dynamic_schedule`` selects a dynamic OpenMP loop schedule, which balances problems that need very different
    numbers of iterations.
    """

    def __init__(self, num_threads: int = 8, cpus=None, tol: float = 1e-6, max_iter: int = 300, mode: str = "balance",
                 dynamic_schedule: bool = True, dynamic_chunk: int = 1):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        if cpus is not None:
            cpus = [int(c) for c in cpus]
            num_threads = len(cpus)
        if num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        self.num_threads, self.cpus = int(num_threads), cpus
        settings = _ffi.Settings(tol_stat=tol, tol_eq=tol, tol_ineq=tol, tol_comp=tol, iter_max=int(max_iter), mode=MODES[mode],
                                 dynamic_schedule=int(bool(dynamic_schedule)), dynamic_chunk=max(1, int(dynamic_chunk)))
        cpu_arr = (ctypes.c_int * len(cpus))(*cpus) if cpus else None
        self._handle = _ffi.lib().hpipm_ocp_create(ctypes.byref(settings), self.num_threads, cpu_arr)
        if not self._handle:
            raise RuntimeError(_ffi.last_error())
        self._problem = None
        self._idxbx = []

    def _build(self, x0, N, nx, nu, ng, fields):
        fields = dict(fields)
        lbx, ubx = fields.pop("lbx", None), fields.pop("ubx", None)
        C = fields.pop("C", None)
        masks = {m: fields.pop(m, None) for m in ("lbu_mask", "ubu_mask", "lg_mask", "ug_mask")}
        B = x0.shape[0]
        shapes = {"A": (N, nx, nx), "Bm": (N, nx, nu), "b": (N, nx), "Q": (N + 1, nx, nx), "R": (N, nu, nu), "q": (N + 1, nx),
                  "r": (N, nu), "D": (N, ng, nu), "lg": (N + 1, ng), "ug": (N + 1, ng), "lbu": (N, nu), "ubu": (N, nu),
                  "S": (N, nu, nx), "C": (N + 1, ng, nx)}
        prob = _ffi.Problem(B=B, N=N, nx=nx, nu=nu, ng=ng)
        keep = {"x0": np.ascontiguousarray(x0, dtype=np.float64)}
        prob.x0 = keep["x0"].ctypes.data
        for name in _ffi.FIELDS + _ffi.OPTIONAL_FIELDS:
            a = fields.get(name)
            if a is None:
                continue
            a = np.ascontiguousarray(a, dtype=np.float64)
            if a.shape == shapes[name]:
                batched = 0
            elif a.shape == (B,) + shapes[name]:
                batched = 1
            else:
                raise ValueError(f"{name} has shape {a.shape}, expected {shapes[name]} or {(B,) + shapes[name]}")
            keep[name] = a
            setattr(prob, name, a.ctypes.data)
            setattr(prob, name + "_batched", batched)
        if C is not None:                                                            # state part of the general constraints, (N + 1, ng, nx) shared or batched
            C = np.ascontiguousarray(C, dtype=np.float64)
            if C.shape == (N + 1, ng, nx):
                prob.C_batched = 0
            elif C.shape == (B, N + 1, ng, nx):
                prob.C_batched = 1
            else:
                raise ValueError(f"C has shape {C.shape}, expected {(N + 1, ng, nx)} or {(B, N + 1, ng, nx)}")
            keep["C"] = C
            prob.C = C.ctypes.data
        mask_shapes = {"lbu_mask": (N, nu), "ubu_mask": (N, nu), "lg_mask": (N + 1, ng), "ug_mask": (N + 1, ng)}
        for name, a in masks.items():
            if a is None:
                continue
            a = np.ascontiguousarray(a, dtype=np.float64)
            if a.shape != mask_shapes[name]:
                raise ValueError(f"{name} has shape {a.shape}, expected {mask_shapes[name]}")
            keep[name] = a
            setattr(prob, name, a.ctypes.data)
        nbx = len(self._idxbx)
        prob.nbx = nbx
        if nbx:
            keep["idxbx"] = np.ascontiguousarray(self._idxbx, dtype=np.int32)
            prob.idxbx = keep["idxbx"].ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            for name, a in (("lbx", lbx), ("ubx", ubx)):
                if a is None:
                    raise ValueError("lbx and ubx are required when idxbx is given")
                a = np.ascontiguousarray(a, dtype=np.float64)
                if a.shape == (N, nbx):
                    batched = 0
                elif a.shape == (B, N, nbx):
                    batched = 1
                else:
                    raise ValueError(f"{name} has shape {a.shape}, expected {(N, nbx)} or {(B, N, nbx)}")
                keep[name] = a
                setattr(prob, name, a.ctypes.data)
                setattr(prob, name + "_batched", batched)
        return prob, keep

    def setup(self, N, nx, nu, ng, x0, idxbx=None, **fields):
        """Build the per-thread solvers from the dimensions; ``fields`` are the arrays of ``solve`` (their values are kept).

        ``idxbx`` (optional) lists states that are bounded at the stages 1..N; ``lbx`` and ``ubx`` (N, len(idxbx)) (row k - 1: stage k) are then fields too.
        """
        self._dims = (N, nx, nu, ng)
        self._idxbx = list(idxbx) if idxbx else []
        self.set_data(x0, **fields)
        prob, _ = self._problem
        if _ffi.lib().hpipm_ocp_setup(self._handle, ctypes.byref(prob)) != 0:
            raise RuntimeError(_ffi.last_error())
        self._x = np.empty((prob.B, N * (nx + nu) + nx))
        self._status = np.zeros(prob.B, dtype=np.int32)
        self._iter = np.zeros(prob.B, dtype=np.int32)

    def set_data(self, x0, **fields):
        """Replace the data of the batch (same structure as in ``setup``); fields: A, Bm, b, Q, R, q, r, D, lg, ug, lbu, ubu, optional S and C (and lbx, ubx with state bounds; C, the state part of the general constraints; lbu_mask, ubu_mask, lg_mask, ug_mask)."""
        N, nx, nu, ng = self._dims
        self._problem = self._build(np.asarray(x0), N, nx, nu, ng, fields)

    def solve(self) -> BatchedResult:
        """Solve all problems of the batch in one OpenMP parallel loop."""
        prob, _ = self._problem
        ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        if _ffi.lib().hpipm_ocp_solve(self._handle, ctypes.byref(prob), self._x.ctypes.data, ip(self._status), ip(self._iter)) != 0:
            raise RuntimeError(_ffi.last_error())
        return BatchedResult(self._x, self._status, self._iter)

    def close(self):
        if getattr(self, "_handle", None):
            _ffi.lib().hpipm_ocp_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()
