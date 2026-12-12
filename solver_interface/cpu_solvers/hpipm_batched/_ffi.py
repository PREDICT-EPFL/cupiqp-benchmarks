"""ctypes bindings of the C interface in cpp/include/hpipm_batched.h."""

import ctypes
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_LIB = os.path.join(_HERE, "cpp", "build", "libhpipm_batched.so")

_dp = ctypes.c_void_p
_ip = ctypes.POINTER(ctypes.c_int)

FIELDS = ("A", "Bm", "b", "Q", "R", "q", "r", "D", "lg", "ug", "lbu", "ubu")
OPTIONAL_FIELDS = ("S", "C")             # appended at the end of the C struct


class Settings(ctypes.Structure):
    _fields_ = [("tol_stat", ctypes.c_double), ("tol_eq", ctypes.c_double), ("tol_ineq", ctypes.c_double),
                ("tol_comp", ctypes.c_double), ("iter_max", ctypes.c_int), ("mode", ctypes.c_int),
                ("dynamic_schedule", ctypes.c_int), ("dynamic_chunk", ctypes.c_int)]


class Problem(ctypes.Structure):
    _fields_ = ([("B", ctypes.c_int), ("N", ctypes.c_int), ("nx", ctypes.c_int), ("nu", ctypes.c_int), ("ng", ctypes.c_int),
                 ("x0", _dp)] + [(f, _dp) for f in FIELDS] + [(f + "_batched", ctypes.c_int) for f in FIELDS]
                + [("lbx", _dp), ("ubx", _dp), ("lbx_batched", ctypes.c_int), ("ubx_batched", ctypes.c_int), ("nbx", ctypes.c_int), ("idxbx", _ip)]
                + [("S", _dp), ("C", _dp), ("S_batched", ctypes.c_int), ("C_batched", ctypes.c_int)]
                + [("lbu_mask", _dp), ("ubu_mask", _dp), ("lg_mask", _dp), ("ug_mask", _dp)])


def _load():
    path = os.environ.get("HPIPM_BATCHED_LIB", _DEFAULT_LIB)
    if not os.path.exists(path):
        raise ImportError(
            f"{path} not found. Build the C++ library first:\n"
            f"    cmake -S {os.path.join(_HERE, 'cpp')} -B {os.path.join(_HERE, 'cpp', 'build')} -G Ninja\n"
            f"    cmake --build {os.path.join(_HERE, 'cpp', 'build')}\n"
            "or set HPIPM_BATCHED_LIB to the path of libhpipm_batched.so.")
    lib = ctypes.CDLL(path)
    lib.hpipm_batched_last_error.restype = ctypes.c_char_p
    lib.hpipm_batched_version.restype = ctypes.c_char_p
    lib.hpipm_batched_max_threads.restype = ctypes.c_int
    lib.hpipm_ocp_create.restype = ctypes.c_void_p
    lib.hpipm_ocp_create.argtypes = [ctypes.POINTER(Settings), ctypes.c_int, _ip]
    lib.hpipm_ocp_setup.restype = ctypes.c_int
    lib.hpipm_ocp_setup.argtypes = [ctypes.c_void_p, ctypes.POINTER(Problem)]
    lib.hpipm_ocp_solve.restype = ctypes.c_int
    lib.hpipm_ocp_solve.argtypes = [ctypes.c_void_p, ctypes.POINTER(Problem), _dp, _ip, _ip]
    lib.hpipm_ocp_destroy.restype = None
    lib.hpipm_ocp_destroy.argtypes = [ctypes.c_void_p]
    return lib


_lib = None


def lib():
    """The loaded shared library (loaded on first use)."""
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib


def last_error() -> str:
    return lib().hpipm_batched_last_error().decode()
