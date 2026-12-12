"""ctypes bindings of the C interface in cpp/include/piqp_batched.h."""

import ctypes
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_LIB = os.path.join(_HERE, "cpp", "build", "libpiqp_batched.so")

_dp = ctypes.c_void_p        # data of the solver's scalar type (double or float)
_ip = ctypes.POINTER(ctypes.c_int)


class Settings(ctypes.Structure):
    _fields_ = [("eps_abs", ctypes.c_double), ("eps_rel", ctypes.c_double),
                ("eps_duality_gap_abs", ctypes.c_double), ("eps_duality_gap_rel", ctypes.c_double),
                ("max_iter", ctypes.c_int), ("dtype", ctypes.c_int), ("dynamic_schedule", ctypes.c_int),
                ("dynamic_chunk", ctypes.c_int)]


class DenseBatch(ctypes.Structure):
    _fields_ = [("B", ctypes.c_int), ("n", ctypes.c_int), ("p", ctypes.c_int), ("m", ctypes.c_int),
                ("P", _dp), ("c", _dp), ("A", _dp), ("b", _dp), ("G", _dp), ("h_l", _dp),
                ("h_u", _dp), ("x_l", _dp), ("x_u", _dp)]


class SparseBatch(ctypes.Structure):
    _fields_ = [("B", ctypes.c_int), ("n", ctypes.c_int), ("p", ctypes.c_int), ("m", ctypes.c_int),
                ("P_indptr", _ip), ("P_indices", _ip), ("P_nnz", ctypes.c_int), ("P_values", _dp),
                ("A_indptr", _ip), ("A_indices", _ip), ("A_nnz", ctypes.c_int), ("A_values", _dp),
                ("G_indptr", _ip), ("G_indices", _ip), ("G_nnz", ctypes.c_int), ("G_values", _dp),
                ("c", _dp), ("b", _dp), ("h_l", _dp), ("h_u", _dp), ("x_l", _dp), ("x_u", _dp)]


def _load():
    path = os.environ.get("PIQP_BATCHED_LIB", _DEFAULT_LIB)
    if not os.path.exists(path):
        raise ImportError(
            f"{path} not found. Build the C++ library first:\n"
            f"    cmake -S {os.path.join(_HERE, 'cpp')} -B {os.path.join(_HERE, 'cpp', 'build')} -G Ninja\n"
            f"    cmake --build {os.path.join(_HERE, 'cpp', 'build')}\n"
            "or set PIQP_BATCHED_LIB to the path of libpiqp_batched.so.")
    lib = ctypes.CDLL(path)
    lib.piqp_batched_last_error.restype = ctypes.c_char_p
    lib.piqp_batched_version.restype = ctypes.c_char_p
    lib.piqp_batched_max_threads.restype = ctypes.c_int
    for kind, batch in (("dense", DenseBatch), ("sparse", SparseBatch)):
        create = getattr(lib, f"piqp_{kind}_create")
        create.restype = ctypes.c_void_p
        create.argtypes = [ctypes.POINTER(Settings), ctypes.c_int, _ip]
        setup = getattr(lib, f"piqp_{kind}_setup")
        setup.restype = ctypes.c_int
        setup.argtypes = [ctypes.c_void_p, ctypes.POINTER(batch)]
        solve = getattr(lib, f"piqp_{kind}_solve")
        solve.restype = ctypes.c_int
        solve.argtypes = [ctypes.c_void_p, ctypes.POINTER(batch), ctypes.c_void_p, _ip, _ip]
        destroy = getattr(lib, f"piqp_{kind}_destroy")
        destroy.restype = None
        destroy.argtypes = [ctypes.c_void_p]
    return lib


_lib = None


def lib():
    """The loaded shared library (loaded on first use)."""
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib


def last_error() -> str:
    return lib().piqp_batched_last_error().decode()


def ptr(array, ctype=None):
    """Address of the data of a contiguous numpy array (None for no array).

    Without ``ctype`` the address is returned as an integer, to be stored in a
    ``void *`` field; with ``ctype`` (``ctypes.c_int``) a typed pointer.
    """
    if array is None:
        return None
    if ctype is None:
        return array.ctypes.data
    return array.ctypes.data_as(ctypes.POINTER(ctype))
