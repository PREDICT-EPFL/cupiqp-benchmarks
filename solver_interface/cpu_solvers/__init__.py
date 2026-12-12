"""Batched CPU baselines: PIQP (``piqp_batched``) and HPIPM (``hpipm_batched``).

Each is a C++ shared library that keeps one persistent solver per OpenMP thread
and solves a whole batch in one parallel loop, called through ctypes. Build the
libraries first (see the ``cpp/CMakeLists.txt`` of each package).
"""
