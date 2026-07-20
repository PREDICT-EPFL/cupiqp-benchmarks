"""Persistent worker process for the multiprocess PIQP batched solver.

This module itself imports only PIQP / NumPy / threadpoolctl, and 'spawn' (not
'fork') is used so the parent's CUDA context is never duplicated into a worker.
Note this does NOT make worker startup cheap: 'spawn' re-imports the parent's
main benchmark module in each child, so cupy / torch / jax are still loaded at
worker startup (this cost lands in setup, not in the timed solve).

One worker owns one fixed contiguous chunk of the batch and one
``piqp.SparseSolver``. Over a duplex pipe the parent sends "solve" (the worker
solves its whole chunk and sends back the result dict) or "shutdown" (exit).
Any exception is sent back as ("error", traceback) and the worker exits, so the
benchmark fails fast with a usable traceback instead of recording a bad result.
"""
import traceback

import numpy as np
from threadpoolctl import threadpool_limits


def _chunk_field_layout(prob0):
    """Which dual/slack blocks are present, and their widths, from problem 0."""
    n = prob0["c"].shape[0]
    has_eq = prob0["A"] is not None
    has_gu = prob0["G"] is not None and prob0["h_u"] is not None
    has_gl = prob0["G"] is not None and prob0["h_l"] is not None
    has_xu = prob0["x_u"] is not None
    has_xl = prob0["x_l"] is not None
    m = prob0["G"].shape[0] if prob0["G"] is not None else 0
    p = prob0["A"].shape[0] if has_eq else 0
    return dict(n=n, m=m, p=p, has_eq=has_eq, has_gu=has_gu, has_gl=has_gl,
                has_xu=has_xu, has_xl=has_xl)


def _solve_chunk(solver, probs):
    """Solve every problem in ``probs`` and stack the primal, status, iters and
    present dual/slack blocks into a dict of arrays (one row per problem)."""
    k = len(probs)
    lay = _chunk_field_layout(probs[0])
    n, m, p = lay["n"], lay["m"], lay["p"]

    out = dict(x=np.zeros((k, n)),
               status=np.zeros(k, dtype=np.int64),
               iters=np.zeros(k, dtype=np.int64))
    if lay["has_eq"]:
        out["y"] = np.zeros((k, p))
    if lay["has_gu"]:
        out["z_u"] = np.zeros((k, m)); out["s_u"] = np.zeros((k, m))
    if lay["has_gl"]:
        out["z_l"] = np.zeros((k, m)); out["s_l"] = np.zeros((k, m))
    if lay["has_xu"]:
        out["z_xu"] = np.zeros((k, n)); out["s_xu"] = np.zeros((k, n))
    if lay["has_xl"]:
        out["z_xl"] = np.zeros((k, n)); out["s_xl"] = np.zeros((k, n))

    for j, prob in enumerate(probs):
        solver.update(P=prob["P"], c=prob["c"], A=prob["A"], b=prob["b"],
                      G=prob["G"], h_l=prob["h_l"], h_u=prob["h_u"],
                      x_l=prob["x_l"], x_u=prob["x_u"])
        solver.solve()
        r = solver.result
        out["x"][j] = np.asarray(r.x, dtype=np.float64).reshape(n)
        out["status"][j] = int(r.info.status)
        out["iters"][j] = int(r.info.iter)
        if lay["has_eq"]:
            out["y"][j] = r.y
        if lay["has_gu"]:
            out["z_u"][j] = r.z_u; out["s_u"][j] = r.s_u
        if lay["has_gl"]:
            out["z_l"][j] = r.z_l; out["s_l"][j] = r.s_l
        if lay["has_xu"]:
            out["z_xu"][j] = r.z_bu; out["s_xu"][j] = r.s_bu
        if lay["has_xl"]:
            out["z_xl"][j] = r.z_bl; out["s_xl"][j] = r.s_bl
    return out


def piqp_worker(conn, chunk_problems, settings):
    """Entry point: build one solver for this chunk, then serve solve requests.

    ``settings["solver_kind"]`` selects PIQP's sparse or dense backend; the
    per-problem matrices in ``chunk_problems`` must match (scipy CSC for
    "sparse", dense ndarrays for "dense").
    """
    try:
        import piqp
        Solver = piqp.DenseSolver if settings["solver_kind"] == "dense" \
            else piqp.SparseSolver
        with threadpool_limits(limits=1):
            solver = Solver()
            solver.settings.verbose = False
            solver.settings.eps_abs = settings["eps_abs"]
            if "eps_rel" in settings:
                solver.settings.eps_rel = settings["eps_rel"]
            solver.settings.max_iter = settings["max_iter"]
            p0 = chunk_problems[0]
            solver.setup(P=p0["P"], c=p0["c"], A=p0["A"], b=p0["b"],
                         G=p0["G"], h_l=p0["h_l"], h_u=p0["h_u"],
                         x_l=p0["x_l"], x_u=p0["x_u"])
        conn.send(("ready", None))
        while True:
            cmd = conn.recv()
            if cmd == "shutdown":
                return
            with threadpool_limits(limits=1):
                conn.send(("ok", _solve_chunk(solver, chunk_problems)))
    except Exception:
        conn.send(("error", traceback.format_exc()))
