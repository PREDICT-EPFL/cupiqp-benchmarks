"""Tests of the batched OpenMP PIQP against the piqp Python package (per-problem loop).

    python -m pytest solver_interface/cpu_solvers/piqp_batched/test_piqp_batched.py
"""
import os
import sys

import numpy as np
import piqp
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "ik"))

from solver_interface.cpu_solvers.piqp_batched import DenseBatchedSolver, SparseBatchedSolver, csr_from_dense, SOLVED

EPS = dict(eps_abs=1e-9, eps_rel=1e-9)


def make_qp(B=40, n=12, p=3, m=7, seed=0):
    """Random strictly convex QPs with every block type; some bounds are infinite
    (the same coordinates in every problem)."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((B, n, n))
    P = M @ M.transpose(0, 2, 1) / n + np.eye(n)
    x0 = rng.standard_normal((B, n))
    A = rng.standard_normal((B, p, n))
    G = rng.standard_normal((B, m, n))
    g0 = np.einsum("bmn,bn->bm", G, x0)
    h_u = g0 + rng.uniform(0.5, 1.5, (B, m))
    h_l = g0 - rng.uniform(0.5, 1.5, (B, m))
    h_l[:, 2] = -np.inf                                  # one-sided row
    x_l = x0 - rng.uniform(1.0, 2.0, (B, n))
    x_u = x0 + rng.uniform(1.0, 2.0, (B, n))
    x_l[:, :3] = -np.inf
    x_u[:, 5:8] = np.inf
    return dict(P=P, c=3 * rng.standard_normal((B, n)), A=A, b=np.einsum("bpn,bn->bp", A, x0),
                G=G, h_l=h_l, h_u=h_u, x_l=x_l, x_u=x_u)


def reference(data, dense=True):
    """Solve each problem with the piqp Python package; return x, status, iter."""
    B = data["P"].shape[0]
    solver = piqp.DenseSolver() if dense else piqp.SparseSolver()
    s = solver.settings
    s.verbose = False
    s.eps_abs, s.eps_rel = EPS["eps_abs"], EPS["eps_rel"]
    s.eps_duality_gap_abs, s.eps_duality_gap_rel = EPS["eps_abs"], EPS["eps_rel"]
    xs, st, it = [], [], []
    for i in range(B):
        prob = {k: (None if v is None else np.ascontiguousarray(v[i])) for k, v in data.items()}
        if not dense:
            import scipy.sparse as sp
            for k in ("P", "A", "G"):
                if prob[k] is not None:
                    prob[k] = sp.csc_matrix(prob[k])
        solver.setup(**prob) if i == 0 else solver.update(**prob)
        solver.solve()
        r = solver.result
        xs.append(np.array(r.x, copy=True)); st.append(int(r.info.status)); it.append(int(r.info.iter))
    return np.array(xs), np.array(st), np.array(it)


def sparse_args(data):
    P = csr_from_dense(data["P"], upper=True)
    A = csr_from_dense(data["A"]) if data.get("A") is not None else None
    G = csr_from_dense(data["G"]) if data.get("G") is not None else None
    return P, A, G


def dense_solver(data, **kw):
    s = DenseBatchedSolver(**EPS, **kw)
    s.setup(**data)
    return s


def sparse_solver(data, **kw):
    P, A, G = sparse_args(data)
    s = SparseBatchedSolver(**EPS, **kw)
    s.setup(P, data["c"], A=A, b=data.get("b"), G=G, h_l=data.get("h_l"), h_u=data.get("h_u"),
            x_l=data.get("x_l"), x_u=data.get("x_u"))
    return s


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_matches_python_piqp_all_blocks(backend):
    data = make_qp()
    x_ref, st_ref, it_ref = reference(data, dense=backend == "dense")
    assert (st_ref == SOLVED).all()
    with (dense_solver if backend == "dense" else sparse_solver)(data, num_threads=4) as s:
        r = s.solve()
        assert r.n_solved == data["P"].shape[0]
        np.testing.assert_allclose(r.x, x_ref, atol=1e-7, rtol=1e-7)
        assert abs(r.iter - it_ref).max() <= 1


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_blocks_can_be_absent(backend):
    data = make_qp()
    for drop in (("A", "b"), ("G", "h_l", "h_u"), ("x_l", "x_u"), ("h_l",)):
        d = {k: (None if k in drop else v) for k, v in data.items()}
        x_ref, st_ref, _ = reference(d, dense=backend == "dense")
        with (dense_solver if backend == "dense" else sparse_solver)(d, num_threads=3) as s:
            r = s.solve()
            assert r.n_solved == len(st_ref) == (st_ref == SOLVED).sum()
            np.testing.assert_allclose(r.x, x_ref, atol=1e-7, rtol=1e-7)


def test_dense_equals_sparse():
    data = make_qp(B=64)
    with dense_solver(data, num_threads=4) as d, sparse_solver(data, num_threads=4) as s:
        np.testing.assert_allclose(d.solve().x, s.solve().x, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_thread_count_pinning_and_schedule_do_not_change_the_solution(backend):
    data = make_qp(B=100)
    make = dense_solver if backend == "dense" else sparse_solver
    with make(data, num_threads=1) as s:
        x1 = s.solve().x.copy()
    ncpu = os.cpu_count()
    for kw in (dict(num_threads=7), dict(cpus=[ncpu - 1, ncpu - 2, ncpu - 3]),
               dict(num_threads=5, dynamic_schedule=True, dynamic_chunk=3)):
        with make(data, **kw) as s:
            np.testing.assert_allclose(s.solve().x, x1, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_update_and_repeated_solves(backend):
    data = make_qp()
    make = dense_solver if backend == "dense" else sparse_solver
    with make(data, num_threads=4) as s:
        first = s.solve().x.copy()
        np.testing.assert_allclose(s.solve().x, first, atol=1e-8, rtol=1e-8)   # no state leaks across solves
        new = dict(data, c=data["c"] * 0.5 + 1.0, x_u=data["x_u"] + 0.25)
        s.update(c=new["c"], x_u=new["x_u"])
        x_new = s.solve().x.copy()
    x_ref, _, _ = reference(new, dense=backend == "dense")
    np.testing.assert_allclose(x_new, x_ref, atol=1e-7, rtol=1e-7)
    assert np.abs(x_new - first).max() > 1e-3


def test_sparse_update_of_matrix_values():
    data = make_qp()
    P, A, G = sparse_args(data)
    with sparse_solver(data, num_threads=4) as s:
        scale = 1.5
        s.update(P=P[2] * scale)
        x = s.solve().x.copy()
    x_ref, _, _ = reference(dict(data, P=data["P"] * scale), dense=False)
    np.testing.assert_allclose(x, x_ref, atol=1e-7, rtol=1e-7)


def test_input_errors():
    data = make_qp()
    with pytest.raises(ValueError):
        DenseBatchedSolver().setup(data["P"], data["c"][:, :-1])        # wrong shape
    with pytest.raises(ValueError):
        DenseBatchedSolver().setup(data["P"] + np.triu(np.ones((12, 12)), 1), data["c"])  # not symmetric
    with pytest.raises(ValueError):
        DenseBatchedSolver().setup(data["P"], data["c"], A=data["A"])   # A without b
    s = DenseBatchedSolver(num_threads=2)
    with pytest.raises(RuntimeError):
        s.solve()                                                       # before setup
    s.close(); s.close()


@pytest.mark.parametrize("robot", ["ur5", "dual_arms", "stretch"])
def test_ik_problems_match_python_piqp(robot):
    from ik_data import load_ik_qps, PAPER_TOL
    qp, _ = load_ik_qps(robot, "bounds", 300)
    data = dict(P=qp.P, c=qp.c, x_l=qp.x_l, x_u=qp.x_u)
    x_ref, st_ref, it_ref = reference(data)
    for make in (dense_solver, sparse_solver):
        with make(data, num_threads=8) as s:
            r = s.solve()
            assert (r.status == st_ref).all()
            np.testing.assert_allclose(r.x, x_ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_calling_thread_affinity_is_restored(backend):
    """The calling thread is pinned only while a pinned solver runs."""
    before = os.sched_getaffinity(0)
    cpus = sorted(before)[-3:]
    data = make_qp(B=30)
    make = dense_solver if backend == "dense" else sparse_solver
    with make(data, cpus=cpus) as s:
        assert os.sched_getaffinity(0) == before
        s.solve()
        assert os.sched_getaffinity(0) == before


def test_float32_matches_float64_to_single_precision():
    """Single precision (dense backend): all problems solve, to single-precision accuracy."""
    data = make_qp(B=60)
    kw = dict(eps_abs=1e-5, eps_rel=1e-5)
    with DenseBatchedSolver(num_threads=4, **kw) as s64, DenseBatchedSolver(num_threads=4, dtype="float32", **kw) as s32:
        s64.setup(**data)
        s32.setup(**data)
        r64, r32 = s64.solve(), s32.solve()
        assert r32.x.dtype == np.float32 and r64.x.dtype == np.float64
        assert r32.n_solved == r64.n_solved == 60
        np.testing.assert_allclose(r32.x, r64.x, atol=3e-2, rtol=3e-2)   # single-precision accuracy
