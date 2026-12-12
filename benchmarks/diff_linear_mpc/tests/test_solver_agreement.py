"""Forward agreement of the adapters with a trusted CPU solver and with each other, equality of the QP data every solver receives, hard motor limits and slack signs in the solutions, and batch
broadcasting of the shared matrices.

Selected tolerances (measured; the solver tolerance is 1e-10 for cuPIQP and Moreau, and 3e-5 for QPAX, the tightest its own convergence test can meet on these QPs, see ``qpax_adapter``):
max |z - Clarabel| observed 3e-9 (cuPIQP), 2e-10 (Moreau), 9e-5 (QPAX); allowed 1e-7, 1e-7 and 5e-4.
"""
import numpy as np
import pytest
import torch
import warp as wp

from solver_adapters import make_adapter
from tests.common import CONDENSED, make_problem
from tests.reference_qp import solve_reference

TOL = {"cupiqp": 1e-10, "moreau-dense": 1e-10, "qpax": 1e-10}          # requested solver tolerance (QPAX raises it to its own floor)
ALLOWED = {"cupiqp": 1e-7, "moreau-dense": 1e-7, "qpax": 5e-4}          # allowed max |z - reference|
SOLVERS = CONDENSED


def _data(B=4, name="debug", **kw):
    cfg, A, Bm, mpc, x0, window, w = make_problem(name=name, B=B, **kw)
    P, q, G, h = mpc.qp_data(w, x0, window)
    return mpc, P.detach(), q.detach(), G, h.detach()


@pytest.mark.parametrize("solver", SOLVERS)
def test_forward_matches_the_trusted_solver(solver):
    mpc, P, q, G, h = _data()
    ad = make_adapter(solver, mpc.nz, mpc.m, q.shape[0], tol=TOL[solver])
    z = ad.solve(P, q, G, h).cpu().numpy()
    assert bool(ad.last_converged.all()), f"{solver} did not converge"
    for b in range(q.shape[0]):
        ref = solve_reference(P.cpu().numpy(), q[b].cpu().numpy(), G.cpu().numpy(), h[b].cpu().numpy())
        assert np.abs(z[b] - ref).max() <= ALLOWED[solver], (solver, np.abs(z[b] - ref).max())


@pytest.mark.moreau
def test_all_solvers_agree_with_each_other():
    mpc, P, q, G, h = _data()
    zs = {s: make_adapter(s, mpc.nz, mpc.m, q.shape[0], tol=TOL[s]).solve(P, q, G, h) for s in ("cupiqp", "moreau-dense", "qpax")}
    assert (zs["cupiqp"] - zs["moreau-dense"]).abs().max().item() <= 2e-7
    assert (zs["cupiqp"] - zs["qpax"]).abs().max().item() <= 5e-4


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_receives_the_same_qp_data(solver):
    """The arrays the solver is handed equal the condensed QP (and the inputs are not modified)."""
    mpc, P, q, G, h = _data()
    copies = [t.clone() for t in (P, q, G, h)]
    ad = make_adapter(solver, mpc.nz, mpc.m, q.shape[0], tol=TOL[solver])
    ad.solve(P, q, G, h)
    for a, b in zip((P, q, G, h), copies):
        assert torch.equal(a, b)
    if hasattr(ad, "problem_data"):
        for got, want in zip(ad.problem_data(P, q, G, h), (P, q, G, h)):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_hard_motor_limits_and_slack_signs(solver):
    mpc, P, q, G, h = _data(B=3, weights=(3e3, 3e3, 1e3, 1e3, 1e3, 1e2, 1e2, 1e1))
    ad = make_adapter(solver, mpc.nz, mpc.m, 3, tol=TOL[solver])
    z = ad.solve(P, q, G, h)
    U, s = mpc.split(z)
    slack_tol = {"cupiqp": 1e-6, "moreau-dense": 1e-6, "qpax": 1e-3}[solver]
    assert U.max().item() <= mpc.umax + slack_tol and U.min().item() >= -1.0 - slack_tol
    assert s.min().item() >= -slack_tol
    assert ((z @ G.T - h).max().item()) < slack_tol


def test_shared_matrices_equal_explicitly_repeated_ones():
    mpc, P, q, G, h = _data(B=4)
    B = q.shape[0]
    from cupiqp import DenseSolver
    s1, s2 = DenseSolver(dtype=wp.float64), DenseSolver(dtype=wp.float64)
    for s in (s1, s2):
        s.settings.eps_abs = s.settings.eps_rel = s.settings.eps_duality_gap_abs = s.settings.eps_duality_gap_rel = 1e-10
        s.settings.preconditioner_iter = 0
    s1.setup(P=wp.from_torch(P), c=wp.from_torch(q), G=wp.from_torch(G), h_u=wp.from_torch(h))
    s2.setup(P=wp.from_torch(P.expand(B, -1, -1).contiguous()), c=wp.from_torch(q), G=wp.from_torch(G.expand(B, -1, -1).contiguous()), h_u=wp.from_torch(h))
    s1.solve(); s2.solve()
    torch.testing.assert_close(wp.to_torch(s1.result.x), wp.to_torch(s2.result.x), rtol=1e-9, atol=1e-10)
