"""Condensed versus uncondensed prediction and objective, and batch broadcasting of the shared matrices."""
import torch

from tests.common import make_problem


def test_condensed_prediction_equals_the_uncondensed_rollout():
    cfg, A, Bm, mpc, x0, window, w = make_problem()
    gen = torch.Generator(device="cuda"); gen.manual_seed(1)
    U = 0.3 * torch.randn(x0.shape[0], mpc.N, 4, device="cuda", dtype=torch.float64, generator=gen)
    x, traj = x0.clone(), []
    for k in range(mpc.N):
        x = x @ A.T + U[:, k] @ Bm.T
        traj.append(x)
    torch.testing.assert_close(mpc.predict(x0, U), torch.stack(traj, dim=1), rtol=1e-11, atol=1e-12)


def test_condensed_objective_equals_the_stagewise_cost():
    cfg, A, Bm, mpc, x0, window, w = make_problem()
    gen = torch.Generator(device="cuda"); gen.manual_seed(2)
    z = 0.2 * torch.randn(x0.shape[0], mpc.nz, device="cuda", dtype=torch.float64, generator=gen)
    U, s = mpc.split(z)
    X = mpc.predict(x0, U)
    Qd = mpc.state_weights(w)
    cost = torch.zeros(x0.shape[0], device="cuda", dtype=torch.float64)
    for k in range(mpc.N):
        scale = cfg.mpc.terminal_scale if k == mpc.N - 1 else 1.0
        e = X[:, k] - window[:, k]
        cost = cost + 0.5 * scale * (e ** 2 * Qd).sum(1) + 0.5 * (U[:, k] ** 2).sum(1)
    cost = cost + cfg.constraints.rho1 * s.sum((1, 2)) + 0.5 * cfg.constraints.rho2 * (s ** 2).sum((1, 2))
    torch.testing.assert_close(mpc.objective(w, x0, window, z), cost, rtol=1e-11, atol=1e-11)


def test_dimensions_and_sharing():
    cfg, A, Bm, mpc, x0, window, w = make_problem(name="paper", B=3)
    P, q, G, h = mpc.qp_data(w, x0, window)
    assert mpc.nz == 140 and P.shape == (140, 140) and G.shape == (mpc.m, 140) and q.shape == (3, 140) and h.shape == (3, mpc.m)
    assert torch.allclose(P, P.T) and torch.linalg.eigvalsh(P).min() > 0
    # G does not depend on the batch or the weights; h depends on the state, P on the weights
    P2, q2, G2, h2 = mpc.qp_data(2 * w, x0, window)
    assert torch.equal(G, G2) and not torch.allclose(P, P2) and torch.allclose(h, h2)
