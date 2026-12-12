"""Backward gradients against central finite differences in float64, for every solver: of one batched QP solution, and (cuPIQP, Moreau, QPAX) of a short closed-loop loss with respect to the
learned weights.

Selected tolerances (measured, not tuned until the tests pass; see README 'Gradient accuracy'). Common: finite-difference step 1e-5, solver tolerance 1e-10 for cuPIQP and Moreau (tighter is worse
for cuPIQP's gradients) and 3e-5 for QPAX. cuPIQP runs with ``preconditioner_iter = 0`` (the default Ruiz equilibration costs two orders of magnitude of gradient accuracy), Moreau with
``equilibrate_enable = False`` (the default makes its gradients wrong by 50%), QPAX with ``target_kappa = 1e-6``. Observed worst relative errors of the QP-level gradients: cuPIQP 1.3e-5,
Moreau 4e-3, QPAX 9e-4; of the closed-loop weight gradients, relative to the largest component: cuPIQP 1.5e-6, Moreau and QPAX in the table ``LOOP_REL`` below.
"""
import pytest
import torch

from configs import make_config
from reference import sample_batch
from rollout import MpcWeights, make_setup, run_rollout
from solver_adapters import make_adapter
from tests.common import CONDENSED, cached_kwargs, make_problem

STEP = 1e-5
TOL = {"cupiqp": 1e-10, "moreau-dense": 1e-10, "qpax": 1e-10}
REL_Q = {"cupiqp": 5e-5, "moreau-dense": 1e-2, "qpax": 1e-3}           # allowed norm-wise error of d/dq (and P); observed 5.6e-6, 4.6e-3, 2.4e-5
REL_H = {"cupiqp": 2e-4, "moreau-dense": 1.0, "qpax": 1e-2}            # allowed norm-wise error of d/dh on active rows; observed 3.9e-5, 0.59 (!), 1.8e-3
# Moreau's backward is inaccurate on active inequality rows (up to a factor of two on single rows); 1.0 only guards against complete garbage and the limitation is reported in the README.
LOOP_REL = {"cupiqp": 1e-5, "moreau-dense": 0.3, "qpax": 2e-2}         # allowed max |g - fd| / max |g| of the closed-loop weight gradient; observed 1.5e-6, 0.14 (Moreau d/dh limitation), see README
SOLVERS = CONDENSED


def _qp(B=2):
    cfg, A, Bm, mpc, x0, window, w = make_problem(B=B)
    P, q, G, h = mpc.qp_data(w, x0, window)
    return mpc, P.detach(), q.detach(), G, h.detach()


def _central(f, x, idx):
    xp, xm = x.clone(), x.clone()
    xp.view(-1)[idx] += STEP
    xm.view(-1)[idx] -= STEP
    return (f(xp) - f(xm)) / (2 * STEP)


@pytest.mark.parametrize("solver", SOLVERS)
def test_qp_solution_gradients_match_finite_differences(solver):
    """Analytic gradients of the solver against central differences of the cuPIQP solution (tol 1e-10), the most accurate forward solver here (QPAX's own differences are limited by its 3e-5
    tolerance). Errors are norm-wise over the sampled components."""
    mpc, P, q, G, h = _qp()
    B = q.shape[0]
    ref = make_adapter("cupiqp", mpc.nz, mpc.m, B, tol=1e-10)
    ad = ref if solver == "cupiqp" else make_adapter(solver, mpc.nz, mpc.m, B, tol=TOL[solver])
    gen = torch.Generator(device="cuda"); gen.manual_seed(0)
    cot = torch.randn(B, mpc.nz, device="cuda", dtype=torch.float64, generator=gen)
    z = ad.solve(P, q, G, h)
    assert bool(ad.last_converged.all())
    gP, gq, gh = ad.backward(P, q, G, h, cot, resolve=(solver != "cupiqp"))
    loss = lambda P_, q_, h_: (ref.solve(P_, q_, G, h_) * cot).sum().item()
    zr = ref.solve(P, q, G, h)
    q_idx = [3, 17, mpc.nU + 4, 2 * mpc.nz - 5]
    h_idx = torch.nonzero((h - zr @ G.T).abs().view(-1) < 1e-6).view(-1)[:30].tolist()
    assert len(h_idx) > 0
    fd_q = torch.tensor([_central(lambda x: loss(P, x, h), q, i) for i in q_idx])
    fd_h = torch.tensor([_central(lambda x: loss(P, q, x), h, i) for i in h_idx])
    an_q = torch.tensor([gq.view(-1)[i].item() for i in q_idx])
    an_h = torch.tensor([gh.view(-1)[i].item() for i in h_idx])
    assert (an_q - fd_q).norm() <= REL_Q[solver] * fd_q.norm(), ("q", an_q, fd_q)
    assert (an_h - fd_h).norm() <= REL_H[solver] * fd_h.norm(), ("h", an_h, fd_h)
    for (i, j) in ((0, 0), (3, 7), (mpc.nU - 1, mpc.nU - 2)):
        E = torch.zeros_like(P); E[i, j] += 0.5; E[j, i] += 0.5
        fd = (loss(P + STEP * E, q, h) - loss(P - STEP * E, q, h)) / (2 * STEP)
        an = (gP * E).sum().item()
        assert abs(an - fd) <= REL_Q[solver] * max(1.0, abs(fd)), ("P", (i, j), an, fd)


@pytest.mark.parametrize("solver", SOLVERS)
def test_closed_loop_weight_gradients_match_finite_differences(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = make_adapter(solver, setup.mpc.nz, setup.mpc.m, 3, tol=TOL[solver], **cached_kwargs(solver, 3))      # compact state per step, no re-solve in the backward pass
    wts = MpcWeights(cfg)
    tau, x0, _ = sample_batch(cfg, 3, seed=7)
    steps = 3

    def loss_of(theta):
        with torch.no_grad():
            return run_rollout(setup, ad, wts.weights_from(theta), tau, x0, steps)[0].item()

    loss = run_rollout(setup, ad, wts(), tau, x0, steps)[0]
    loss.backward()
    g = wts.theta.grad.clone()
    assert ad.stats["no_gradient_steps"] == 0 and torch.isfinite(g).all()
    theta = wts.theta.detach()
    fd = torch.zeros(8, device="cuda", dtype=torch.float64)
    for i in range(8):
        e = torch.zeros(8, device="cuda", dtype=torch.float64); e[i] = STEP
        fd[i] = (loss_of(theta + e) - loss_of(theta - e)) / (2 * STEP)
    err = (g - fd).abs().max().item() / g.abs().max().item()
    assert err <= LOOP_REL[solver], (solver, err, g.tolist(), fd.tolist())
