"""The uncondensed OCP-QP (states and inputs as variables) of ``ocp.py`` and the solvers that use it: cuPIQP-multistage, cuPIQP-sparse and Moreau.

Run as ``pytest tests``.

Selected tolerances (measured, see the constants): the solutions agree with Clarabel and with the condensed dense solver to 1.2e-8 (multistage) and 7e-8 (sparse) at solver tolerance 1e-10; the
closed-loop learned-weight gradient differs from that of the condensed dense solver by 1.7e-6 (multistage) and 1.8e-6 (sparse), both with the compact Torch adjoint (2e-5 and 7e-5 with the library's own
backward), and by 0.26 (Moreau: its gradients with respect to ``P`` (single entries up to
44% off) and to the active ``h`` rows are inaccurate, that with respect to ``b`` (the initial state) is 0.11 off norm-wise, that with respect to ``c`` below 1e-2).
"""
import numpy as np
import pytest
import torch

from configs import make_config
from reference import sample_batch
from rollout import MpcWeights, make_setup, run_rollout
from solver_adapters import build_adapter, qp_layer
from tests.common import UNCONDENSED, cached_kwargs, make_problem
from tests.reference_qp import solve_reference, solve_reference_ocp

F64 = dict(device="cuda", dtype=torch.float64)
TOL = 1e-10
SOLUTION_TOL = {"cupiqp-multistage": 1e-6, "cupiqp-sparse": 1e-6, "moreau": 1e-6}                 # max |z - reference| (observed 1.2e-8, 7e-8)
LOOP_GRAD_REL = {"cupiqp-multistage": 1e-4, "cupiqp-sparse": 1e-4, "moreau": 0.5}                  # |g - g_dense| / |g_dense| of the closed-loop weight gradient (observed 1.7e-6, 1.8e-6, 0.26)
CACHED_REL = 1e-4                                                                                  # two independent runs of the same solves differ by solver noise: observed 6e-6 (multistage), 1.5e-5 (sparse)
FD_REL = {"cupiqp-multistage": 1e-3, "cupiqp-sparse": 1e-3, "moreau": 0.2}                         # norm-wise error of the QP-level gradients c, b (and P) against central differences (observed <= 2e-5 for
                                                                                                  # cuPIQP; Moreau: c below 1e-2, b 0.11 with single entries 19% off)


def _problem(name="debug", B=2, seed=5):
    cfg, A, Bm, mpc, x0, window, w = make_problem(name=name, B=B, seed=seed)
    setup = make_setup(cfg)
    data = tuple(t.detach() for t in setup.ocp.qp_data(w, x0, window))
    return cfg, setup, mpc, x0, window, w, data


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_uncondensed_qp_has_the_solution_of_the_condensed_one():
    """Formulation check without any GPU solver: Clarabel on both QPs (the first input, the slacks and all inputs agree)."""
    cfg, setup, mpc, x0, window, w, data = _problem(B=2)
    P, q, G, h = (t.detach().cpu().numpy() for t in mpc.qp_data(w, x0, window))
    for b in range(2):
        zc = solve_reference(P, q[b], G, h[b])
        zo = solve_reference_ocp(setup.ocp, data[0], data[1][b], data[2][b], data[3][b])
        z_cond = setup.ocp.to_condensed(torch.tensor(zo, **F64)[None]).cpu().numpy()[0]
        assert np.abs(z_cond - zc).max() <= 1e-6, np.abs(z_cond - zc).max()
        x_pred = mpc.predict(x0[b:b + 1], torch.tensor(zc[:mpc.nU], **F64).reshape(1, mpc.N, 4))[0].cpu().numpy()
        assert np.abs(zo[1:, :12] - x_pred).max() <= 1e-5                                          # the states of the uncondensed solution follow the dynamics


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_solution_matches_clarabel_and_the_condensed_dense_solver(solver):
    cfg, setup, mpc, x0, window, w, data = _problem(B=2)
    ad = build_adapter(solver, setup, 2, tol=TOL)
    z = ad.solve(*data)
    assert z.shape == (2, setup.ocp.S, setup.ocp.d) and bool(ad.last_converged.all())
    for b in range(2):
        ref = solve_reference_ocp(setup.ocp, data[0], data[1][b], data[2][b], data[3][b])
        assert np.abs(z[b].cpu().numpy() - ref).max() <= SOLUTION_TOL[solver], np.abs(z[b].cpu().numpy() - ref).max()
    P, q, G, h = (t.detach() for t in mpc.qp_data(w, x0, window))
    zd = build_adapter("cupiqp", setup, 2, tol=TOL).solve(P, q, G, h)
    assert (setup.ocp.to_condensed(z) - zd).abs().max().item() <= SOLUTION_TOL[solver]


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_solver_receives_the_data_it_should(solver):
    """The data tuple is not modified by the adapter and the first input is the one of the plan."""
    cfg, setup, mpc, x0, window, w, data = _problem(B=2)
    copies = [t.clone() for t in data]
    ad = build_adapter(solver, setup, 2, tol=TOL)
    z = ad.solve(*data)
    for a, b in zip(data, copies):
        assert torch.equal(a, b)
    assert torch.equal(setup.ocp.first_input(z), z[:, 0, 12:16])
    torch.testing.assert_close(z[:, 0, :12], x0, rtol=0, atol=1e-7)                                  # x_0 = x0
    assert z[:, 1:, 16:].min().item() >= -1e-7 and z[:, :, 12:16].max().item() <= setup.ocp.umax + 1e-7 and z[:, :, 12:16].min().item() >= -1.0 - 1e-7


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _central(f, t, idx, step=1e-6):
    e = torch.zeros_like(t)
    e[idx] = step
    return (f(t + e) - f(t - e)) / (2 * step)


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_qp_gradients_match_finite_differences(solver):
    """Gradients with respect to ``c``, ``b`` (the initial state) and the diagonal of ``P`` against central differences of the solver's own forward solution. ``h`` is constant in this
    formulation (it depends on the reference only), its gradient is checked for the cuPIQP backends only: Moreau's is inaccurate on active rows."""
    cfg, setup, mpc, x0, window, w, data = _problem(B=2)
    P, c, b, h = data
    ad = build_adapter(solver, setup, 2, tol=TOL)
    gen = torch.Generator(device="cuda"); gen.manual_seed(0)
    cot = torch.randn(2, setup.ocp.S, setup.ocp.d, generator=gen, **F64)
    ad.solve(*data)
    gP, gc, gb, gh = ad.backward(*data, cot, resolve=True)
    assert gP.shape == P.shape and gc.shape == c.shape and gb.shape == b.shape and gh.shape == h.shape
    loss = lambda P_, c_, b_, h_: (ad.solve(P_, c_, b_, h_) * cot).sum().item()
    rel = FD_REL[solver]
    c_idx = [(0, 3, 1), (0, 5, 4), (1, 7, 13), (1, 9, 2), (0, 2, 12)]
    b_idx = [(0, 0, 0), (0, 0, 6), (1, 0, 8), (1, 0, 2), (0, 1, 3)]
    fd_c = torch.tensor([_central(lambda t: loss(P, t, b, h), c, i) for i in c_idx])
    fd_b = torch.tensor([_central(lambda t: loss(P, c, t, h), b, i) for i in b_idx])
    an_c = torch.tensor([gc[i].item() for i in c_idx])
    an_b = torch.tensor([gb[i].item() for i in b_idx])
    assert (an_c - fd_c).norm() <= rel * fd_c.norm(), (an_c, fd_c)
    assert (an_b - fd_b).norm() <= rel * fd_b.norm(), (an_b, fd_b)
    if solver != "moreau":
        diag = torch.diagonal(gP, dim1=-2, dim2=-1)                                                  # the entries with the largest gradients (the others are padding or tiny: finite differences are noise)
        top = torch.topk(diag.abs().flatten(), 5).indices.tolist()
        p_idx = [(t // setup.ocp.d, t % setup.ocp.d) for t in top]
        fd_P = torch.tensor([_central(lambda t: loss(t, c, b, h), P, (s, i, i), step=1e-5) for s, i in p_idx])
        an_P = torch.tensor([gP[s, i, i].item() for s, i in p_idx])
        assert (an_P - fd_P).norm() <= rel * fd_P.norm(), (an_P, fd_P)
        z = ad.solve(*data)
        soft, _ = setup.ocp.row_slack(z, h)
        act = torch.nonzero(soft[:, 1:] < 1e-6)[:4].tolist()
        assert act, "the test problem needs active soft rows"
        h_idx = [(bb, k + 1, r) for bb, k, r in act]
        fd_h = torch.tensor([_central(lambda t: loss(P, c, b, t), h, i) for i in h_idx])
        an_h = torch.tensor([gh[i].item() for i in h_idx])
        assert (an_h - fd_h).norm() <= 1e-3 * fd_h.norm(), (an_h, fd_h)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
B_ROLL, STEPS_ROLL = 4, 5


def _roll(solver, cfg, setup, backward_kwargs, seed=7, steps=STEPS_ROLL):
    ad = build_adapter(solver, setup, B_ROLL, tol=TOL, **backward_kwargs)
    wts = MpcWeights(cfg)
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=seed)
    loss = run_rollout(setup, ad, wts(), tau, x0, steps)[0]
    loss.backward()
    return loss.item(), wts.theta.grad.clone(), ad


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_closed_loop_loss_and_gradient_match_the_condensed_dense_solver(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    l0, g0, _ = _roll("cupiqp", cfg, setup, {})
    l, g, ad = _roll(solver, cfg, setup, cached_kwargs(solver, STEPS_ROLL))
    assert l == pytest.approx(l0, rel=1e-9)
    assert (g - g0).norm() <= LOOP_GRAD_REL[solver] * g0.norm(), ((g - g0).norm() / g0.norm()).item()
    assert ad.stats["unconverged_problems"] == 0 and ad.stats["no_gradient_steps"] == 0


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_cached_and_recomputed_gradients_agree(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    l1, g1, _ = _roll(solver, cfg, setup, cached_kwargs(solver, STEPS_ROLL))
    l2, g2, _ = _roll(solver, cfg, setup, {})
    assert l1 == pytest.approx(l2, rel=1e-9)
    assert (g1 - g2).norm() <= CACHED_REL * g2.norm(), ((g1 - g2).norm() / g2.norm()).item()           # a stale cached state would show up here


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_repeated_rollouts_reuse_the_slots(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = build_adapter(solver, setup, B_ROLL, tol=TOL, **cached_kwargs(solver, STEPS_ROLL))
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=7)
    gs = []
    for _ in range(2):
        wts = MpcWeights(cfg)
        run_rollout(setup, ad, wts(), tau, x0, STEPS_ROLL)[0].backward()
        gs.append(wts.theta.grad.clone())
    assert (gs[0] - gs[1]).norm() <= CACHED_REL * gs[0].norm(), ((gs[0] - gs[1]).norm() / gs[0].norm()).item()


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_backward_after_a_later_forward_is_reported(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = build_adapter(solver, setup, B_ROLL, tol=TOL, **cached_kwargs(solver, STEPS_ROLL))
    wts = MpcWeights(cfg)
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=7)
    first = run_rollout(setup, ad, wts(), tau, x0, STEPS_ROLL)[0]
    run_rollout(setup, ad, wts(), tau, x0, STEPS_ROLL)
    with pytest.raises(RuntimeError, match="overwritten"):
        first.backward()


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_more_differentiable_solves_than_slots_is_reported(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = build_adapter(solver, setup, B_ROLL, tol=TOL, **cached_kwargs(solver, STEPS_ROLL - 1))
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=7)
    with pytest.raises(RuntimeError, match="more than"):
        run_rollout(setup, ad, MpcWeights(cfg)(), tau, x0, STEPS_ROLL)


@pytest.mark.parametrize("solver", UNCONDENSED)
def test_rollouts_without_gradient_do_not_use_slots(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = build_adapter(solver, setup, B_ROLL, tol=TOL, **cached_kwargs(solver, 1))
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=7)
    with torch.no_grad():
        run_rollout(setup, ad, MpcWeights(cfg)().detach(), tau, x0, 10)


def test_library_adapters_validate_their_modes():
    cfg = make_config("debug")
    setup = make_setup(cfg)
    name = "cupiqp-multistage"
    with pytest.raises(ValueError):
        build_adapter(name, setup, 2, backward_mode="refactorize")                              # needs slots
    build_adapter(name, setup, 2, backward_mode="refactorize", slots=2, ruiz_iterations=10)      # Ruiz scaling is handled by the library's checkpoint backward
    with pytest.raises(ValueError):
        build_adapter(name, setup, 2, backward_mode="full_solver_cache")                         # needs slots
    with pytest.raises(ValueError):
        build_adapter(name, setup, 2, backward_mode="stored")
    ad = build_adapter(name, setup, 2, backward_mode="refactorize", slots=3)
    assert ad.solver_instances == 0
