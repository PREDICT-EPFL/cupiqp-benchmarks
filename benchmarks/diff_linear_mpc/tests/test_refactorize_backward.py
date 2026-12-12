"""cuPIQP ``backward_mode='refactorize'`` (final primal-dual point and final regularization stored, the regularized reduced KKT matrix rebuilt and factorized in Torch in the backward pass) and the
cached-state backward modes of Moreau and QPAX, against the immediate cuPIQP backward, the re-solving backward and central finite differences.

Selected tolerances (measured, see the constants): small QP with the default regularization (final rho = delta = 1e-10): errors against the immediate ``DenseSolver.backward()`` of gq, gh, gP
1.7e-8, 1.2e-7, 1.3e-8 and against central differences 1.4e-8, 1.3e-7, 1.1e-8; with forced regularization 1e-4 the errors against the immediate backward are 3e-9 while the unregularized
reconstruction is off by 4.5e-5 to 6.6e-5.
"""
import pytest
import torch

from configs import make_config
from reference import sample_batch
from rollout import MpcWeights, make_setup, run_rollout
from solver_adapters import make_adapter, qp_layer
from solver_adapters.cupiqp_adapter import CupiqpAdapter
from tests.common import CONDENSED, cached_kwargs
from utils import PeakMemory

F64 = dict(device="cuda", dtype=torch.float64)
SMALL_TOL = 1e-6                 # allowed norm of the error of gq, gh, gP of the small QP against the immediate backward and central differences (observed <= 1.3e-7)
FORCED = dict(reg_lower_limit=1e-4, reg_finetune_lower_limit=1e-4)         # public solver settings: the final rho and delta of a converged solve are then 1e-4
BATCH_TOL = 1e-6                 # batched solve vs the same QP solved alone (different final iterates at the 1e-10 level, amplified by the ill-conditioned reduced matrix; observed <= 4e-8)
SEQ_RTOL = 1e-5                  # ten chained solves, gradient of the shared P against the re-solving reference (observed < 1e-5)
GRAD_REL = 1e-4                  # closed-loop learned-weight gradient against the re-solving backward: observed 2.1e-5 (debug rollout) and 1.4e-5 (40 steps of 64 development QPs)
UPDATE_ABS = 1e-5                # weights after one Adam step (lr 0.05); observed <= 1.7e-7


def small_qp(B=2, n=4, m=6, seed=0):
    g = torch.Generator(device="cuda"); g.manual_seed(seed)
    M = torch.randn(n, n, generator=g, **F64)
    P = M @ M.T + 0.5 * torch.eye(n, **F64)
    G = torch.randn(m, n, generator=g, **F64)
    q = torch.randn(B, n, generator=g, **F64)
    zu = -torch.linalg.solve(P, q.T).T
    h = zu @ G.T + torch.tensor([-0.3, -0.2, 1.0, 1.0, 1.0, 1.0], **F64)[:m] + 0.05 * torch.rand(B, m, generator=g, **F64)      # rows 0 and 1 cut the unconstrained minimizer: active
    return P, q, G, h


def refactorized(ad, P, q, G, h, cot):
    slot, serial = ad.acquire_slot()
    ad.solve(P, q, G, h, slot=slot)
    ad.check_slot(slot, serial)
    state = ad.compact_state(slot)
    return ad.backward(P, q, G, h, cot, resolve=False, slot=slot), state


def immediate(P, q, G, h, cot, tol=1e-10, **settings):
    ad = CupiqpAdapter(P.shape[0], G.shape[0], q.shape[0], tol=tol, backward_mode="immediate", solver_settings=settings)
    ad.solve(P, q, G, h)
    return ad.backward(P, q, G, h, cot, resolve=False)


def unregularized(state, P, G, cot):
    """Ablation, not what cuPIQP differentiates: H = P + G' diag(lam / s) G without rho and delta (rho = delta = 0)."""
    d = state["lam"] / state["s"]
    H = P.unsqueeze(0) + G.T.unsqueeze(0) @ (d.unsqueeze(-1) * G.unsqueeze(0))
    lam_x = -torch.linalg.solve(H, cot.unsqueeze(-1)).squeeze(-1)
    return lam_x, -(d * (lam_x @ G.T))


def fd_gradients(P, q, G, h, cot, step=1e-6):
    B, n = q.shape
    m = h.shape[1]
    ad = CupiqpAdapter(n, m, B, tol=1e-12)
    f = lambda P_, q_, h_: (ad.solve(P_, q_, G, h_) * cot).sum().item()
    gq, gh, gP = torch.zeros_like(q), torch.zeros_like(h), torch.zeros_like(P)
    for b in range(B):
        for i in range(n):
            e = torch.zeros_like(q); e[b, i] = step
            gq[b, i] = (f(P, q + e, h) - f(P, q - e, h)) / (2 * step)
        for i in range(m):
            e = torch.zeros_like(h); e[b, i] = step
            gh[b, i] = (f(P, q, h + e) - f(P, q, h - e)) / (2 * step)
    for i in range(n):
        for j in range(i, n):
            E = torch.zeros_like(P); E[i, j] += 0.5; E[j, i] += 0.5
            gP[i, j] = gP[j, i] = (f(P + step * E, q, h) - f(P - step * E, q, h)) / (2 * step)
    return gP, gq, gh


def check_state(state, label=""):
    """Section 7 checks of the stored final point; the ranges of rho and delta are logged (visible with ``pytest -s``)."""
    for k in ("x", "s", "lam", "rho", "delta"):
        assert torch.isfinite(state[k]).all(), k
    assert (state["s"] > 0).all() and (state["lam"] > 0).all()
    assert (state["rho"] > 0).all() and (state["delta"] > 0).all()
    w = state["lam"] / (state["s"] + state["delta"].unsqueeze(-1) * state["lam"])
    assert torch.isfinite(w).all()
    print(f"{label} final rho in [{state['rho'].min().item():.1e}, {state['rho'].max().item():.1e}], delta in [{state['delta'].min().item():.1e}, {state['delta'].max().item():.1e}], "
          f"max regularized weight {w.max().item():.2e}, max lam/s {(state['lam'] / state['s']).max().item():.2e}")


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# 8.1 single small QP with active and inactive rows: refactorized VJP == immediate cuPIQP VJP == central finite differences (gP, gq, gh separately)
def test_small_qp_vjp_matches_immediate_and_finite_differences():
    P, q, G, h = small_qp(B=2)
    gen = torch.Generator(device="cuda"); gen.manual_seed(1)
    cot = torch.randn(2, 4, generator=gen, **F64)
    ad = CupiqpAdapter(4, 6, 2, tol=1e-10, backward_mode="refactorize", slots=1)
    (gP, gq, gh), state = refactorized(ad, P, q, G, h, cot)
    check_state(state, "default settings:")
    iP, iq, ih = immediate(P, q, G, h, cot)
    fP, fq, fh = fd_gradients(P, q, G, h, cot)
    z = ad.solve(P, q, G, h)
    assert ((h - z @ G.T) < 1e-7).any(), "the test QP needs active rows"
    assert ((h - z @ G.T) > 1e-3).any(), "the test QP needs inactive rows"
    for name, a, b in (("gq", gq, iq), ("gh", gh, ih), ("gP", gP, iP), ("gq", gq, fq), ("gh", gh, fh), ("gP", gP, fP)):
        assert (a - b).norm() <= SMALL_TOL * max(1.0, b.norm()), (name, (a - b).norm().item(), b.norm().item())
    H = P.unsqueeze(0) + state["rho"].view(-1, 1, 1) * torch.eye(4, **F64) + G.T.unsqueeze(0) @ ((state["lam"] / (state["s"] + state["delta"].unsqueeze(-1) * state["lam"])).unsqueeze(-1) * G.unsqueeze(0))
    assert (torch.linalg.eigvalsh(0.5 * (H + H.transpose(-1, -2))) > 0).all()          # H is symmetric positive definite


def test_forced_regularization_only_the_regularized_reconstruction_matches_cupiqp():
    """Non-negligible final rho and delta (public settings): the regularized adjoint reproduces ``DenseSolver.backward()``, the unregularized one does not."""
    P, q, G, h = small_qp(B=2)
    gen = torch.Generator(device="cuda"); gen.manual_seed(1)
    cot = torch.randn(2, 4, generator=gen, **F64)
    ad = CupiqpAdapter(4, 6, 2, tol=1e-10, backward_mode="refactorize", slots=1, solver_settings=FORCED)
    (gP, gq, gh), state = refactorized(ad, P, q, G, h, cot)
    check_state(state, "forced regularization:")
    assert state["rho"].min() >= 1e-4 * 0.99 and state["delta"].min() >= 1e-4 * 0.99
    iP, iq, ih = immediate(P, q, G, h, cot, **FORCED)
    uq, uh = unregularized(state, P, G, cot)
    reg_err = max((gq - iq).norm().item(), (gh - ih).norm().item(), (gP - iP).norm().item())
    unreg_err = min((uq - iq).norm().item(), (uh - ih).norm().item())
    assert reg_err < 1e-7, reg_err
    assert unreg_err > 1e3 * reg_err, (unreg_err, reg_err)


# 8.2 shared P and G, per-problem q and h: gP is the sum of the per-problem gradients, gq and gh keep the batch dimension, batched == explicitly repeated solves
def test_batched_shared_matrices():
    B = 5
    P, q, G, h = small_qp(B=B, seed=3)
    gen = torch.Generator(device="cuda"); gen.manual_seed(2)
    cot = torch.randn(B, 4, generator=gen, **F64)
    ad = CupiqpAdapter(4, 6, B, tol=1e-10, backward_mode="refactorize", slots=1)
    (gP, gq, gh), _ = refactorized(ad, P, q, G, h, cot)
    assert gP.shape == (4, 4) and gq.shape == (B, 4) and gh.shape == (B, 6)
    z = ad.solve(P, q, G, h)
    sumP = torch.zeros_like(P)
    for b in range(B):
        one = CupiqpAdapter(4, 6, 1, tol=1e-10, backward_mode="refactorize", slots=1)
        (gPb, gqb, ghb), _ = refactorized(one, P, q[b:b + 1], G, h[b:b + 1], cot[b:b + 1])
        torch.testing.assert_close(one.solve(P, q[b:b + 1], G, h[b:b + 1])[0], z[b], rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(gqb[0], gq[b], rtol=BATCH_TOL, atol=BATCH_TOL)
        torch.testing.assert_close(ghb[0], gh[b], rtol=BATCH_TOL, atol=BATCH_TOL)
        sumP += gPb
    torch.testing.assert_close(sumP, gP, rtol=BATCH_TOL, atol=BATCH_TOL)


# 8.3 ten sequential differentiable solves with one adapter and one final backward: gradients equal those of the re-solving reference; only one DenseSolver exists
def test_sequential_solves_match_recompute():
    B, steps = 4, 10
    P0, q0, G, h = small_qp(B=B, seed=5)
    gen = torch.Generator(device="cuda"); gen.manual_seed(4)
    mix = 0.3 * torch.randn(4, 4, generator=gen, **F64)

    def chain(ad):
        P = P0.clone().requires_grad_(True)
        q = q0.clone().requires_grad_(True)
        ad.begin_rollout()
        loss = 0.0
        for k in range(steps):
            z = qp_layer(ad, P, q, G, h + 0.01 * k)
            loss = loss + (z ** 2).sum() * (1.0 + 0.1 * k)
            q = q + z @ mix
        loss.backward()
        return loss.item(), P.grad.clone()

    ref = CupiqpAdapter(4, 6, B, tol=1e-10)
    new = CupiqpAdapter(4, 6, B, tol=1e-10, backward_mode="refactorize", slots=steps)
    l1, gP1 = chain(ref)
    l2, gP2 = chain(new)
    assert l1 == pytest.approx(l2, rel=1e-9)
    torch.testing.assert_close(gP2, gP1, rtol=SEQ_RTOL, atol=1e-8)
    assert new.solver_instances == 1 and ref.solver_instances == 1
    assert new.stats["no_gradient_steps"] == 0


# 8.4 debug closed-loop rollout: refactorize vs recompute: loss, learned-weight gradient, one optimizer update, convergence counts
def test_closed_loop_rollout_refactorize_vs_recompute():
    cfg = make_config("debug")
    setup = make_setup(cfg)
    steps, B = 5, 4
    tau, x0, _ = sample_batch(cfg, B, seed=7)
    out = {}
    for mode in ("recompute", "refactorize"):
        kw = dict(tol=1e-8) if mode == "recompute" else dict(tol=1e-8, **cached_kwargs("cupiqp", steps))
        ad = make_adapter("cupiqp", setup.mpc.nz, setup.mpc.m, B, **kw)
        wts = MpcWeights(cfg)
        opt = torch.optim.Adam(wts.parameters(), lr=0.05)
        loss = run_rollout(setup, ad, wts(), tau, x0, steps)[0]
        loss.backward()
        g = wts.theta.grad.clone()
        opt.step()
        out[mode] = (loss.item(), g, wts.theta.detach().clone(), ad.stats["unconverged_problems"], ad.stats["no_gradient_steps"])
    assert out["recompute"][0] == pytest.approx(out["refactorize"][0], rel=1e-9)
    assert (out["recompute"][1] - out["refactorize"][1]).norm() <= GRAD_REL * out["recompute"][1].norm(), (out["recompute"][1], out["refactorize"][1])
    assert (out["recompute"][2] - out["refactorize"][2]).abs().max() <= UPDATE_ABS
    assert out["recompute"][3:] == out["refactorize"][3:] == (0, 0)


# 8.5 memory scaling: peak device memory of a forward + backward rollout of T steps; the slope of refactorize mode is the compact state, not a solver per step
def test_refactorize_memory_grows_by_the_compact_state_per_step():
    cfg = make_config("development")
    setup = make_setup(cfg)
    B = cfg.train.batch_size
    tau, x0, _ = sample_batch(cfg, B, seed=1)
    peaks = {}
    for T in (10, 40):
        torch.cuda.empty_cache()
        with PeakMemory() as mem:                                                      # from before the adapter exists: its compact states, workspace and the autograd tensors count
            ad = make_adapter("cupiqp", setup.mpc.nz, setup.mpc.m, B, tol=1e-8, **cached_kwargs("cupiqp", T))
            wts = MpcWeights(cfg)
            run_rollout(setup, ad, wts(), tau, x0, T)[0].backward()
            run_rollout(setup, ad, wts(), tau, x0, T)[0].backward()
        peaks[T] = mem.peak_above_baseline
        del ad
        torch.cuda.empty_cache()
    slope = (peaks[40] - peaks[10]) / 30
    compact = B * (setup.mpc.nz + 2 * setup.mpc.m + 2) * 8 / 2**20
    print(f"peak above baseline: {peaks}; slope {slope:.2f} MiB per step; compact state {compact:.2f} MiB per step")
    assert slope < 10.0, slope                                                         # a full solver per step would be about 200 MiB (see benchmark_backward_modes.py)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# cached-state backward of every solver (cuPIQP refactorize, Moreau autograd graph, QPAX residuals) against its re-solving backward, and misuse of the slots
SOLVERS = CONDENSED
B_ROLL, STEPS_ROLL = 3, 3
CACHED_RTOL = {"cupiqp": GRAD_REL, "moreau-dense": 1e-7, "qpax": 1e-7}          # |g_cached - g_recompute| / |g_recompute| of the learned-weight gradient


def _roll_grad(adapter, cfg, setup, seed=7):
    wts = MpcWeights(cfg)
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=seed)
    loss = run_rollout(setup, adapter, wts(), tau, x0, STEPS_ROLL)[0]
    loss.backward()
    return loss.item(), wts.theta.grad.clone()


@pytest.mark.parametrize("solver", SOLVERS)
def test_cached_and_recomputed_gradients_agree(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    kw = dict(tol=1e-10)
    cached = make_adapter(solver, setup.mpc.nz, setup.mpc.m, B_ROLL, **cached_kwargs(solver, STEPS_ROLL), **kw)
    recomputed = make_adapter(solver, setup.mpc.nz, setup.mpc.m, B_ROLL, **kw)
    l1, g1 = _roll_grad(cached, cfg, setup)
    l2, g2 = _roll_grad(recomputed, cfg, setup)
    assert l1 == pytest.approx(l2, rel=1e-9)
    assert (g1 - g2).norm() <= CACHED_RTOL[solver] * g2.norm(), ((g1 - g2).norm() / g2.norm()).item()       # a stale cached state would show up here
    assert cached.stats["no_gradient_steps"] == 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_repeated_rollouts_reuse_the_slots(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = make_adapter(solver, setup.mpc.nz, setup.mpc.m, B_ROLL, tol=1e-10, **cached_kwargs(solver, STEPS_ROLL))
    g_first = _roll_grad(ad, cfg, setup)[1]
    g_second = _roll_grad(ad, cfg, setup)[1]
    torch.testing.assert_close(g_first, g_second, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_backward_after_a_later_forward_is_reported(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = make_adapter(solver, setup.mpc.nz, setup.mpc.m, B_ROLL, tol=1e-10, **cached_kwargs(solver, STEPS_ROLL))
    wts = MpcWeights(cfg)
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=7)
    first = run_rollout(setup, ad, wts(), tau, x0, STEPS_ROLL)[0]
    run_rollout(setup, ad, wts(), tau, x0, STEPS_ROLL)                 # overwrites the stored states of the first rollout
    with pytest.raises(RuntimeError, match="overwritten"):
        first.backward()


@pytest.mark.parametrize("solver", SOLVERS)
def test_more_differentiable_solves_than_slots_is_reported(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = make_adapter(solver, setup.mpc.nz, setup.mpc.m, B_ROLL, tol=1e-10, **cached_kwargs(solver, STEPS_ROLL - 1))
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=7)
    with pytest.raises(RuntimeError, match="more than"):
        run_rollout(setup, ad, MpcWeights(cfg)(), tau, x0, STEPS_ROLL)


@pytest.mark.parametrize("solver", SOLVERS)
def test_rollouts_without_gradient_do_not_use_slots(solver):
    cfg = make_config("debug")
    setup = make_setup(cfg)
    ad = make_adapter(solver, setup.mpc.nz, setup.mpc.m, B_ROLL, tol=1e-10, **cached_kwargs(solver, 1))
    tau, x0, _ = sample_batch(cfg, B_ROLL, seed=7)
    with torch.no_grad():
        run_rollout(setup, ad, MpcWeights(cfg)().detach(), tau, x0, 10)


def test_refactorize_backward_twice_is_reported():
    P, q, G, h = small_qp(B=2)
    cot = torch.ones(2, 4, **F64)
    ad = CupiqpAdapter(4, 6, 2, tol=1e-10, backward_mode="refactorize", slots=1)
    slot, serial = ad.acquire_slot()
    ad.solve(P, q, G, h, slot=slot)
    ad.backward(P, q, G, h, cot, resolve=False, slot=slot)
    with pytest.raises(RuntimeError, match="already consumed"):
        ad.backward(P, q, G, h, cot, resolve=False, slot=slot)


def test_modes_are_validated():
    with pytest.raises(ValueError):
        CupiqpAdapter(4, 6, 2, backward_mode="refactorize")                              # needs slots
    CupiqpAdapter(4, 6, 2, backward_mode="refactorize", slots=1, ruiz_iterations=10)      # Ruiz scaling is handled by the library's checkpoint backward
    with pytest.raises(ValueError):
        CupiqpAdapter(4, 6, 2, backward_mode="stored")
