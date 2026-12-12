"""The Torch adjoint of the uncondensed OCP-QP (``backward_mode='refactorize'`` of cuPIQP-multistage and cuPIQP-sparse): the compact state, the block recursion against a dense solve of the same
regularized system, the gradients against the library's own backward and against central finite differences, one solver instance, and the memory per rollout step.

Selected tolerances (measured; debug QPs, tolerance 1e-10): block recursion vs dense LU of ``M``: lam_x 1.5e-8, lam_y 7.8e-7 (multistage 2.8e-7); vs the library backward: gc 1.3e-4, gb 9.5e-4, gh 1.4e-3,
gP 6.6e-5 (multistage), 7.7e-5, 6.1e-4, 9.0e-4, 4.0e-5 (sparse); vs central finite differences gc 2.3e-3 / 1.0e-3 (same as the library), gb 2.7e-4 / 7.4e-5 (same as the library), gh on active rows
2.6e-5 / 7.8e-6 (the library 1.8e-4 / 1.2e-4).
"""
import pytest
import torch
import warp as wp

from configs import make_config
from reference import sample_batch
from rollout import MpcWeights, make_setup, run_rollout
from solver_adapters import build_adapter
from solver_adapters.ocp_adjoint import OcpAdjoint
from tests.common import make_problem
from utils import PeakMemory

F64 = dict(device="cuda", dtype=torch.float64)
BACKENDS = [pytest.param("cupiqp-multistage"), pytest.param("cupiqp-sparse", marks=pytest.mark.sparse)]
B = 4
TOL = 1e-10


def _problem(name="debug", batch=B):
    cfg, A, Bm, mpc, x0, window, w = make_problem(name=name, B=batch)
    setup = make_setup(cfg)
    data = tuple(t.detach() for t in setup.ocp.qp_data(w, x0, window))
    return cfg, setup, data


def _solve_into_slot(solver, setup, data, batch=B):
    ad = build_adapter(solver, setup, batch, tol=TOL, backward_mode="refactorize", slots=1)
    slot, serial = ad.acquire_slot()
    z = ad.solve(*data, slot=slot)
    ad.check_slot(slot, serial)
    return ad, slot, z


def dense_adjoint(adj, P_vec, st, cot):
    """Dense solve of the quasi-definite adjoint system ``M [lam_x; lam_y] = -[g; 0]`` (reference of the block recursion)."""
    S, d = adj.S, adj.d
    batch = cot.shape[0]
    H, _ = adj.blocks(P_vec, st)
    n, p = S * d, 12 * S
    M = torch.zeros(batch, n + p, n + p, **F64)
    for k in range(S):
        M[:, k * d:(k + 1) * d, k * d:(k + 1) * d] = H[:, k]
        M[:, k * d:(k + 1) * d, n + 12 * k:n + 12 * k + 12] = adj.A[k].T
        M[:, n + 12 * k:n + 12 * k + 12, k * d:(k + 1) * d] = adj.A[k]
        if k >= 1:
            M[:, n + 12 * k:n + 12 * k + 12, (k - 1) * d:k * d] = adj.C[k - 1]
            M[:, (k - 1) * d:k * d, n + 12 * k:n + 12 * k + 12] = adj.C[k - 1].T
    idx = torch.arange(p, device="cuda")
    M[:, n + idx, n + idx] = -st["delta"].view(-1, 1)
    rhs = torch.zeros(batch, n + p, **F64)
    rhs[:, :n] = -cot.reshape(batch, -1)
    sol = torch.linalg.solve(M, rhs[..., None])[..., 0]
    return sol[:, :n].reshape(batch, S, d), sol[:, n:].reshape(batch, S, 12)


@pytest.mark.parametrize("solver", BACKENDS)
def test_compact_state_is_a_valid_final_point(solver):
    cfg, setup, data = _problem()
    ad, slot, z = _solve_into_slot(solver, setup, data)
    st = ad.compact_state(slot)
    ocp = setup.ocp
    for k, v in st.items():
        assert torch.isfinite(v.double()).all(), k
    assert bool(st["converged"].all())
    assert (st["rho"] > 0).all() and (st["delta"] > 0).all() and (st["s_u"] > 0).all() and (st["z_u"] >= 0).all()
    fu, fl = torch.isfinite(ocp.x_u).reshape(1, -1), torch.isfinite(ocp.x_l).reshape(1, -1)
    x = st["x"]
    assert (st["s_bu"][:, fu[0]] > 0).all() and (st["s_bl"][:, fl[0]] > 0).all()
    # the slacks of the bounds are the distances to them (the ordering of the public arrays is the flat variable order), zero where a bound is infinite
    torch.testing.assert_close(st["s_bu"][:, fu[0]], (ocp.x_u.reshape(-1)[fu[0]] - x[:, fu[0]]), rtol=0, atol=1e-9)
    torch.testing.assert_close(st["s_bl"][:, fl[0]], (x[:, fl[0]] - ocp.x_l.reshape(-1)[fl[0]]), rtol=0, atol=1e-9)
    assert (st["z_bu"][:, ~fu[0]] == 0).all() and (st["z_bl"][:, ~fl[0]] == 0).all()
    print(f"{solver}: final rho in [{st['rho'].min().item():.1e}, {st['rho'].max().item():.1e}], delta in [{st['delta'].min().item():.1e}, {st['delta'].max().item():.1e}]")


@pytest.mark.parametrize("solver", BACKENDS)
def test_block_recursion_matches_the_dense_solve(solver):
    cfg, setup, data = _problem()
    ad, slot, z = _solve_into_slot(solver, setup, data)
    st = ad.compact_state(slot)
    adj = OcpAdjoint(setup.ocp)
    gen = torch.Generator(device="cuda"); gen.manual_seed(0)
    cot = torch.randn(B, setup.ocp.S, setup.ocp.d, generator=gen, **F64)
    P_vec = torch.diagonal(data[0], dim1=-2, dim2=-1)
    H, _ = adj.blocks(P_vec, st)
    lam_x, lam_y = adj.solve(H, st["delta"], -cot)
    ref_x, ref_y = dense_adjoint(adj, P_vec, st, cot)
    assert (lam_x - ref_x).norm() <= 1e-5 * ref_x.norm(), ((lam_x - ref_x).norm() / ref_x.norm()).item()
    assert (lam_y - ref_y).norm() <= 1e-5 * ref_y.norm(), ((lam_y - ref_y).norm() / ref_y.norm()).item()


def _fd(f, t, idx, step=1e-6):
    e = torch.zeros_like(t)
    e[idx] = step
    return (f(t + e) - f(t - e)) / (2 * step)


@pytest.mark.parametrize("solver", BACKENDS)
def test_gradients_match_the_library_backward_and_finite_differences(solver):
    cfg, setup, data = _problem()
    ocp = setup.ocp
    P, c, b, h = data
    gen = torch.Generator(device="cuda"); gen.manual_seed(0)
    cot = torch.randn(B, ocp.S, ocp.d, generator=gen, **F64)
    ad, slot, z = _solve_into_slot(solver, setup, data)
    gP, gc, gb, gh = ad.backward(*data, cot, resolve=False, slot=slot)
    lib = build_adapter(solver, setup, B, tol=TOL, backward_mode="immediate")
    lib.solve(*data)
    lP, lc, lb, lh = lib.backward(*data, cot, resolve=False)
    rel = lambda a, r: ((a - r).norm() / r.norm()).item()
    # the library's own backward: the same regularized system, agreement is limited by the noise of both (see the module docstring)
    assert rel(gc, lc) < 5e-3 and rel(gb, lb) < 5e-3 and rel(gh, lh) < 5e-3, (rel(gc, lc), rel(gb, lb), rel(gh, lh))
    assert rel(torch.diagonal(gP, dim1=-2, dim2=-1), torch.diagonal(lP, dim1=-2, dim2=-1)) < 5e-3
    assert gP.shape == P.shape and gc.shape == c.shape and gb.shape == b.shape and gh.shape == h.shape
    assert (gb[:, -1] == 0).all()                                                              # the trivial block row of the layout has no gradient
    # central differences of the solver's own forward solution: as accurate as the library's backward
    f = lambda P_, c_, b_, h_: (lib.solve(P_, c_, b_, h_) * cot).sum().item()
    c_idx = [(0, 3, 1), (0, 5, 4), (1, 7, 13), (1, 9, 2), (0, 2, 12), (2, 4, 16)]
    b_idx = [(0, 0, 0), (0, 0, 6), (1, 0, 8), (1, 0, 2), (0, 1, 3), (2, 0, 5)]
    soft, _ = ocp.row_slack(z, h)
    h_idx = [(bb, k + 1, r) for bb, k, r in torch.nonzero(soft[:, 1:] < 1e-6)[:5].tolist()]
    assert h_idx, "the test problem needs active soft rows"
    for name, t, pos, idxs, mine, theirs in (("c", c, 1, c_idx, gc, lc), ("b", b, 2, b_idx, gb, lb), ("h", h, 3, h_idx, gh, lh)):
        def at(tt, pos=pos):
            args = [P, c, b, h]
            args[pos] = tt
            return f(*args)
        fd = torch.tensor([_fd(at, t, i) for i in idxs])
        e_mine = ((torch.tensor([mine[i].item() for i in idxs]) - fd).norm() / fd.norm()).item()
        e_lib = ((torch.tensor([theirs[i].item() for i in idxs]) - fd).norm() / fd.norm()).item()
        assert e_mine <= max(3 * e_lib, 5e-3), (name, e_mine, e_lib)


@pytest.mark.parametrize("solver", BACKENDS)
def test_one_solver_instance_and_slots_are_consumed(solver):
    cfg, setup, data = _problem()
    steps = 6
    ad = build_adapter(solver, setup, B, tol=TOL, backward_mode="refactorize", slots=steps)
    ad.begin_rollout()
    cot = torch.ones(B, setup.ocp.S, setup.ocp.d, **F64)
    slots = []
    for _ in range(steps):
        slot, serial = ad.acquire_slot()
        ad.solve(*data, slot=slot)
        slots.append(slot)
    assert ad.solver_instances == 1
    for slot in slots:
        ad.backward(*data, cot, resolve=False, slot=slot)
    with pytest.raises(RuntimeError, match="already consumed"):
        ad.backward(*data, cot, resolve=False, slot=slots[0])


@pytest.mark.parametrize("solver", BACKENDS)
def test_memory_grows_by_the_compact_state_per_step(solver):
    cfg = make_config("development")
    setup = make_setup(cfg)
    batch = cfg.train.batch_size
    tau, x0, _ = sample_batch(cfg, batch, seed=1)
    peaks = {}
    for T in (10, 40):
        torch.cuda.empty_cache()
        with PeakMemory() as mem:
            ad = build_adapter(solver, setup, batch, tol=1e-8, backward_mode="refactorize", slots=T)
            wts = MpcWeights(cfg)
            run_rollout(setup, ad, wts(), tau, x0, T)[0].backward()
            run_rollout(setup, ad, wts(), tau, x0, T)[0].backward()
        peaks[T] = mem.peak_above_baseline
        del ad
        torch.cuda.empty_cache()
    slope = (peaks[40] - peaks[10]) / 30
    print(f"{solver}: peak above baseline {peaks}; slope {slope:.2f} MiB per step")
    assert slope < 10.0, slope                                                                  # a solver per step would be 100 MiB or more
