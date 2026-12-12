"""Shared constructors of the tests."""
import pytest
import torch

from condensing import CondensedMpc
from configs import make_config
from linearization import hover_model
from reference import Figure8, sample_batch


def make_problem(name="debug", B=4, seed=5, weights=None):
    cfg = make_config(name)
    A, Bm = hover_model(cfg)
    mpc = CondensedMpc(cfg, A, Bm)
    ref = Figure8(cfg)
    tau, x0, _ = sample_batch(cfg, B, seed)
    window = ref.window(tau, mpc.N, cfg.timing.dt_mpc)
    w = torch.tensor(cfg.mpc.init_weights if weights is None else weights, device="cuda", dtype=torch.float64)
    return cfg, A, Bm, mpc, x0, window, w


CONDENSED = ["cupiqp", pytest.param("moreau-dense", marks=pytest.mark.moreau), "qpax"]                       # solvers of the condensed QP
UNCONDENSED = [pytest.param("cupiqp-multistage"), pytest.param("cupiqp-sparse", marks=pytest.mark.sparse), pytest.param("moreau", marks=pytest.mark.moreau)]   # of the uncondensed OCP-QP
ALL_SOLVERS = CONDENSED + UNCONDENSED


def cached_kwargs(solver, steps):
    """Adapter keyword arguments of the compact backward scheme that keeps a state per rollout step (cuPIQP dense, sparse and multistage: refactorize, Moreau: autograd graph, QPAX: residuals)."""
    if solver in ("cupiqp", "cupiqp-sparse", "cupiqp-multistage"):
        return dict(backward_mode="refactorize", slots=steps)
    return dict(slots=steps)
