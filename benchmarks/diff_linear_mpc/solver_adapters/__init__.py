"""Solver adapters: one interface for cuPIQP (dense backend), Moreau and QPAX on the *same* QPs, and the differentiable layer that uses any of them.

All adapters solve a batch of QPs ``min 1/2 z'Pz + q[b]'z  s.t.  G z <= h[b]`` with the shared ``P`` (n, n) and ``G`` (m, n) and per-problem ``q`` (B, n), ``h`` (B, m), given as
float64 CUDA torch tensors, and return the solutions in the same variable ordering. ``backward`` returns the gradients of an outer scalar with respect to ``P`` (summed over the batch,
(n, n)), ``q`` and ``h`` for the cotangent ``grad_z``; the constant ``G`` gets none.

The layer ``QpLayer`` differentiates through *any* number of consecutive solves with a single adapter instance. By default every backward pass first re-solves its step's QP (the solver keeps
the factorization of the last solve only) and then differentiates it: constant memory per step (the QP data of the step). An adapter created with ``slots`` can instead keep the state of one
solve per rollout step (``acquire_slot``): then the backward pass only differentiates the stored solve, at the price of that state's memory per step (cuPIQP: a whole solver instance, Moreau: the
saved tensors of its autograd graph, QPAX: the primal-dual residuals). If the re-solve does not
converge for every problem of the batch, the step contributes no QP gradient (counted in ``stats``), the same policy for every solver.
"""
import time
from abc import ABC, abstractmethod

import torch
import warp as wp


class SavedState:
    """Device copies of the final state of one solve of a cuPIQP solver: the ten solution fields, the final regularization ``rho`` and ``delta`` and the status, as
    ``DenseSolver.backward_from_state()`` (and the same method of the sparse and the multistage solver) takes them. One per rollout step ("slot"): ``save`` right after the solve (device copies on the
    solver stream), ``fields`` when the backward pass of that step restores the data and differentiates the saved point."""
    FIELDS = ("x", "y", "z_u", "z_l", "z_bu", "z_bl", "s_u", "s_l", "s_bu", "s_bl")

    def __init__(self, solver):
        r = solver.result
        for k in self.FIELDS:
            a = getattr(r, k)
            setattr(self, k, wp.empty(a.shape, dtype=a.dtype, device=a.device))
        for k in ("rho", "delta", "status"):
            a = getattr(r.info, k)
            setattr(self, k, wp.empty(a.shape, dtype=a.dtype, device=a.device))

    def save(self, solver):
        r = solver.result
        for k in self.FIELDS:
            if getattr(self, k).size:
                wp.copy(getattr(self, k), getattr(r, k))
        for k in ("rho", "delta", "status"):
            wp.copy(getattr(self, k), getattr(r.info, k))

    def fields(self):
        return {k: getattr(self, k) for k in self.FIELDS + ("rho", "delta", "status")}


class QpAdapter(ABC):
    name = "abstract"

    def __init__(self, n, m, batch_size, tol=1e-8, max_iter=100, device="cuda", slots=0, tol_rel=None):
        """``tol``: absolute and ``tol_rel``: relative tolerance of the solver (``tol_rel=None``: the same as ``tol``). ``slots``: number of differentiable solves of one rollout whose state is kept until their backward pass (see the module docstring); 0 re-solves in the backward pass."""
        self.n, self.m, self.B, self.tol, self.max_iter, self.device = n, m, batch_size, tol, max_iter, device
        self.tol_rel = tol if tol_rel is None else tol_rel
        self.slots, self._cursor, self._counter, self._serial, self._stored = slots, 0, 0, [0] * slots, [None] * slots
        self.stats = dict(solves=0, unconverged_problems=0, no_gradient_steps=0, iterations=0, qp_forward_seconds=0.0, qp_backward_seconds=0.0,
                          qp_backward_assembly_seconds=0.0, qp_backward_factor_seconds=0.0)
        self.formulation = "condensed"        # "condensed": data (P, q, G, h) of ``condensing.py``; "ocp": data (P_diag, c, b, h) of ``ocp.py``
        self.grad_positions = (0, 1, 3)       # positions in the data tuple of the gradients ``backward`` returns (the constant G has none)
        self.backward_mode = "recompute"      # what the backward pass of a differentiable solve does: see the subclasses
        self.resolve_in_backward = True       # a differentiable solve without a stored slot is re-solved in its backward pass (False: backward right after the solve, see cuPIQP 'immediate')
        self.profile = False          # True: ``QpLayer`` synchronizes the GPU around every solve and every backward and accumulates their wall time in ``stats``

    @abstractmethod
    def solve(self, P, q, G, h, slot=None):
        """Solve the batch; returns ``z`` (B, n) (a fresh tensor the caller owns). Updates ``last_converged`` and ``last_iterations``. ``slot`` selects the stored solve of an adapter that keeps
        one per rollout step (see ``acquire_slot``); ignored by the others."""

    @abstractmethod
    def backward(self, P, q, G, h, grad_z, resolve=True, slot=None):
        """Gradients ``(gP (n, n), gq (B, n), gh (B, m))`` for the cotangent ``grad_z`` (B, n); ``resolve=False`` differentiates the last solve (of ``slot``) without solving again.
        Returns ``None`` if the batch is not fully converged."""

    def begin_rollout(self):
        """Called before the first differentiable solve of a rollout: restarts the step counter of the stored solves."""
        self._cursor = 0

    def acquire_slot(self):
        """Returns ``(slot, serial)`` of the stored solve the next differentiable solve writes, or ``None`` if this adapter recomputes the solve in the backward pass."""
        if not self.slots:
            return None
        if self._cursor >= self.slots:
            raise RuntimeError(f"a rollout has more than {self.slots} differentiable solves; create the adapter with more slots (and call begin_rollout() before every rollout)")
        slot = self._cursor
        self._cursor += 1
        self._counter += 1
        self._serial[slot] = self._counter
        return slot, self._counter

    def check_slot(self, slot, serial):
        """Raises if the stored solve of ``slot`` is not the one of ``serial`` any more."""
        if self._serial[slot] != serial:
            raise RuntimeError("the stored solve of this step was overwritten by a later rollout: run backward() before the next forward rollout")

    last_converged = None          # (B,) bool tensor of the last solve (the solver's own convergence criterion)
    last_iterations = None         # (B,) int tensor or None

    def synchronize(self):
        torch.cuda.synchronize()

    def peak_memory_note(self):
        return ""


def _clock(adapter):
    if not adapter.profile:
        return 0.0
    torch.cuda.synchronize()
    return time.perf_counter()


class QpLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adapter, *data):
        data = tuple(t.detach().contiguous() for t in data)
        acquired = adapter.acquire_slot() if any(ctx.needs_input_grad) else None
        t0 = _clock(adapter)
        z = adapter.solve(*data, slot=None if acquired is None else acquired[0])
        adapter.stats["qp_forward_seconds"] += _clock(adapter) - t0 if adapter.profile else 0.0
        adapter.stats["solves"] += 1
        adapter.stats["unconverged_problems"] += int((~adapter.last_converged).sum())
        ctx.adapter, ctx.acquired = adapter, acquired
        ctx.save_for_backward(*data)
        return z

    @staticmethod
    def backward(ctx, grad_z):
        data = ctx.saved_tensors
        adapter = ctx.adapter
        t0 = _clock(adapter)
        if ctx.acquired is None:
            out = adapter.backward(*data, grad_z.contiguous(), resolve=adapter.resolve_in_backward)
        else:                                                         # the state of this step was kept: differentiate it without solving again
            adapter.check_slot(*ctx.acquired)
            out = adapter.backward(*data, grad_z.contiguous(), resolve=False, slot=ctx.acquired[0])
        adapter.stats["qp_backward_seconds"] += _clock(adapter) - t0 if adapter.profile else 0.0
        grads = [None] * len(data)
        if out is None:
            adapter.stats["no_gradient_steps"] += 1
            out = [torch.zeros_like(data[i]) for i in adapter.grad_positions]
        for i, g in zip(adapter.grad_positions, out):
            grads[i] = g
        return (None, *grads)


def qp_layer(adapter, *data):
    """Differentiable ``z = argmin ...`` through ``adapter`` (see the module docstring); ``data`` are the QP tensors in the order of the adapter (condensed: ``P, q, G, h``; uncondensed: ``P_diag, c, b, h``)."""
    return QpLayer.apply(adapter, *data)


SOLVERS = ("cupiqp", "cupiqp-sparse", "cupiqp-multistage", "moreau", "qpax")
OCP_SOLVERS = ("cupiqp-sparse", "cupiqp-multistage", "moreau")          # solve the uncondensed OCP-QP of ``ocp.py``; the others the condensed QP of ``condensing.py``
LABELS = {"cupiqp": "cuPIQP-dense", "cupiqp-sparse": "cuPIQP-sparse", "cupiqp-multistage": "cuPIQP-multistage", "moreau": "Moreau", "qpax": "QPAX", "moreau-dense": "Moreau (condensed)"}


def make_adapter(name, n, m, batch_size, tol=1e-8, max_iter=100, device="cuda", **kw):
    """The adapter ``name`` of a condensed QP with ``n`` variables and ``m`` inequalities ('cupiqp' = dense backend, 'qpax', and 'moreau-dense', a test-only Moreau on the condensed QP); the solver
    libraries are imported only when asked for."""
    if name == "cupiqp":
        from solver_adapters.cupiqp_adapter import CupiqpAdapter
        return CupiqpAdapter(n, m, batch_size, tol, max_iter, device, **kw)
    if name == "moreau-dense":
        from solver_adapters.moreau_adapter import MoreauAdapter
        return MoreauAdapter(n, m, batch_size, tol, max_iter, device, **kw)
    if name == "qpax":
        from solver_adapters.qpax_adapter import QpaxAdapter
        return QpaxAdapter(n, m, batch_size, tol, max_iter, device, **kw)
    raise ValueError(f"unknown condensed solver {name!r}; available: cupiqp, qpax, moreau-dense (uncondensed: {OCP_SOLVERS})")


def make_ocp_adapter(name, ocp, batch_size, tol=1e-8, max_iter=100, device="cuda", **kw):
    """The adapter ``name`` ('cupiqp-sparse', 'cupiqp-multistage', 'moreau') of the uncondensed OCP-QP ``ocp`` (``ocp.OcpMpc``). Moreau and cuPIQP's sparse backend need different cuDSS libraries:
    use them in different processes."""
    if name == "cupiqp-multistage":
        from solver_adapters.ocp_adapters import CupiqpMultistageAdapter
        return CupiqpMultistageAdapter(ocp, batch_size, tol, max_iter, device, **kw)
    if name == "cupiqp-sparse":
        from solver_adapters.ocp_adapters import CupiqpSparseAdapter
        return CupiqpSparseAdapter(ocp, batch_size, tol, max_iter, device, **kw)
    if name == "moreau":
        from solver_adapters.moreau_ocp_adapter import MoreauOcpAdapter
        return MoreauOcpAdapter(ocp, batch_size, tol, max_iter, device, **kw)
    raise ValueError(f"unknown uncondensed solver {name!r}; available: {OCP_SOLVERS}")


def solver_tolerances(cfg, name):
    """``dict(tol, tol_rel, max_iter)`` of the solver ``name`` for ``build_adapter`` from the solver configuration ``cfg.solver``."""
    if name == "qpax":
        return dict(tol=cfg.solver.qpax_tol, max_iter=cfg.solver.max_iter)
    return dict(tol=cfg.solver.tol, tol_rel=cfg.solver.tol_rel, max_iter=cfg.solver.max_iter)


def build_adapter(name, setup, batch_size, tol=1e-8, max_iter=100, device="cuda", **kw):
    """The adapter ``name`` of any solver for the experiment ``setup`` (``rollout.Setup``): the condensed or the uncondensed QP as the solver requires."""
    if name in OCP_SOLVERS:
        return make_ocp_adapter(name, setup.ocp, batch_size, tol, max_iter, device, **kw)
    return make_adapter(name, setup.mpc.nz, setup.mpc.m, batch_size, tol, max_iter, device, **kw)
