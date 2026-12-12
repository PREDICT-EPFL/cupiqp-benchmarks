"""cuPIQP dense backend (``cupiqp.DenseSolver``, float64, CUDA graphs, public API only).

``P`` and ``G`` are passed once as *shared* matrices (the solver broadcasts them over the batch); each solve updates the shared ``P`` (it changes with the learned weights) and the
per-problem ``q`` and ``h``. Torch tensors and Warp arrays are exchanged without copies.

Backward modes (``backward_mode``), for a rollout of many differentiable solves followed by one backward pass:

==================== ============================== ======================================== ===============================================
mode                 stored per solve               backward work                            notes
==================== ============================== ======================================== ===============================================
``recompute``        the QP inputs only             a complete IPM solve + the adjoint solve default; as costly as the forward solve
``refactorize``      a ``SolutionCheckpoint``       KKT assembly + factorization + adjoint   recommended for rollouts; one solver in total
``full_solver_cache`` a complete solver instance    the adjoint solve only                   diagnostic: about 200 MiB per solve (64 QPs)
``immediate``        nothing                        the adjoint solve only                   valid only if backward follows its solve at once
==================== ============================== ======================================== ===============================================

``refactorize`` is the library's compact backward: every differentiable solve saves a ``cupiqp.SolutionCheckpoint`` (final primal-dual point in user coordinates, final per-problem
regularization ``rho``, ``delta``, statuses; about the size of one solution) into its slot, and the backward pass restores the step's data with ``update()`` and calls
``DenseSolver.backward_from_checkpoint()``, which assembles and factorizes the regularized KKT system at the saved point and solves the adjoint there. This is the same adjoint for every QP
form and backend, including Ruiz scaling, and it is as accurate as the immediate backward (both are checked against finite differences in ``tests/test_refactorize_backward.py``).
All workspaces are allocated once (the checkpoints at the first use of each slot).
"""
import torch
import warp as wp

from cupiqp import DenseSolver, Status

from solver_adapters import QpAdapter, SavedState, _clock

BACKWARD_MODES = ("recompute", "refactorize", "full_solver_cache", "immediate")


class CupiqpAdapter(QpAdapter):
    name = "cupiqp"

    def __init__(self, n, m, batch_size, tol=1e-8, max_iter=100, device="cuda", enable_grad=True, ruiz_iterations=0, backward_mode="recompute", slots=0, solver_settings=None, tol_rel=None):
        """``backward_mode``: one of ``BACKWARD_MODES`` (module docstring). ``slots``: number of differentiable solves of one rollout whose state is kept until their backward pass (required
        for ``refactorize`` and ``full_solver_cache``). ``solver_settings``: optional dict of public ``DenseSolver`` settings to override (for example ``reg_lower_limit``).

        ``ruiz_iterations``: Ruiz equilibration steps of the solver (``preconditioner_iter``). The default 0 is deliberate: with the default 10 the implicit gradients of these QPs are about
        100 times less accurate (relative error 4e-4 instead of 5e-6 against central finite differences), as in the hover notebook of ``examples/differentiable``."""
        if backward_mode not in BACKWARD_MODES:
            raise ValueError(f"backward_mode must be one of {BACKWARD_MODES}, got {backward_mode!r}")
        if backward_mode in ("refactorize", "full_solver_cache") and slots <= 0:
            raise ValueError(f"backward_mode={backward_mode!r} keeps one state per rollout step: pass slots > 0 (the number of differentiable solves of a rollout)")
        super().__init__(n, m, batch_size, tol, max_iter, device, slots if backward_mode in ("refactorize", "full_solver_cache") else 0, tol_rel=tol_rel)
        self.enable_grad = enable_grad
        self.ruiz_iterations = ruiz_iterations
        self.backward_mode, self.solver_settings = backward_mode, dict(solver_settings or {})
        self.resolve_in_backward = backward_mode != "immediate"
        self._solver = None
        self._pool, self._conv = [None] * self.slots, [None] * self.slots              # full_solver_cache: one solver per slot
        self._ckpt = [None] * self.slots                                                # refactorize: one SolutionCheckpoint per slot (allocated at its first use, then reused)
        self._consumed = [True] * self.slots
        self._immediate_serial = 0

    @property
    def solver_instances(self):
        """Number of ``DenseSolver`` objects this adapter owns."""
        return (self._solver is not None) + sum(s is not None for s in self._pool)

    # ----- solver management -------------------------------------------------------------------------------------------------------------------------------------------------------
    def _new_solver(self, P, q, G, h):
        wp.config.log_level = wp.LOG_WARNING
        s = DenseSolver(dtype=wp.float64)
        st = s.settings
        st.verbose = False
        st.enable_grad = self.enable_grad
        st.eps_abs = st.eps_duality_gap_abs = self.tol
        st.eps_rel = st.eps_duality_gap_rel = self.tol_rel
        st.iterative_refinement_always_enabled = False                      # no iterative refinement
        st.max_iter = self.max_iter
        st.preconditioner_iter = self.ruiz_iterations
        for k, v in self.solver_settings.items():
            setattr(st, k, v)
        s.setup(P=wp.from_torch(P), c=wp.from_torch(q), G=wp.from_torch(G), h_u=wp.from_torch(h))
        return s

    def _prepared(self, P, q, G, h, slot):
        """The solver instance to use (the pool entry of ``slot`` in ``full_solver_cache`` mode, else the single one) with the data updated."""
        pool = self.backward_mode == "full_solver_cache" and slot is not None
        cur = self._pool[slot] if pool else self._solver
        if cur is None:
            cur = self._new_solver(P, q, G, h)
            if pool:
                self._pool[slot] = cur
            else:
                self._solver = cur
            return cur
        cur.update(P=wp.from_torch(P), c=wp.from_torch(q), h_u=wp.from_torch(h))
        return cur

    # ----- slots -------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def acquire_slot(self):
        if self.backward_mode == "immediate":
            self._counter += 1
            self._immediate_serial = self._counter
            return 0, self._counter
        return super().acquire_slot()

    def check_slot(self, slot, serial):
        if self.backward_mode == "immediate":
            if serial != self._immediate_serial:
                raise RuntimeError("backward_mode='immediate': another solve ran after this one, its solver state is gone; use 'refactorize' or 'recompute'")
            return
        super().check_slot(slot, serial)

    # ----- forward -----------------------------------------------------------------------------------------------------------------------------------------------------------------
    def solve(self, P, q, G, h, slot=None):
        s = self._prepared(P, q, G, h, slot)
        s.solve()
        r = s.result
        info = r.info
        self.last_converged = wp.to_torch(info.status) == Status.CUPIQP_SOLVED.value
        self.last_iterations = wp.to_torch(info.iter)
        if slot is not None:
            if self.backward_mode == "full_solver_cache":
                self._conv[slot] = self.last_converged
            elif self.backward_mode == "refactorize":
                if self._ckpt[slot] is None:
                    self._ckpt[slot] = SavedState(s)
                self._ckpt[slot].save(s)                                              # device copies on the solver stream
                self._consumed[slot] = False
        return wp.to_torch(r.x).clone()

    def compact_state(self, slot):
        """Read-only views of the checkpoint stored for ``slot`` (``x``, ``s``, ``lam``, ``rho``, ``delta``, ``converged``), for diagnostics; ``refactorize`` mode only."""
        if self.backward_mode != "refactorize" or self._ckpt[slot] is None:
            raise RuntimeError("no compact state: backward_mode='refactorize' and a solve into this slot are required")
        ck = self._ckpt[slot]
        return dict(x=wp.to_torch(ck.x), s=wp.to_torch(ck.s_u), lam=wp.to_torch(ck.z_u), rho=wp.to_torch(ck.rho), delta=wp.to_torch(ck.delta),
                    converged=wp.to_torch(ck.status) == Status.CUPIQP_SOLVED.value)

    # ----- backward ----------------------------------------------------------------------------------------------------------------------------------------------------------------
    def backward(self, P, q, G, h, grad_z, resolve=True, slot=None):
        if self.backward_mode == "refactorize" and slot is not None and not resolve:
            return self._backward_refactorize(P, q, G, h, grad_z, slot)
        if resolve:
            self.solve(P, q, G, h, slot)
        pool = self.backward_mode == "full_solver_cache" and slot is not None
        converged = self._conv[slot] if pool and not resolve else self.last_converged
        if not bool(converged.all()):
            return None
        s = self._pool[slot] if pool else self._solver
        return self._grads(s.backward(grad_x=wp.from_torch(grad_z)))

    @staticmethod
    def _grads(grad):
        return wp.to_torch(grad.P).sum(dim=0), wp.to_torch(grad.c).clone(), wp.to_torch(grad.h_u).clone()

    def _backward_refactorize(self, P, q, G, h, grad_z, slot):
        """VJP of ``x(P, q, h)`` from the checkpoint of ``slot``: the step's data are restored, then the library refactorizes the KKT system at the saved point. First-order only: the
        checkpoint is consumed."""
        if self._consumed[slot]:
            raise RuntimeError("the stored state of this step was already consumed by a backward pass (higher-order and repeated backward passes are not supported)")
        self._consumed[slot] = True
        ck = self._ckpt[slot]
        if not bool((wp.to_torch(ck.status) == Status.CUPIQP_SOLVED.value).all()):
            return None
        t0 = _clock(self)
        self._solver.update(P=wp.from_torch(P), c=wp.from_torch(q), h_u=wp.from_torch(h))        # the data of this step (later steps changed them)
        grad = self._solver.backward_from_state(**ck.fields(), grad_x=wp.from_torch(grad_z))
        out = self._grads(grad)
        if self.profile:
            self.stats["qp_backward_factor_seconds"] += _clock(self) - t0                              # KKT assembly + factorization + adjoint, inside the library
        return out
