"""cuPIQP's multistage and sparse backends on the uncondensed OCP-QP of ``ocp.py`` (float64, public API only).

Data tuple of the differentiable layer: ``(P_diag (N+1, d, d) shared, c (B, N+1, d), b (B, N+2, 12), h (B, N+1, 10))``; the solution ``z`` has the shape ``(B, N+1, d)`` (stages of
``(x, u, sigma)``). The gradient of every one of the four is returned (``P_diag`` summed over the batch). ``backward_mode`` (as for the dense backend in ``cupiqp_adapter``):

* ``refactorize`` (recommended for rollouts): one solver; every solve saves a ``cupiqp.SolutionCheckpoint`` (final primal-dual point, final regularization ``rho``, ``delta``, statuses; about
  1 MiB per step for 64 QPs) into its slot, and the backward pass restores the step's data and calls the library's ``backward_from_checkpoint()``, which refactorizes the KKT system at the
  saved point with the backend's own factorization: no solver is stored and nothing is solved again (``ocp_adjoint`` is the Torch reference of that adjoint, kept for the tests);
* ``recompute``: re-solve the QP in the backward pass, then the library's ``solver.backward()``;
* ``full_solver_cache``: one complete solver per rollout step (``slots``), the library's backward without re-solving: diagnostic, the memory of a solver instance per step;
* ``immediate``: the library's backward, only valid if it follows its solve at once.
"""
import numpy as np
import scipy.sparse as sps
import torch
import warp as wp

from cupiqp import MultistageSolver, SparseSolver, Status

from solver_adapters import QpAdapter, SavedState

MODES = ("recompute", "refactorize", "full_solver_cache", "immediate")


class LibraryOcpAdapter(QpAdapter):
    """Common logic of the two backends: modes, the solver pool and the slots; subclasses create, update and differentiate their solver."""
    formulation = "ocp"

    def __init__(self, ocp, batch_size, tol=1e-8, max_iter=100, device="cuda", backward_mode="recompute", slots=0, ruiz_iterations=0, tol_rel=None):
        if backward_mode not in MODES:
            raise ValueError(f"backward_mode must be one of {MODES}, got {backward_mode!r}")
        if backward_mode in ("refactorize", "full_solver_cache") and slots <= 0:
            raise ValueError(f"backward_mode={backward_mode!r} keeps one state per rollout step: pass slots > 0 (the number of differentiable solves of a rollout)")
        super().__init__(ocp.S * ocp.d, 0, batch_size, tol, max_iter, device, slots if backward_mode in ("refactorize", "full_solver_cache") else 0, tol_rel=tol_rel)
        self.ocp, self.ruiz_iterations = ocp, ruiz_iterations
        self.formulation, self.grad_positions, self.backward_mode = "ocp", (0, 1, 2, 3), backward_mode
        self.resolve_in_backward = backward_mode != "immediate"
        self._solver = None
        self._pool, self._conv = [None] * self.slots, [None] * self.slots              # full_solver_cache: one solver per slot
        self._ckpt, self._consumed = [None] * self.slots, [True] * self.slots           # refactorize: one SolutionCheckpoint per slot (allocated at its first use, then reused)
        self._immediate_serial = 0

    @property
    def solver_instances(self):
        return (self._solver is not None) + sum(s is not None for s in self._pool)

    # ----- hooks
    def _new_solver(self, P, c, b, h):
        raise NotImplementedError

    def _update(self, s, P, c, b, h):
        raise NotImplementedError

    def _grads(self, s, grad_z, checkpoint=None):
        raise NotImplementedError

    def _configure(self, s):
        st = s.settings
        st.verbose = False
        st.enable_grad = True
        st.eps_abs = st.eps_duality_gap_abs = self.tol
        st.eps_rel = st.eps_duality_gap_rel = self.tol_rel
        st.iterative_refinement_always_enabled = False                      # no iterative refinement
        st.max_iter = self.max_iter
        st.preconditioner_iter = self.ruiz_iterations

    # ----- slots
    def acquire_slot(self):
        if self.backward_mode == "immediate":
            self._counter += 1
            self._immediate_serial = self._counter
            return 0, self._counter
        return super().acquire_slot()

    def check_slot(self, slot, serial):
        if self.backward_mode == "immediate":
            if serial != self._immediate_serial:
                raise RuntimeError("backward_mode='immediate': another solve ran after this one, its solver state is gone; use 'full_solver_cache' or 'recompute'")
            return
        super().check_slot(slot, serial)

    # ----- forward / backward
    def _prepared(self, P, c, b, h, slot):
        pool = self.backward_mode == "full_solver_cache" and slot is not None
        cur = self._pool[slot] if pool else self._solver
        if cur is None:
            cur = self._new_solver(P, c, b, h)
            if pool:
                self._pool[slot] = cur
            else:
                self._solver = cur
            return cur
        self._update(cur, P, c, b, h)
        return cur

    def solve(self, P, c, b, h, slot=None):
        s = self._prepared(P, c, b, h, slot)
        s.solve()
        info = s.result.info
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
        return wp.to_torch(s.result.x).clone().reshape(self.B, self.ocp.S, self.ocp.d)

    _STATE_FIELDS = ("x", "s_u", "z_u", "s_bu", "z_bu", "s_bl", "z_bl")

    def compact_state(self, slot):
        """Read-only views of the checkpoint stored for ``slot`` (``refactorize`` mode): the fields of ``_STATE_FIELDS``, ``rho``, ``delta`` and ``converged``, for diagnostics and tests."""
        if self.backward_mode != "refactorize" or self._ckpt[slot] is None:
            raise RuntimeError("no compact state: backward_mode='refactorize' and a solve into this slot are required")
        ck = self._ckpt[slot]
        st = {k: wp.to_torch(getattr(ck, k)) for k in self._STATE_FIELDS}
        st.update(rho=wp.to_torch(ck.rho), delta=wp.to_torch(ck.delta), converged=wp.to_torch(ck.status) == Status.CUPIQP_SOLVED.value)
        return st

    def backward(self, P, c, b, h, grad_z, resolve=True, slot=None):
        if self.backward_mode == "refactorize" and slot is not None and not resolve:
            if self._consumed[slot]:
                raise RuntimeError("the stored state of this step was already consumed by a backward pass (higher-order and repeated backward passes are not supported)")
            self._consumed[slot] = True
            ck = self._ckpt[slot]
            if not bool((wp.to_torch(ck.status) == Status.CUPIQP_SOLVED.value).all()):
                return None
            self._update(self._solver, P, c, b, h)                                    # the data of this step (later steps changed them)
            return self._grads(self._solver, grad_z, checkpoint=ck)
        if resolve:
            self.solve(P, c, b, h, slot)
        pool = self.backward_mode == "full_solver_cache" and slot is not None
        converged = self._conv[slot] if pool and not resolve else self.last_converged
        if not bool(converged.all()):
            return None
        s = self._pool[slot] if pool else self._solver
        return self._grads(s, grad_z)


class CupiqpMultistageAdapter(LibraryOcpAdapter):
    name = "cupiqp-multistage"

    def _new_solver(self, P, c, b, h):
        wp.config.log_level = wp.LOG_WARNING
        o = self.ocp
        s = MultistageSolver(dtype=wp.float64)
        self._configure(s)
        W = wp.from_torch
        s.setup(P=(W(P), None), c=W(c), A=(W(o.A_diag), W(o.A_off)), b=W(b), G=(W(o.G_diag), None), h_u=W(h), x_l=W(o.x_l), x_u=W(o.x_u))
        return s

    def _update(self, s, P, c, b, h):
        W = wp.from_torch
        s.update(P=(W(P), None), c=W(c), b=W(b), h_u=W(h))

    def _grads(self, s, grad_z, checkpoint=None):
        o, B = self.ocp, self.B
        cot = wp.from_torch(grad_z.reshape(B, -1).contiguous())
        g = s.backward(grad_x=cot) if checkpoint is None else s.backward_from_state(**checkpoint.fields(), grad_x=cot)
        return (wp.to_torch(g.P_diag).sum(dim=0), wp.to_torch(g.c).clone().reshape(B, o.S, o.d), wp.to_torch(g.b).clone().reshape(B, o.S + 1, 12),
                wp.to_torch(g.h_u).clone().reshape(B, o.S, 10))


def ocp_csr_matrices(ocp):
    """Global sparse matrices of the uncondensed QP with the stage-major variable order ``(x_k, u_k, sigma_k)``: the equalities ``Aeq`` (``12 (N+1)`` rows: x_0 = x0 and the dynamics) and the
    soft rows ``Gs`` (``10 N`` rows of the stages 1..N), as sorted scipy CSR matrices."""
    S, d, N = ocp.S, ocp.d, ocp.N
    Ad, Ao, Gd = ocp.A_diag.cpu().numpy(), ocp.A_off.cpu().numpy(), ocp.G_diag.cpu().numpy()
    Aeq = sps.lil_matrix((12 * S, S * d))
    for k in range(S):
        Aeq[12 * k:12 * k + 12, k * d:(k + 1) * d] = Ad[k]
        if k >= 1:
            Aeq[12 * k:12 * k + 12, (k - 1) * d:k * d] = Ao[k - 1]
    Gs = sps.lil_matrix((10 * N, S * d))
    for k in range(1, S):
        Gs[10 * (k - 1):10 * k, k * d:(k + 1) * d] = Gd[k]
    Aeq, Gs = Aeq.tocsr(), Gs.tocsr()
    Aeq.sort_indices(); Gs.sort_indices()
    return Aeq, Gs


class CupiqpSparseAdapter(LibraryOcpAdapter):
    name = "cupiqp-sparse"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        n = self.ocp.S * self.ocp.d
        self._Aeq, self._Gs = ocp_csr_matrices(self.ocp)
        self._P = sps.diags(np.ones(n)).tocsr()                                         # P of the benchmark QP is diagonal
        self._A_vals = torch.tensor(self._Aeq.data, device=self.device, dtype=torch.float64)
        self._G_vals = torch.tensor(self._Gs.data, device=self.device, dtype=torch.float64)

    @staticmethod
    def _csr(M, values):
        return (M.indptr.astype(np.int32), M.indices.astype(np.int32), values)

    def _vectors(self, P, c, b, h):
        o, B = self.ocp, self.B
        pd = torch.diagonal(P, dim1=-2, dim2=-1).reshape(-1).contiguous()                # (n,)
        return pd, c.reshape(B, -1).contiguous(), b[:, :o.S].reshape(B, -1).contiguous(), h[:, 1:].reshape(B, -1).contiguous()

    def _new_solver(self, P, c, b, h):
        wp.config.log_level = wp.LOG_WARNING
        o = self.ocp
        s = SparseSolver(dtype=wp.float64)
        self._configure(s)
        pd, cc, bb, hh = self._vectors(P, c, b, h)
        W = wp.from_torch
        s.setup(P=self._csr(self._P, W(pd)), c=W(cc), A=self._csr(self._Aeq, W(self._A_vals)), b=W(bb), G=self._csr(self._Gs, W(self._G_vals)), h_u=W(hh), x_l=W(o.x_l.reshape(-1).contiguous()),
                x_u=W(o.x_u.reshape(-1).contiguous()))
        return s

    def _update(self, s, P, c, b, h):
        pd, cc, bb, hh = self._vectors(P, c, b, h)
        W = wp.from_torch
        s.update(P=W(pd), c=W(cc), b=W(bb), h_u=W(hh))

    def _grads(self, s, grad_z, checkpoint=None):
        o, B = self.ocp, self.B
        cot = wp.from_torch(grad_z.reshape(B, -1).contiguous())
        g = s.backward(grad_x=cot) if checkpoint is None else s.backward_from_state(**checkpoint.fields(), grad_x=cot)
        gP = torch.zeros(o.S, o.d, o.d, device=self.device, dtype=torch.float64)
        gP.diagonal(dim1=-2, dim2=-1).copy_(wp.to_torch(g.P.data).sum(dim=0).reshape(o.S, o.d))        # P is diagonal: only the diagonal entries are parameters
        gb = torch.zeros(B, o.S + 1, 12, device=self.device, dtype=torch.float64)
        gb[:, :o.S] = wp.to_torch(g.b).reshape(B, o.S, 12)
        gh = torch.zeros(B, o.S, 10, device=self.device, dtype=torch.float64)
        gh[:, 1:] = wp.to_torch(g.h_u).reshape(B, o.N, 10)
        return gP, wp.to_torch(g.c).clone().reshape(B, o.S, o.d), gb, gh
