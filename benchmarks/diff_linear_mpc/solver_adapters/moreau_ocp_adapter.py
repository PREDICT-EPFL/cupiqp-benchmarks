"""Moreau (``moreau.torch.Solver``, IPM with cuDSS, float64) on the sparse uncondensed OCP-QP of ``ocp.py``, in Moreau's conic form ``min 1/2 x'Px + q'x  s.t.  A x + s = b, s in K``.

Rows of ``A``: the dynamics (``12 (N+1)`` rows, zero cone), then the soft rows of the stages 1..N (``10 N``), the motor bounds ``u <= umax`` and ``-u <= 1`` and the slack bounds ``-sigma <= 0`` of every
stage (nonnegative cone). ``P`` is diagonal. The data tuple, the solution and the gradients are those of ``ocp_adapters`` (``P_diag`` summed over the batch). Its equilibration is off (with it on the implicit gradients of these QPs are
wrong by tens of percent). ``slots > 0`` keeps the autograd graph of every solve (its saved tensors) until the backward pass instead of re-solving.
"""
import numpy as np
import scipy.sparse as sps
import torch
from cuda.pathfinder import load_nvidia_dynamic_lib

load_nvidia_dynamic_lib("cudss")   # Moreau's CUDA extension does not find the cuDSS of the pip wheel by itself
import moreau  # noqa: E402
from moreau.torch import Solver  # noqa: E402

from solver_adapters import QpAdapter
from solver_adapters.ocp_adapters import ocp_csr_matrices


class MoreauOcpAdapter(QpAdapter):
    name = "moreau"

    def __init__(self, ocp, batch_size, tol=1e-8, max_iter=100, device="cuda", equilibrate=False, slots=0, tol_rel=None):
        n = ocp.S * ocp.d
        super().__init__(n, 0, batch_size, tol, max_iter, device, slots, tol_rel=tol_rel)
        self.ocp = ocp
        self.formulation, self.grad_positions = "ocp", (0, 1, 2, 3)
        self.backward_mode = "autograd_graph_cache" if slots else "recompute"
        S, d, N = ocp.S, ocp.d, ocp.N
        Aeq, Gs = ocp_csr_matrices(ocp)
        # bound rows: u <= umax, -u <= 1 (stage-wise), -sigma <= 0
        ju = np.array([k * d + 12 + i for k in range(S) for i in range(4)])
        js = np.array([k * d + 16 + i for k in range(S) for i in range(3)])
        rows_u, rows_s = np.arange(len(ju)), np.arange(len(js))
        Bu = sps.csr_matrix((np.ones(len(ju)), (rows_u, ju)), shape=(len(ju), n))
        Bs = sps.csr_matrix((-np.ones(len(js)), (rows_s, js)), shape=(len(js), n))
        M = sps.vstack([Aeq, Gs, Bu, -Bu, Bs]).tocsr()
        M.sort_indices()
        self._m_eq, self._m_soft = Aeq.shape[0], Gs.shape[0]
        self._b_bounds = torch.cat([torch.full((len(ju),), ocp.umax), torch.ones(len(ju)), torch.zeros(len(js))]).to(device=device, dtype=torch.float64)
        self._m = M.shape[0]
        self._A_vals = torch.tensor(M.data, device=device, dtype=torch.float64).reshape(1, -1).expand(batch_size, -1).contiguous()
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32)
        ipm = moreau.IPMSettings(direct_solve_method="cudss", tol_gap_abs=tol, tol_gap_rel=self.tol_rel, tol_feas=tol, tol_infeas_abs=tol, tol_infeas_rel=self.tol_rel, tol_ktratio=tol, cudss_ir_steps=0,
                                 equilibrate_enable=equilibrate)
        settings = moreau.Settings(solver="ipm", batch_size=batch_size, auto_tune=False, device="cuda", max_iter=max_iter, enable_grad=True, ipm_settings=ipm)
        idx = np.arange(n + 1)
        self._solver = Solver(n=n, m=self._m, P_row_offsets=i32(idx), P_col_indices=i32(np.arange(n)), A_row_offsets=i32(M.indptr), A_col_indices=i32(M.indices),
                              cones=moreau.Cones(num_zero_cones=self._m_eq, num_nonneg_cones=self._m - self._m_eq), settings=settings)

    def _status(self):
        st = list(self._solver.info.status)
        self.last_converged = torch.tensor([s == moreau.SolverStatus.Solved for s in st], device=self.device)
        self.last_iterations = torch.as_tensor(np.atleast_1d(np.asarray(self._solver.info.iterations)), device=self.device)

    def _inputs(self, P, c, b, h):
        o, B = self.ocp, self.B
        Pv = torch.diagonal(P, dim1=-2, dim2=-1).reshape(1, -1).expand(B, -1).contiguous()
        q = c.reshape(B, -1)
        bb = torch.cat([b[:, :o.S].reshape(B, -1), h[:, 1:].reshape(B, -1), self._b_bounds.expand(B, -1)], dim=1)
        return Pv, q, bb

    def solve(self, P, c, b, h, slot=None):
        o, B = self.ocp, self.B
        Pv, q, bb = self._inputs(P, c, b, h)
        if slot is None:
            with torch.no_grad():
                sol = self._solver.solve(Pv, self._A_vals, q, bb)
            self._status()
            return sol.x.clone().reshape(B, o.S, o.d)
        Pv, q, bb = Pv.clone().requires_grad_(True), q.clone().requires_grad_(True), bb.clone().requires_grad_(True)
        with torch.enable_grad():
            sol = self._solver.solve(Pv, self._A_vals, q, bb)
        self._status()
        self._stored[slot] = (sol.x, (Pv, q, bb), self.last_converged)
        return sol.x.detach().clone().reshape(B, o.S, o.d)

    def _gradients(self, x, inputs, grad_z):
        o, B = self.ocp, self.B
        gPv, gq, gbb = torch.autograd.grad(x, inputs, grad_z.reshape(B, -1).contiguous(), retain_graph=True)
        gP = torch.zeros(o.S, o.d, o.d, device=self.device, dtype=torch.float64)
        gP.diagonal(dim1=-2, dim2=-1).copy_(gPv.sum(dim=0).reshape(o.S, o.d))
        gb = torch.zeros(B, o.S + 1, 12, device=self.device, dtype=torch.float64)
        gb[:, :o.S] = gbb[:, :self._m_eq].reshape(B, o.S, 12)
        gh = torch.zeros(B, o.S, 10, device=self.device, dtype=torch.float64)
        gh[:, 1:] = gbb[:, self._m_eq:self._m_eq + self._m_soft].reshape(B, o.N, 10)
        return gP, gq.reshape(B, o.S, o.d), gb, gh

    def backward(self, P, c, b, h, grad_z, resolve=True, slot=None):
        if slot is not None and not resolve:
            x, inputs, converged = self._stored[slot]
            if not bool(converged.all()):
                return None
            return self._gradients(x, inputs, grad_z)
        Pv, q, bb = (t.clone().requires_grad_(True) for t in self._inputs(P, c, b, h))
        with torch.enable_grad():
            sol = self._solver.solve(Pv, self._A_vals, q, bb)
            self._status()
            if not bool(self.last_converged.all()):
                return None
            return self._gradients(sol.x, (Pv, q, bb), grad_z)
