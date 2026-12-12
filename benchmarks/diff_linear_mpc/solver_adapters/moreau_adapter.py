"""Moreau (``moreau.torch.Solver``, cuDSS KKT backend on the GPU, float64).

The QP ``min 1/2 z'Pz + q'z  s.t.  G z <= h`` is passed in conic form ``min 1/2 z'Pz + q'z  s.t.  G z + s = h,  s >= 0`` (the nonnegative cone, no equalities), with ``P`` as a full symmetric
and ``G`` as a fully dense CSR pattern. Moreau takes per-problem value arrays, so the shared ``P`` and ``G`` are expanded to ``(B, nnz)`` (the one comparison solver that needs it);
the gradients of the expanded ``P`` are summed back over the batch. ``backward`` re-solves with autograd enabled and differentiates through ``moreau.torch.Solver.solve``.
"""
import numpy as np
import torch

from cuda.pathfinder import load_nvidia_dynamic_lib

from solver_adapters import QpAdapter

load_nvidia_dynamic_lib("cudss")   # Moreau's CUDA extension does not find the cuDSS of the pip wheel by itself
import moreau  # noqa: E402
from moreau.torch import Solver  # noqa: E402


class MoreauAdapter(QpAdapter):
    name = "moreau"

    def __init__(self, n, m, batch_size, tol=1e-8, max_iter=100, device="cuda", equilibrate=False, slots=0, tol_rel=None):
        """``equilibrate``: Moreau's matrix equilibration. The default of the library (on) makes the implicit gradients of these QPs wrong by 50% or more (checked against central finite
        differences); with it off the forward solution is as accurate and the gradient agrees to about 4e-3 relative, at the price of about 22 instead of 13 iterations."""
        super().__init__(n, m, batch_size, tol, max_iter, device, slots, tol_rel=tol_rel)
        self.backward_mode = "autograd_graph_cache" if slots else "recompute"      # slots > 0: the autograd graph of every solve is kept (its saved tensors) until its backward pass
        # IPMSettings(diff_method="smoothed", diff_smoothing_mu=...) is accepted but changes nothing in moreau 0.x here (identical gradients for mu from 1e-10 to 100), so it is not exposed
        ipm = moreau.IPMSettings(direct_solve_method="cudss", tol_gap_abs=tol, tol_gap_rel=self.tol_rel, tol_feas=tol, tol_infeas_abs=tol, tol_infeas_rel=self.tol_rel, tol_ktratio=tol, cudss_ir_steps=0,
                                 equilibrate_enable=equilibrate)
        settings = moreau.Settings(solver="ipm", batch_size=batch_size, auto_tune=False, device="cuda", max_iter=max_iter, enable_grad=True, ipm_settings=ipm)
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32)
        rows_p, cols_p = np.divmod(np.arange(n * n), n)
        rows_a, cols_a = np.divmod(np.arange(m * n), n)
        self._solver = Solver(n=n, m=m, P_row_offsets=i32(np.arange(n + 1) * n), P_col_indices=i32(cols_p), A_row_offsets=i32(np.arange(m + 1) * n), A_col_indices=i32(cols_a),
                              cones=moreau.Cones(num_nonneg_cones=m), settings=settings)

    def _values(self, P, G):
        B = self.B
        return P.reshape(1, -1).expand(B, -1).contiguous(), G.reshape(1, -1).expand(B, -1).contiguous()

    def _status(self):
        st = list(self._solver.info.status)
        self.last_converged = torch.tensor([s == moreau.SolverStatus.Solved for s in st], device=self.device)
        it = np.atleast_1d(np.asarray(self._solver.info.iterations))
        self.last_iterations = torch.as_tensor(it, device=self.device)

    def solve(self, P, q, G, h, slot=None):
        Pv, Gv = self._values(P, G)
        if slot is None:
            with torch.no_grad():
                sol = self._solver.solve(Pv, Gv, q, h)
            self._status()
            return sol.x.clone()
        # a stored solve keeps the autograd graph of Moreau's solve (its saved tensors) until the backward pass
        Pv.requires_grad_(True)
        qq, hh = q.clone().requires_grad_(True), h.clone().requires_grad_(True)
        with torch.enable_grad():
            sol = self._solver.solve(Pv, Gv, qq, hh)
        self._status()
        self._stored[slot] = (sol.x, (Pv, qq, hh), self.last_converged)
        return sol.x.detach().clone()

    def backward(self, P, q, G, h, grad_z, resolve=True, slot=None):
        if slot is not None and not resolve:
            x, inputs, converged = self._stored[slot]
            if not bool(converged.all()):
                return None
            gPv, gq, gh = torch.autograd.grad(x, inputs, grad_z, retain_graph=True)
            return gPv.sum(dim=0).reshape(self.n, self.n), gq, gh
        Pv, Gv = self._values(P, G)
        Pv.requires_grad_(True)
        qq, hh = q.clone().requires_grad_(True), h.clone().requires_grad_(True)
        with torch.enable_grad():
            sol = self._solver.solve(Pv, Gv, qq, hh)
            self._status()
            if not bool(self.last_converged.all()):
                return None
            gPv, gq, gh = torch.autograd.grad(sol.x, (Pv, qq, hh), grad_z)
        return gPv.sum(dim=0).reshape(self.n, self.n), gq, gh

    def problem_data(self, P, q, G, h):
        """The arrays exactly as handed to Moreau (for the data-equality test): dense views of the CSR values and the conic right-hand side."""
        Pv, Gv = self._values(P, G)
        return Pv[0].reshape(self.n, self.n), q, Gv[0].reshape(self.m, self.n), h
