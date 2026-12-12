"""QPAX (JAX, float64, explicit backend): a vmapped, jitted primal-dual interior-point solver with a custom VJP.

``jax.vmap`` maps over the per-problem ``q`` and ``h`` and shares ``P`` and ``G``; there are no equality constraints (empty ``A``, ``b``). ``solver_tol`` is matched to the tolerance of the
other solvers and the iteration limit to theirs. The gradient of ``qpax.solve_qp_primal`` is that of a relaxed KKT system controlled by ``target_kappa`` (a smoothing of the complementarity
conditions): it is an approximation by design, ``target_kappa`` is set small and the resulting accuracy is measured in the tests. Torch tensors and JAX arrays are exchanged through DLPack
without copies; each call blocks until the JAX result is ready (the adapter's timing is therefore the solver time). Memory: JAX does not preallocate (``XLA_PYTHON_CLIENT_PREALLOCATE=false``).
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax                                         # noqa: E402
import jax.numpy as jnp                            # noqa: E402
import qpax                                        # noqa: E402
from qpax.explicit.diff_qp import diff_qp          # noqa: E402
from qpax.explicit.pdip_relaxed import relax_qp    # noqa: E402
import torch                                       # noqa: E402

from solver_adapters import QpAdapter              # noqa: E402

jax.config.update("jax_enable_x64", True)


class QpaxAdapter(QpAdapter):
    name = "qpax"

    # QPAX floors the slacks and duals at sqrt(eps) = 1.5e-8 before it evaluates its residual (a float32 safeguard that also applies in float64). With the 420 mostly inactive inequality rows of
    # these QPs that floor alone keeps ``|KKT residual|_inf`` above about 1e-5, so QPAX may not report convergence for ``solver_tol`` much below 3e-5 (its iterates are far more accurate); its
    # tolerance is therefore set separately (``SolverConfig.qpax_tol``) and the converged flags of the runs are checked.
    def __init__(self, n, m, batch_size, tol=1e-8, max_iter=100, device="cuda", target_kappa=1e-6, slots=0, tol_rel=None):
        """QPAX has one tolerance (``solver_tol``): ``tol``; ``tol_rel`` is ignored."""
        super().__init__(n, m, batch_size, tol, max_iter, device, slots, tol_rel=tol_rel)
        self.backward_mode = "residual_cache" if slots else "recompute"      # slots > 0: the residuals of the relaxed solution of every solve are kept until its backward pass
        self.target_kappa = target_kappa
        A0, b0 = jnp.zeros((0, n)), jnp.zeros((0,))

        def one(P, q, G, h):
            return qpax.solve_qp_primal(P, q, A0, b0, G, h, solver_tol=tol, target_kappa=target_kappa, max_iter=max_iter)

        def one_full(P, q, G, h):
            x, s, z, y, converged, iters = qpax.solve_qp(P, q, A0, b0, G, h, solver_tol=tol, max_iter=max_iter)
            return x, converged, iters

        def one_fwd(P, q, G, h):
            # the forward rule of qpax.solve_qp_primal: solve, then relax; the residuals are what its backward rule differentiates
            x, s, z, y, converged, iters = qpax.solve_qp(P, q, A0, b0, G, h, solver_tol=tol, max_iter=max_iter)
            xr, sr, zr, yr, _, _ = relax_qp(P, q, A0, b0, G, h, x, s, z, y, solver_tol=tol, target_kappa=target_kappa, max_iter=max_iter)
            return x, converged, iters, (sr, zr, yr, xr)

        def one_bwd(P, q, G, h, res, cot):
            sr, zr, yr, xr = res
            dQ, dq, _, _, _, dh = diff_qp(P, q, A0, b0, G, h, xr, sr, zr, yr, cot)
            return dQ, dq, dh

        self._fwd_stored = jax.jit(jax.vmap(one_fwd, in_axes=(None, 0, None, 0)))

        def bwd_stored(P, q, G, h, res, cot):
            dQ, dq, dh = jax.vmap(one_bwd, in_axes=(None, 0, None, 0, 0, 0))(P, q, G, h, res, cot)
            return dQ.sum(0), dq, dh                   # P is shared: its gradient is summed over the batch

        self._bwd_stored = jax.jit(bwd_stored)
        self._batched = jax.jit(jax.vmap(one, in_axes=(None, 0, None, 0)))
        self._batched_full = jax.jit(jax.vmap(one_full, in_axes=(None, 0, None, 0)))
        self._vjp = jax.jit(lambda P, q, G, h, cot: jax.vjp(lambda P_, q_, h_: self._batched(P_, q_, G, h_), P, q, h)[1](cot))

    @staticmethod
    def _to_jax(t):
        return jax.dlpack.from_dlpack(t.detach().contiguous())

    @staticmethod
    def _to_torch(a):
        a.block_until_ready()
        return torch.from_dlpack(a).clone()

    def solve(self, P, q, G, h, slot=None):
        if slot is not None:                           # differentiable solve: keep the residuals of the relaxed solution for the backward pass
            Pj, qj, Gj, hj = self._to_jax(P), self._to_jax(q), self._to_jax(G), self._to_jax(h)
            x, converged, iters, res = self._fwd_stored(Pj, qj, Gj, hj)
            self.last_converged = self._to_torch(converged).bool()
            self.last_iterations = self._to_torch(iters)
            self._stored[slot] = ((Pj, qj, Gj, hj), res, self.last_converged)
            return self._to_torch(x)
        x, converged, iters = self._batched_full(self._to_jax(P), self._to_jax(q), self._to_jax(G), self._to_jax(h))
        self.last_converged = self._to_torch(converged).bool()
        self.last_iterations = self._to_torch(iters)
        return self._to_torch(x)

    def backward(self, P, q, G, h, grad_z, resolve=True, slot=None):
        if slot is not None and not resolve:
            (Pj, qj, Gj, hj), res, converged = self._stored[slot]
            if not bool(converged.all()):
                return None
            gP, gq, gh = self._bwd_stored(Pj, qj, Gj, hj, res, self._to_jax(grad_z))
            return self._to_torch(gP), self._to_torch(gq), self._to_torch(gh)
        if resolve:
            self.solve(P, q, G, h)
        if not bool(self.last_converged.all()):
            return None
        gP, gq, gh = self._vjp(self._to_jax(P), self._to_jax(q), self._to_jax(G), self._to_jax(h), self._to_jax(grad_z))
        return self._to_torch(gP), self._to_torch(gq), self._to_torch(gh)

    def synchronize(self):
        jax.effects_barrier()
        torch.cuda.synchronize()

    def problem_data(self, P, q, G, h):
        """The arrays exactly as handed to QPAX, as torch tensors (for the data-equality test)."""
        return tuple(self._to_torch(self._to_jax(t)) for t in (P, q, G, h))
