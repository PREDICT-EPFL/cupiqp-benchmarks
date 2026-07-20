"""jaxopt BoxOSQP batched solver interface (GPU, JAX, natively batched)."""

import numpy as np
import nvtx
import jax
import jax.numpy as jnp

from typedef import DenseBatchedQPDataHost, BatchedQPResult
from utils import ensure_jax_float64
from .base import BatchedQPSolver, SOLVER_COLORS, _JAXOPT_AVAILABLE


class JaxoptBatchedSolver(BatchedQPSolver):
    """jaxopt BoxOSQP batched solver (GPU, JAX)."""

    @property
    def name(self) -> str:
        return "jaxopt"

    def _prepare_data(self, data: DenseBatchedQPDataHost) -> None:
        if not _JAXOPT_AVAILABLE:
            raise ImportError("jaxopt is required for JaxoptBatchedSolver")
        if not isinstance(data, DenseBatchedQPDataHost):
            raise TypeError("JaxoptBatchedSolver requires dense input "
                            "(DenseBatchedQPDataHost); pass data.to_dense().")
        self._data = data
        B, n, p, m = data.B, data.n, data.p, data.m
        if self.dtype == "float64":
            ensure_jax_float64(True)
        jdtype = jnp.float64 if self.dtype == "float64" else jnp.float32

        self._Ps = jnp.array(data.P, dtype=jdtype)
        self._cs = jnp.array(data.c, dtype=jdtype)

        # BoxOSQP: params_ineq=(A, l, u) for l <= Ax <= u
        # Stack: [A_eq; G; I] with bounds [b,b; h_l,h_u; x_l,x_u]
        A_full_parts = []
        l_full_parts = []
        u_full_parts = []

        if p > 0:
            A_full_parts.append(jnp.array(data.A, dtype=jdtype))
            l_full_parts.append(jnp.array(data.b, dtype=jdtype))
            u_full_parts.append(jnp.array(data.b, dtype=jdtype))  # equality: l = u = b

        if data.G is not None:
            A_full_parts.append(jnp.array(data.G, dtype=jdtype))
            l_full_parts.append(jnp.array(data.h_l, dtype=jdtype) if data.h_l is not None
                                 else jnp.full((B, m), -jnp.inf, dtype=jdtype))
            u_full_parts.append(jnp.array(data.h_u, dtype=jdtype) if data.h_u is not None
                                 else jnp.full((B, m), jnp.inf, dtype=jdtype))

        x_l_jo = (jnp.array(data.x_l, dtype=jdtype) if data.x_l is not None
                  else jnp.full((B, n), -jnp.inf, dtype=jdtype))
        x_u_jo = (jnp.array(data.x_u, dtype=jdtype) if data.x_u is not None
                  else jnp.full((B, n), jnp.inf, dtype=jdtype))

        # Box bounds as identity rows
        I_n = jnp.tile(jnp.eye(n, dtype=jdtype)[None], (B, 1, 1))
        A_full_parts.append(I_n)
        l_full_parts.append(x_l_jo)
        u_full_parts.append(x_u_jo)

        self._A_full = jnp.concatenate(A_full_parts, axis=1)
        self._l_full = jnp.concatenate(l_full_parts, axis=1)
        self._u_full = jnp.concatenate(u_full_parts, axis=1)

    @nvtx.annotate("jaxopt::setup", color=SOLVER_COLORS["jaxopt"])
    def setup(self) -> None:
        from jaxopt import BoxOSQP
        osqp = BoxOSQP(
            maxiter=self.max_iter,
            tol=self.tol_abs,
            jit=True,
            check_primal_dual_infeasability=True,
        )

        def solve_one(Q, c, A, l, u):
            sol = osqp.run(
                params_obj=(Q, c),
                params_ineq=(A, l, u),
            )
            return sol.params.primal[0]  # x

        self._batch_solve = jax.jit(jax.vmap(solve_one, in_axes=(0, 0, 0, 0, 0)))

    @nvtx.annotate("jaxopt::solve", color=SOLVER_COLORS["jaxopt"])
    def solve(self) -> None:
        xs = self._batch_solve(
            self._Ps, self._cs, self._A_full, self._l_full, self._u_full)
        xs.block_until_ready()
        self._last_xs = xs

    def _collect_result(self) -> BatchedQPResult:
        return BatchedQPResult(
            x=np.asarray(self._last_xs),
            setup_time_ms=0, solve_time_ms=0, solve_times_all=[],
            n_optimal=-1,  # BoxOSQP doesn't report per-problem convergence easily
            n_terminated=-1,
            total=self._data.B,
            solver_name=self.name,
            index_nonoptimal=[], index_unterminated=[],
        )


