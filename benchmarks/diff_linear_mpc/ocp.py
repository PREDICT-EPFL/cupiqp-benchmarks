"""Uncondensed (stage-wise) form of the linear MPC of ``condensing.py``: the same optimal control problem with the predicted states as decision variables.

Stage ``k = 0..N`` has the variables ``w_k = (x_k (12), u_k (4), sigma_k (3))`` (``d = 19``), the group slacks of the soft state constraints included (tilt, rate, altitude). ``u_N`` and
``sigma_0`` are padding that the cost pins to zero, so that all ``N + 1`` stages have the same size as the multistage backend requires:

    min  sum_{k=1..N} 1/2 (x_k - xref_k)' Q_k (x_k - xref_k) + sum_{k=0..N-1} 1/2 |u_k|^2 + sum_{k=1..N} (rho1 1'sigma_k + 1/2 rho2 |sigma_k|^2)  (+ 1/2 |u_N|^2, + the same slack cost at k = 0)
    s.t. x_0 = x0,   x_{k+1} = A x_k + B u_k,
         -1 <= u_k <= umax,   sigma_k >= 0,
         sign * x_k[i] - sigma_k[group(i)] <= limit + sign * center_k      (10 soft rows, stages k = 1..N; stage 0 has zero rows with the right-hand side 1)

``Q_k`` is the diagonal state weight of ``condensing.py`` (terminal weight ``terminal_scale * Q`` at stage ``N``). The solution is that of the condensed QP: the first input ``u_0`` and the
slacks coincide (``tests/test_ocp.py``). Data layout (the arguments of the multistage backend):

    P_diag (N+1, d, d)      shared by the batch, depends on the learned weights (block diagonal: no off-diagonal blocks)
    c      (B, N+1, d)      per problem: -Q xref_k and the linear slack cost
    A_diag, A_off (N+1, 12, d)  constant dynamics (block row k = 1..N: x_k - A x_{k-1} - B u_{k-1}; block row 0: x_0; block row N+1: the trivial rows 0 = 0 that the layout of the
                            multistage backend adds, ``A_off[N] = 0``)
    b      (B, N+2, 12)     per problem: x0 in block row 0, zeros below
    G_diag (N+1, 10, d)     constant stage-local soft rows;   h (B, N+1, 10) per problem
    x_l, x_u (N+1, d)       constant bounds: motor limits on u, sigma >= 0

Everything per problem is differentiable with respect to the learned weights and the state ``x0`` (nothing is rebuilt in the rollout loop except by tensor operations of the autograd graph).
"""
import torch

from condensing import CondensedMpc
from configs import WEIGHT_GROUPS, Config
from constraints import soft_row_spec

NX, NU, NS = 12, 4, 3
D = NX + NU + NS
R_SOFT = 10                                      # soft rows per stage: five (group, state) pairs, two signs each


class OcpMpc:
    """The uncondensed QP of the benchmark MPC, built from the hover model ``A``, ``B`` of the condensed one."""

    def __init__(self, cfg: Config, A, B, device="cuda", dtype=torch.float64):
        self.cfg, self.device, self.dtype = cfg, device, dtype
        N = cfg.mpc.horizon
        self.N, self.S, self.d, self.nx, self.nu, self.ns = N, N + 1, D, NX, NU, NS
        self.umax = cfg.drone.thrust_to_weight - 1.0
        self.A, self.B = A, B
        rows = soft_row_spec(cfg, N, device, dtype)
        self.rows = rows
        opts = dict(device=device, dtype=dtype)
        S = N + 1
        # constant dynamics blocks
        eye = torch.eye(NX, **opts)
        self.A_diag = torch.zeros(S, NX, D, **opts)
        self.A_diag[:, :, :NX] = eye
        self.A_off = torch.zeros(S, NX, D, **opts)                                    # A_off[k] acts on stage k in block row k + 1; the last one stays zero (trivial rows)
        self.A_off[:N, :, :NX] = -A
        self.A_off[:N, :, NX:NX + NU] = -B
        # soft rows of stage 1..N: five (group, state) pairs, two signs
        r10 = rows.stage[:R_SOFT]
        assert (r10 == 1).all() and len(rows.sign) == N * R_SOFT
        self.G_diag = torch.zeros(S, R_SOFT, D, **opts)
        self._sign = rows.sign[:R_SOFT].clone()                                      # (10,)
        self._state_index = rows.state_index[:R_SOFT].clone()
        self._group = rows.group[:R_SOFT].clone()
        self._limit = rows.limit[:R_SOFT].clone()
        self._is_alt = rows.is_altitude[:R_SOFT].clone()
        ar = torch.arange(R_SOFT, device=device)
        for k in range(1, S):
            self.G_diag[k, ar, self._state_index] = self._sign
            self.G_diag[k, ar, NX + NU + self._group] = -1.0
        # bounds
        inf = float("inf")
        self.x_l = torch.zeros(S, D, **opts)
        self.x_u = torch.zeros(S, D, **opts)
        self.x_l[:, :NX], self.x_u[:, :NX] = -inf, inf
        self.x_l[:, NX:NX + NU], self.x_u[:, NX:NX + NU] = -1.0, self.umax
        self.x_l[:, NX + NU:], self.x_u[:, NX + NU:] = 0.0, inf
        # cost
        group_index = torch.empty(12, dtype=torch.long)
        for g, (name, idx) in enumerate(WEIGHT_GROUPS.items()):
            group_index[list(idx)] = g
        self.group_index = group_index.to(device)
        self.stage_scale = torch.ones(S, **opts)
        self.stage_scale[0] = 0.0                                                     # x_0 is data: no state cost
        self.stage_scale[N] = cfg.mpc.terminal_scale
        self.P_const = torch.zeros(S, D, D, **opts)
        ar_u = torch.arange(NX, NX + NU, device=device)
        ar_s = torch.arange(NX + NU, D, device=device)
        self.P_const[:, ar_u, ar_u] = 1.0                                            # R = I (also the padding u_N)
        self.P_const[:, ar_s, ar_s] = cfg.constraints.rho2
        self.c_const = torch.zeros(D, **opts)
        self.c_const[NX + NU:] = cfg.constraints.rho1

    # ------------------------------------------------------------------ data of a batch
    def state_weights(self, w):
        return w[self.group_index]

    def p_diag(self, w):
        """Shared block-diagonal Hessian (N+1, d, d) for the group weights ``w`` (8,)."""
        qdiag = self.stage_scale[:, None] * self.state_weights(w)[None]               # (S, 12)
        P = self.P_const.clone()
        ar = torch.arange(NX, device=self.device)
        P[:, ar, ar] = qdiag
        return P

    def qp_data(self, w, x0, ref):
        """``(P_diag, c, b, h)`` of the batch: the initial states ``x0`` (B, 12) and the reference preview ``ref`` (B, N, 12) (``ref[:, k-1]`` is the reference of stage ``k``)."""
        Bt = x0.shape[0]
        P = self.p_diag(w)
        qref = self.stage_scale[None, 1:, None] * self.state_weights(w)[None, None] * ref                # (B, N, 12)
        c = torch.zeros(Bt, self.S, D, device=self.device, dtype=self.dtype) + self.c_const
        c = torch.cat([c[:, :1], c[:, 1:] - torch.nn.functional.pad(qref, (0, D - NX))], dim=1)
        b = torch.cat([x0[:, None, :], torch.zeros(Bt, self.N + 1, NX, device=self.device, dtype=self.dtype)], dim=1)
        center = torch.where(self._is_alt[None, None], ref[:, :, self._state_index], torch.zeros((), device=self.device, dtype=self.dtype))     # (B, N, 10)
        h_soft = self._limit[None, None] + self._sign[None, None] * center
        h = torch.cat([torch.ones(Bt, 1, R_SOFT, device=self.device, dtype=self.dtype), h_soft], dim=1)
        return P, c, b, h

    # ------------------------------------------------------------------ helpers
    def first_input(self, z):
        """The first action ``u_0`` (B, 4) of the plan ``z`` (B, N+1, d)."""
        return z[:, 0, NX:NX + NU]

    def split(self, z):
        """States (B, N+1, 12), inputs (B, N+1, 4) and slacks (B, N+1, 3) of ``z`` (B, N+1, d)."""
        return z[..., :NX], z[..., NX:NX + NU], z[..., NX + NU:]

    def to_condensed(self, z):
        """The condensed decision ``(U, s)`` (B, 7N) of ``z``: inputs of stages 0..N-1 stage-major, slacks group-major."""
        _, u, s = self.split(z)
        U = u[:, :self.N].reshape(z.shape[0], -1)
        sl = s[:, 1:].transpose(1, 2).reshape(z.shape[0], -1)                         # (B, 3, N) -> group-major
        return torch.cat([U, sl], dim=1)

    def row_slack(self, z, h):
        """Slack of the soft rows ``h - (G w)`` (B, N+1, 10) and of the motor bounds (B, N+1, 8) (both >= 0 when satisfied), for the activity statistics of the evaluation."""
        w = z
        soft = h - torch.einsum("srj,bsj->bsr", self.G_diag, w)
        _, u, _ = self.split(z)
        motor = torch.cat([self.umax - u, u + 1.0], dim=-1)
        return soft, motor

    @staticmethod
    def from_condensed(mpc: CondensedMpc):
        return OcpMpc(mpc.cfg, mpc.Acal[:12], mpc.Bcal[:12, :4], mpc.device, mpc.dtype)
