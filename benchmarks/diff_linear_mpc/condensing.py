"""Dense condensing of the linear MPC into one QP ``min 1/2 z'Pz + q'z  s.t.  G z <= h`` with ``z = (U, s)`` (``4N + 3N`` variables).

Predicted states ``X = (x_1, ..., x_N) = Acal x0 + Bcal U`` (``Acal``: ``12N x 12``, ``Bcal``: ``12N x 4N``, built once). With the diagonal state weights ``Q`` (learned, groups of
``configs.WEIGHT_GROUPS``), the terminal weight ``Q_f = terminal_scale Q`` and ``R = I``:

    1/2 (X - X_ref)' Qbar (X - X_ref) + 1/2 U'U + rho1 1's + 1/2 rho2 |s|^2
      = 1/2 z' P z + q' z + const,        P = blkdiag(Bcal' Qbar Bcal + I, rho2 I),
                                          q[b] = (Bcal' Qbar (Acal x0_b - X_ref_b), rho1 1).

``P`` and ``G`` are shared by the whole batch (``P`` changes with the learned weights, ``G`` never); ``q[b]`` and ``h[b]`` depend on the initial state and the reference preview. Everything is
differentiable with respect to the weights and the state (the constant matrices are cached, nothing is rebuilt in the rollout loop). The state cost of ``x_0`` is a constant and is dropped.
"""
import torch
import torch.nn.functional as F

from configs import WEIGHT_GROUPS, Config
from constraints import GROUPS, RowSpec, soft_row_spec


class CondensedMpc:
    def __init__(self, cfg: Config, A, B, device="cuda", dtype=torch.float64):
        self.cfg, self.device, self.dtype = cfg, device, dtype
        N = cfg.mpc.horizon
        self.N, self.nx, self.nu = N, 12, 4
        self.nU, self.nz = 4 * N, 7 * N
        # prediction matrices
        powers = [torch.eye(12, device=device, dtype=dtype)]
        for _ in range(N):
            powers.append(powers[-1] @ A)
        self.Acal = torch.cat(powers[1:], dim=0)                                       # (12N, 12): block k-1 = A^k
        Bcal = torch.zeros(12 * N, 4 * N, device=device, dtype=dtype)
        for i in range(N):
            for j in range(i + 1):
                Bcal[12 * i:12 * i + 12, 4 * j:4 * j + 4] = powers[i - j] @ B
        self.Bcal = Bcal
        # constraints (constant)
        self.umax = cfg.drone.thrust_to_weight - 1.0                                   # normalized thrust deviation limit; the lower limit is -1
        self.rows: RowSpec = soft_row_spec(cfg, N, device, dtype)
        n_soft = len(self.rows.sign)
        n_act = 2 * self.nU
        n_slack = 3 * N
        self.m = n_act + n_slack + n_soft
        G = torch.zeros(self.m, self.nz, device=device, dtype=dtype)
        eye_u = torch.eye(self.nU, device=device, dtype=dtype)
        G[:self.nU, :self.nU] = eye_u                                                  # u <= umax
        G[self.nU:n_act, :self.nU] = -eye_u                                            # -u <= 1
        G[n_act:n_act + n_slack, self.nU:] = -torch.eye(n_slack, device=device, dtype=dtype)   # -s <= 0
        base = n_act + n_slack
        sel = (self.rows.stage - 1) * 12 + self.rows.state_index                       # row of X of every soft constraint
        G[base:, :self.nU] = self.rows.sign[:, None] * Bcal[sel]
        slack_col = self.nU + self.rows.group * N + (self.rows.stage - 1)
        G[base + torch.arange(n_soft, device=device), slack_col] = -1.0
        self.G = G
        self._sel, self._base, self._n_act, self._n_slack = sel, base, n_act, n_slack
        self.h_const = torch.cat([torch.full((self.nU,), self.umax, device=device, dtype=dtype), torch.ones(self.nU, device=device, dtype=dtype),
                                  torch.zeros(n_slack, device=device, dtype=dtype), self.rows.limit])
        self.h_const[:self.nU] = self.umax
        # cost
        group_index = torch.empty(12, dtype=torch.long)
        for g, (name, idx) in enumerate(WEIGHT_GROUPS.items()):
            group_index[list(idx)] = g
        self.group_index = group_index.to(device)
        q_slack = cfg.constraints.rho1 * torch.ones(3 * N, device=device, dtype=dtype)
        self.q_slack = q_slack
        self.P_slack = cfg.constraints.rho2 * torch.eye(3 * N, device=device, dtype=dtype)
        self.stage_scale = torch.ones(N, device=device, dtype=dtype)
        self.stage_scale[-1] = cfg.mpc.terminal_scale                                  # Q_f = terminal_scale * Q at stage N

    # ------------------------------------------------------------------ learned weights
    def state_weights(self, w):
        """Per-state diagonal of Q from the eight group weights ``w`` (8,): (12,)."""
        return w[self.group_index]

    def qbar(self, w):
        """Diagonal of ``Qbar`` for the stages 1..N: (12N,)."""
        return (self.stage_scale[:, None] * self.state_weights(w)[None]).reshape(-1)

    # ------------------------------------------------------------------ QP data
    def hessian(self, w):
        """Shared ``P`` (nz, nz) for the group weights ``w`` (8,)."""
        PU = (self.Bcal * self.qbar(w)[:, None]).T @ self.Bcal + torch.eye(self.nU, device=self.device, dtype=self.dtype)
        return F.pad(PU, (0, 3 * self.N, 0, 3 * self.N)) + F.pad(self.P_slack, (self.nU, 0, self.nU, 0))

    def qp_data(self, w, x0, ref):
        """The QP of a batch: shared ``P`` (nz, nz) and ``G`` (m, nz); ``q`` (B, nz) and ``h`` (B, m) for the initial states ``x0`` (B, 12) and the reference preview ``ref`` (B, N, 12)."""
        P = self.hessian(w)
        Ax0 = x0 @ self.Acal.T                                                         # (B, 12N) free response
        err = Ax0 - ref.reshape(ref.shape[0], -1)
        qU = (err * self.qbar(w)[None]) @ self.Bcal                                    # (B, 4N)
        q = torch.cat([qU, self.q_slack.expand(x0.shape[0], -1)], dim=1)
        center = torch.where(self.rows.is_altitude[None], ref[:, self.rows.stage - 1, self.rows.state_index], torch.zeros((), device=self.device, dtype=self.dtype))
        h_soft = self.rows.limit[None] - self.rows.sign[None] * (Ax0[:, self._sel] - center)
        h = torch.cat([self.h_const[None, :self._base].expand(x0.shape[0], -1), h_soft], dim=1)
        return P, q, self.G, h

    # ------------------------------------------------------------------ helpers
    def split(self, z):
        """``U`` (B, N, 4) and the slacks (B, 3, N) (groups tilt, rate, altitude) of the decision ``z`` (B, nz)."""
        return z[:, :self.nU].reshape(-1, self.N, 4), z[:, self.nU:].reshape(-1, 3, self.N)

    def predict(self, x0, U):
        """Predicted states ``x_1..x_N`` (B, N, 12) of the condensed model for the inputs ``U`` (B, N, 4)."""
        X = x0 @ self.Acal.T + U.reshape(U.shape[0], -1) @ self.Bcal.T
        return X.reshape(-1, self.N, 12)

    def objective(self, w, x0, ref, z):
        """The condensed objective ``1/2 z'Pz + q'z`` plus its constant, i.e. the full cost ``1/2 (X - X_ref)'Qbar(X - X_ref) + 1/2 |U|^2 + rho1 1's + 1/2 rho2 |s|^2``."""
        P, q, _, _ = self.qp_data(w, x0, ref)
        err = (x0 @ self.Acal.T - ref.reshape(ref.shape[0], -1))
        const = 0.5 * ((err ** 2) * self.qbar(w)[None]).sum(dim=1)
        return 0.5 * torch.einsum("bi,ij,bj->b", z, P, z) + (q * z).sum(dim=1) + const
