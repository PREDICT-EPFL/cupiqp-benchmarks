"""Regularized PIQP adjoint of the uncondensed OCP-QP of ``ocp.py`` in Torch, from a compact copy of the final primal-dual point of cuPIQP's multistage or sparse backend.

Setting: ``min 1/2 x'Px + c'x  s.t.  A x = b,  G x <= h,  x_l <= x <= x_u`` with the block structure of ``ocp.OcpMpc`` (stage variables ``w_k = (x_k, u_k, sigma_k)``, ``A`` block bidiagonal
with the dynamics, ``G`` stage-local, bounds on single variables), ``P`` diagonal. With the final regularization ``rho``, ``delta`` of the solve and, for every inequality (the rows of ``G`` and
the finite sides of the bounds), the weight ``D = z / (s + delta z)`` with the slack ``s`` and the dual ``z`` of the final iterate (zero where a bound is infinite), the adjoint of a cotangent
``g = dL/dx`` is ``M [lam_x; lam_y] = -[g; 0]`` with the quasi-definite matrix

    M = [[ H, A' ], [ A, -delta I ]],      H = P + rho I + G' diag(D_G) G + diag(D_bu + D_bl),

the same regularized matrix as in ``cupiqp_adapter`` (there without equalities and bounds), and then

    dL/dc = lam_x,   dL/db = -lam_y,   dL/dh = -D_G (G lam_x),   dL/dP_ii = sum_b lam_x,i x_i      (P is diagonal: the gradient of its diagonal).

``M`` is block tridiagonal in the stages (``w_k`` and the 12 dynamics rows ``y_k``), so it is factorized by a block recursion of small batched Cholesky factorizations (one per stage, in the order
of the stages) instead of a dense factorization of the ``(n + 12 (N+1))``-sized matrix; ``tests/test_ocp_adjoint.py`` compares it with the dense solve. First-order gradients only.
"""
import torch


class OcpAdjoint:
    def __init__(self, ocp, device="cuda", dtype=torch.float64):
        self.ocp, self.S, self.d, self.N = ocp, ocp.S, ocp.d, ocp.N
        self.A = ocp.A_diag.to(device=device, dtype=dtype)               # (S, 12, d)   block row k acts on stage k
        self.C = ocp.A_off.to(device=device, dtype=dtype)                # (S, 12, d)   C[k-1] couples stage k-1 into block row k (k = 1..N)
        self.G = ocp.G_diag.to(device=device, dtype=dtype)               # (S, 10, d)   stage 0 has zero rows
        self.fin_u = torch.isfinite(ocp.x_u)                              # (S, d)
        self.fin_l = torch.isfinite(ocp.x_l)
        self.device, self.dtype = device, dtype
        self.eye12 = torch.eye(12, device=device, dtype=dtype)
        sel = torch.zeros(12, ocp.d, device=device, dtype=dtype)
        sel[:, :12] = self.eye12
        if not bool((self.A == sel).all()):
            raise ValueError("OcpAdjoint assumes that the dynamics rows select the state of their stage: A_k = [I 0 0]")

    # ------------------------------------------------------------------ weights of the final iterate
    def _weights(self, st):
        """``D_G`` (B, S, 10) and the bound weights (B, S, d) of the compact state ``st`` (dict of tensors)."""
        B, S, d = st["x"].shape[0], self.S, self.d
        delta = st["delta"].view(B, 1)
        zu, su = st["z_u"], st["s_u"]
        DG = zu / (su + delta * zu)
        if DG.shape[1] == 10 * (S - 1):                                   # the sparse backend has no rows for stage 0
            DG = torch.cat([torch.zeros(B, 10, device=self.device, dtype=self.dtype), DG], dim=1)
        DG = DG.reshape(B, S, 10)
        den_u = st["s_bu"] + delta * st["z_bu"]
        den_l = st["s_bl"] + delta * st["z_bl"]
        Du = torch.where(self.fin_u.reshape(1, -1), st["z_bu"] / torch.where(den_u == 0, torch.ones_like(den_u), den_u), torch.zeros_like(den_u))
        Dl = torch.where(self.fin_l.reshape(1, -1), st["z_bl"] / torch.where(den_l == 0, torch.ones_like(den_l), den_l), torch.zeros_like(den_l))
        return DG, (Du + Dl).reshape(B, S, d)

    def blocks(self, P_vec, st):
        """The blocks of ``M``: ``H_k`` (B, S, d, d) and the weights ``D_G`` (B, S, 10)."""
        B, S, d = st["x"].shape[0], self.S, self.d
        DG, db = self._weights(st)
        Hdiag = P_vec.reshape(1, S, d) + st["rho"].view(B, 1, 1) + db
        H = torch.einsum("srj,bsr,srl->bsjl", self.G, DG, self.G)
        idx = torch.arange(d, device=self.device)
        H[:, :, idx, idx] += Hdiag
        return H, DG

    def solve(self, H, delta, rhs_w):
        """``M [lam_x; lam_y] = [rhs_w; 0]`` for the blocks ``H`` (B, S, d, d) and ``delta`` (B,); returns ``lam_x`` (B, S, d) and ``lam_y`` (B, S, 12).

        With ``A_k = [I 0 0]`` (the dynamics rows select the state of their stage) the recursion is, with ``N_k = (-T_k)^{-1}`` and ``X_k = (H_k + [N_k 0; 0 0])^{-1}``:
        ``-T_k = delta I + C_k X_{k-1} C_k'`` (``delta I`` for k = 0); forward ``r_y,k = -C_k a_{k-1}``, ``a_k = X_k (r_w,k + [N_k r_y,k; 0])``; backward
        ``lam_x,k = X_k (r_w,k - C_{k+1}' lam_y,k+1 + [N_k r_y,k; 0])``, ``lam_y,k = -N_k (r_y,k - lam_x,k[:12])``."""
        B, S, d = rhs_w.shape
        C = self.C
        dI = delta.view(B, 1, 1) * self.eye12
        N, X, infos = [], [], []
        for k in range(S):
            if k == 0:
                negT = dI
            else:
                negT = torch.baddbmm(dI, C[k - 1] @ X[k - 1], C[k - 1].T.expand(B, d, 12))     # delta I + C X_{k-1} C'
            L = torch.linalg.cholesky_ex(negT)
            N.append(torch.cholesky_inverse(L.L))
            Hh = H[:, k].clone()
            Hh[:, :12, :12] += N[k]                                                            # Schur complement of the dynamics rows
            Lh = torch.linalg.cholesky_ex(Hh)
            X.append(torch.cholesky_inverse(Lh.L))
            infos.append(L.info)
            infos.append(Lh.info)                                                              # checked once after the recursion: no host synchronization inside the loop
        pad = d - 12
        ry = [None] * S                                                                        # forward elimination of the right-hand side (r_y = 0)
        a_prev = None
        for k in range(S):
            if k == 0:
                ry[0] = torch.zeros(B, 12, device=self.device, dtype=self.dtype)
                a_prev = (X[0] @ rhs_w[:, 0, :, None])[..., 0]
            else:
                ry[k] = -(a_prev @ C[k - 1].T)
                rhs = rhs_w[:, k] + torch.nn.functional.pad((N[k] @ ry[k][..., None])[..., 0], (0, pad))
                a_prev = (X[k] @ rhs[..., None])[..., 0]
        lam_x = [None] * S
        lam_y = [None] * S
        b_next = None
        for k in range(S - 1, -1, -1):                                                         # back substitution
            rw = rhs_w[:, k] if k == S - 1 else rhs_w[:, k] - b_next @ C[k]
            rw = rw + torch.nn.functional.pad((N[k] @ ry[k][..., None])[..., 0], (0, pad))
            lam_x[k] = (X[k] @ rw[..., None])[..., 0]
            lam_y[k] = -(N[k] @ (ry[k] - lam_x[k][:, :12])[..., None])[..., 0]
            b_next = lam_y[k]
        failed = torch.stack(infos) != 0
        if bool(failed.any()):
            stage = int(torch.nonzero(failed.any(dim=1))[0]) // 2
            raise RuntimeError(f"adjoint recursion: a diagonal block is not positive definite (first at stage {stage}, for {int(failed.any(dim=0).sum())} of {B} problems)")
        return torch.stack(lam_x, dim=1), torch.stack(lam_y, dim=1)

    # ------------------------------------------------------------------ vector-Jacobian product
    def vjp(self, P_vec, st, grad_z):
        """Gradients ``(gP_diag (S, d, d) summed over the batch (diagonal only), gc (B, S, d), gb (B, S + 1, 12), gh (B, S, 10))`` for the cotangent ``grad_z`` (B, S, d) of the solution."""
        B = grad_z.shape[0]
        H, DG = self.blocks(P_vec, st)
        lam_x, lam_y = self.solve(H, st["delta"], -grad_z)
        x = st["x"].reshape(B, self.S, self.d)
        gP = torch.zeros(self.S, self.d, self.d, device=self.device, dtype=self.dtype)
        gP.diagonal(dim1=-2, dim2=-1).copy_((lam_x * x).sum(dim=0))
        gb = torch.zeros(B, self.S + 1, 12, device=self.device, dtype=self.dtype)
        gb[:, :self.S] = -lam_y
        gh = -DG * torch.einsum("srj,bsj->bsr", self.G, lam_x)
        return gP, lam_x, gb, gh
