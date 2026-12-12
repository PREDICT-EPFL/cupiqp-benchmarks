"""A trusted reference solver for the tests: the QP ``min 1/2 z'Pz + q'z  s.t.  G z <= h`` solved on the CPU by Clarabel through cvxpy (float64)."""
import cvxpy as cp
import numpy as np


def solve_reference(P, q, G, h):
    """One QP (NumPy arrays, ``P`` symmetric PSD); returns ``z``."""
    n = P.shape[0]
    z = cp.Variable(n)
    P = 0.5 * (P + P.T)
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(z, cp.psd_wrap(P)) + q @ z), [G @ z <= h])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    assert prob.status == "optimal", prob.status
    return np.asarray(z.value)


def solve_reference_ocp(ocp, P_diag, c, b, h):
    """One uncondensed OCP-QP of ``ocp.OcpMpc`` (torch tensors of one problem: ``P_diag`` (N+1, d, d), ``c`` (N+1, d), ``b`` (N+2, 12), ``h`` (N+1, 10)) solved by Clarabel; returns ``z`` (N+1, d)."""
    import scipy.sparse as sps
    S, d, N = ocp.S, ocp.d, ocp.N
    n = S * d
    P = sps.block_diag([P_diag[k].cpu().numpy() for k in range(S)]).tocsc()
    Aeq = sps.lil_matrix((12 * S, n))
    Gs = sps.lil_matrix((10 * N, n))
    Ad, Ao, Gd = ocp.A_diag.cpu().numpy(), ocp.A_off.cpu().numpy(), ocp.G_diag.cpu().numpy()
    for k in range(S):
        Aeq[12 * k:12 * k + 12, k * d:(k + 1) * d] = Ad[k]
        if k >= 1:
            Aeq[12 * k:12 * k + 12, (k - 1) * d:k * d] = Ao[k - 1]
    for k in range(1, S):
        Gs[10 * (k - 1):10 * k, k * d:(k + 1) * d] = Gd[k]
    z = cp.Variable(n)
    lo, hi = ocp.x_l.cpu().numpy().reshape(-1), ocp.x_u.cpu().numpy().reshape(-1)
    cons = [Aeq.tocsr() @ z == b[:S].cpu().numpy().reshape(-1), Gs.tocsr() @ z <= h[1:].cpu().numpy().reshape(-1)]
    fin = np.isfinite(lo)
    cons.append(z[np.nonzero(fin)[0]] >= lo[fin])
    fin = np.isfinite(hi)
    cons.append(z[np.nonzero(fin)[0]] <= hi[fin])
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(z, cp.psd_wrap(P)) + c.cpu().numpy().reshape(-1) @ z), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    assert prob.status == "optimal", prob.status
    return np.asarray(z.value).reshape(S, d)
