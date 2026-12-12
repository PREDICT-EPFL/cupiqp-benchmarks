"""Hard motor limits, soft state constraints and slack sign conventions, with a trusted CPU solver."""
import numpy as np
import torch

from tests.common import make_problem
from tests.reference_qp import solve_reference


def test_hard_motor_limits_hold_in_the_solution():
    # a large initial altitude error (5 m below the reference) makes the motors saturate
    cfg, A, Bm, mpc, x0, window, w = make_problem(B=2, weights=(3e3, 3e3, 1e3, 1e3, 1e3, 1e2, 1e2, 1e1))
    x0 = x0.clone(); x0[:, 2] -= 5.0
    P, q, G, h = (t.cpu().numpy() for t in mpc.qp_data(w, x0, window))
    for b in range(2):
        z = solve_reference(P, q[b], G, h[b])
        U = z[:mpc.nU]
        assert U.max() <= mpc.umax + 1e-8 and U.min() >= -1.0 - 1e-8
        assert (U >= mpc.umax - 1e-6).any() or (U <= -1.0 + 1e-6).any(), "the test case should saturate a motor"


def test_slacks_are_nonnegative_and_equal_the_violation():
    cfg, A, Bm, mpc, x0, window, w = make_problem(B=1)
    x0 = x0.clone()
    x0[:, 6] = 0.7                                         # roll beyond the 0.45 rad limit: the first predicted stage cannot satisfy it without a slack
    P, q, G, h = (t.cpu().numpy() for t in mpc.qp_data(w, x0, window))
    z = solve_reference(P, q[0], G, h[0])
    U, s = (t.cpu().numpy() for t in mpc.split(torch.tensor(z, device="cuda")[None]))
    s = s[0]
    X = mpc.predict(x0, torch.tensor(U, device="cuda")).cpu().numpy()[0]
    assert (s >= -1e-9).all()
    for k in range(mpc.N):                                  # each slack covers its group's worst violation at that stage (or is zero)
        tilt_violation = max(abs(X[k, 6]), abs(X[k, 7])) - cfg.constraints.tilt
        rate_violation = max(abs(X[k, 9]), abs(X[k, 10])) - cfg.constraints.rate
        alt_violation = abs(X[k, 2] - window[0, k, 2].item()) - cfg.constraints.altitude
        for g, viol in enumerate((tilt_violation, rate_violation, alt_violation)):
            assert s[g, k] >= max(viol, 0.0) - 1e-7                                  # the slack relaxes at least the violation
            assert s[g, k] <= max(viol, 0.0) + 1e-6                                  # and only if it is needed (the penalty is linear, so it is tight)
    assert s[0, 0] > 0.0 and s[0].sum() > 0.1              # the tilt slack of the first stage is active in this case
    assert s[2].max() < 1e-6                                # nothing violates the altitude limit


def test_state_inside_the_limits_has_zero_slack():
    cfg, A, Bm, mpc, x0, window, w = make_problem(B=1)
    P, q, G, h = (t.cpu().numpy() for t in mpc.qp_data(w, x0, window))
    z = solve_reference(P, q[0], G, h[0])
    assert np.abs(z[mpc.nU:]).max() < 1e-7
