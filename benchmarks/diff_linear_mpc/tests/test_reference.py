"""The reference: position/velocity/acceleration are consistent (finite differences), periodic, and the attitude/rate references follow from the acceleration."""
import torch

from configs import G_ACC, make_config
from reference import Figure8

CFG = make_config("debug")


def test_velocity_and_acceleration_are_the_derivatives_of_position():
    ref = Figure8(CFG)
    t = torch.linspace(0.0, 8.0, 41, device="cuda", dtype=torch.float64)
    h = 1e-5
    p, v, a = ref.pos_vel_acc(t)
    pp, _, _ = ref.pos_vel_acc(t + h)
    pm, _, _ = ref.pos_vel_acc(t - h)
    _, vp, _ = ref.pos_vel_acc(t + h)
    _, vm, _ = ref.pos_vel_acc(t - h)
    torch.testing.assert_close((pp - pm) / (2 * h), v, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close((vp - vm) / (2 * h), a, rtol=1e-7, atol=1e-8)


def test_reference_is_periodic_and_horizontal():
    ref = Figure8(CFG)
    t = torch.tensor([0.3, 2.2, 6.1], device="cuda", dtype=torch.float64)
    torch.testing.assert_close(ref.state(t), ref.state(t + CFG.reference.period), rtol=1e-9, atol=1e-9)
    assert (ref.state(t)[:, 2] == CFG.reference.altitude).all() and (ref.state(t)[:, 5] == 0).all()


def test_attitude_reference_and_rates():
    ref = Figure8(CFG)
    t = torch.tensor([0.5, 1.7, 4.4], device="cuda", dtype=torch.float64)
    _, _, a = ref.pos_vel_acc(t)
    eta = ref.attitude(t)
    torch.testing.assert_close(eta[:, 1], a[:, 0] / G_ACC)                    # pitch = a_x / g
    torch.testing.assert_close(eta[:, 0], -a[:, 1] / G_ACC)                   # roll = -a_y / g
    h = 1e-4
    rate_fd = (ref.attitude(t + h) - ref.attitude(t - h)) / (2 * h)
    torch.testing.assert_close(ref.state(t)[:, 9:12], rate_fd, rtol=1e-4, atol=1e-6)
