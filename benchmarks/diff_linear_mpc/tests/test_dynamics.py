"""Hover equilibrium of the nonlinear plant, and the sign convention of the reference tilt."""
import pytest
import torch

from configs import make_config
from dynamics import Crazyflie
from reference import Figure8, sample_batch

CFG = make_config("debug")


def test_hover_is_an_equilibrium():
    plant = Crazyflie(CFG)
    x = plant.hover_state(3)
    f = plant.thrust(torch.zeros(3, 4, device="cuda", dtype=torch.float64))
    for _ in range(100):
        x = plant.step_zoh(x, f)
    assert x.abs().max().item() < 1e-12


def test_thrust_maps_to_the_requested_horizontal_acceleration():
    """The reference tilt (pitch = a_x / g, roll = -a_y / g) accelerates the plant in the requested direction, to first order."""
    plant, ref = Crazyflie(CFG), Figure8(CFG)
    t = torch.tensor([0.37, 1.9, 3.3, 5.8], device="cuda", dtype=torch.float64)
    _, _, a = ref.pos_vel_acc(t)
    eta = ref.attitude(t)
    x = plant.hover_state(len(t))
    x[:, 6:9] = eta
    f = torch.full((len(t), 4), plant.f_hover, device="cuda", dtype=torch.float64) / torch.cos(eta[:, 0:1]) / torch.cos(eta[:, 1:2])   # vertical thrust balances gravity
    x1 = plant.step(x, f)
    a_sim = (x1[:, 3:6] - x[:, 3:6]) / plant.dt
    # the reference tilt is the small-angle one (tan(0.5 rad) / 0.5 = 1.09): direction exact, magnitude within the 12% of that approximation at the largest reference tilt (0.50 rad)
    assert (a_sim[:, 0] * a[:, 0] > 0).all() and (a_sim[:, 1] * a[:, 1] > 0).all()
    torch.testing.assert_close(a_sim[:, 0:2], a[:, 0:2], rtol=0.12, atol=0.02)


def test_batch_members_share_the_plant_and_differ_only_in_phase_and_perturbation():
    tau, x0, dx0 = sample_batch(CFG, 8, seed=1)
    tau2, x02, _ = sample_batch(CFG, 8, seed=1)
    torch.testing.assert_close(x0, x02)                                       # reproducible
    tau3, x03, _ = sample_batch(CFG, 8, seed=2)
    assert not torch.allclose(tau, tau3)
    assert (tau >= 0).all() and (tau <= CFG.reference.period).all()
    assert dx0[:, 0:2].abs().max() <= CFG.perturbation.pos_xy + 1e-12
