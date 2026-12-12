"""The hover-linearized discrete model against the nonlinear simulator."""
import torch

from configs import make_config
from dynamics import Crazyflie
from linearization import hover_model, simulator_jacobians

CFG = make_config("debug")


def test_linear_model_matches_the_nonlinear_simulator_to_first_order():
    plant = Crazyflie(CFG)
    A, B = hover_model(CFG)
    gen = torch.Generator(device="cuda"); gen.manual_seed(0)
    d = torch.randn(12, device="cuda", dtype=torch.float64, generator=gen)
    e = torch.randn(4, device="cuda", dtype=torch.float64, generator=gen)
    d[0:3] = 0.0                                                      # position offsets are exact; keep the test about the dynamics
    errors = []
    for eps in (1e-2, 1e-3, 1e-4):
        x1 = plant.step_zoh((eps * d)[None], plant.thrust(eps * e)[None])[0]
        errors.append((x1 - (A @ (eps * d) + B @ (eps * e))).abs().max().item())
    # first-order agreement: the error shrinks quadratically (factor ~100 per decade), and is tiny compared with the response itself
    assert errors[1] < errors[0] / 50 and errors[2] < errors[1] / 50, errors
    assert errors[2] < 1e-3 * (A @ (1e-4 * d) + B @ (1e-4 * e)).abs().max().item()


def test_composition_of_five_steps_and_position_invariance():
    plant = Crazyflie(CFG)
    A_sim, B_sim = simulator_jacobians(plant)
    A, B = hover_model(CFG)
    torch.testing.assert_close(A, torch.linalg.matrix_power(A_sim, 5), rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(B, sum(torch.linalg.matrix_power(A_sim, i) @ B_sim for i in range(5)), rtol=1e-12, atol=1e-14)
    assert A[:, 0:3].abs().max().item() == 0.0 or torch.allclose(A[3:, 0:3], torch.zeros_like(A[3:, 0:3]))       # nothing depends on the absolute position
    assert (A[0:3, 0:3] == torch.eye(3, device="cuda", dtype=torch.float64)).all()
    # gravity is cancelled at the hover thrust: zero input leaves hover unchanged
    x = torch.zeros(12, device="cuda", dtype=torch.float64)
    torch.testing.assert_close(A @ x, x)
