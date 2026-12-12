"""The fixed discrete hover-linearized model ``x_{k+1} = A x_k + B u_k`` of one MPC period, obtained from the Jacobians of the implemented simulator.

The Jacobians ``A_sim`` (12 x 12) and ``B_sim`` (12 x 4) of one simulator step at hover (zero state, thrust deviation zero, so gravity cancels) are computed by autograd in float64; the
input is the normalized deviation ``u`` (``f = f_hover (1 + u)``). One MPC period holds the input for ``substeps`` simulator steps:

    A = A_sim^substeps,    B = sum_{i < substeps} A_sim^i B_sim.

Computed once, detached, and reused for the whole training.
"""
import torch

from configs import Config
from dynamics import Crazyflie


def simulator_jacobians(plant: Crazyflie):
    """One-step Jacobians ``(A_sim, B_sim)`` of the plant at hover, w.r.t. the state and the normalized thrust deviation."""
    x0 = torch.zeros(12, device=plant.device, dtype=plant.dtype)
    u0 = torch.zeros(4, device=plant.device, dtype=plant.dtype)

    def one_step(x, u):
        return plant.step(x[None], plant.thrust(u)[None])[0]

    A_sim, B_sim = torch.autograd.functional.jacobian(one_step, (x0, u0))
    return A_sim, B_sim


def hover_model(cfg: Config, device="cuda", dtype=torch.float64):
    """The discrete model of one MPC period: ``A`` (12, 12) and ``B`` (12, 4), detached float64 tensors."""
    plant = Crazyflie(cfg, device, dtype)
    A_sim, B_sim = simulator_jacobians(plant)
    A = torch.eye(12, device=device, dtype=dtype)
    B = torch.zeros(12, 4, device=device, dtype=dtype)
    for _ in range(cfg.timing.substeps):            # after i steps: A = A_sim^i, B = sum_{j<i} A_sim^j B_sim
        B = B + A @ B_sim
        A = A @ A_sim
    return A.detach(), B.detach()
