"""The fixed figure-eight reference, its attitude/body-rate reference, and the sampling of batches (phases and initial perturbations).

``p_ref(t) = (A sin(W t), A/2 sin(2 W t), z0)``: analytic position, velocity and acceleration. The attitude reference is the small-angle tilt that produces the horizontal acceleration for zero
yaw, consistent with the simulator (the thrust direction is ``(sin(pitch), -sin(roll), cos(pitch) cos(roll))`` for zero yaw): ``pitch_ref = a_x / g``, ``roll_ref = -a_y / g``. The reference body
rates are a centered finite difference of the attitude reference (the reference is periodic, so the evaluation time is simply wrapped by the analytic functions).
"""
import math

import torch

from configs import G_ACC, Config


class Figure8:
    def __init__(self, cfg: Config, device="cuda", dtype=torch.float64):
        r = cfg.reference
        self.cfg, self.device, self.dtype = r, device, dtype
        self.A, self.W, self.z0, self.yaw, self.fd = r.amplitude, r.omega, r.altitude, r.yaw, r.fd_step
        self.period = r.period

    def pos_vel_acc(self, t):
        """Reference position, velocity and acceleration at times ``t`` (any shape): three tensors ``(*t.shape, 3)``."""
        s = self.W * t
        zero = torch.zeros_like(t)
        p = torch.stack([self.A * torch.sin(s), 0.5 * self.A * torch.sin(2 * s), zero + self.z0], dim=-1)
        v = torch.stack([self.A * self.W * torch.cos(s), self.A * self.W * torch.cos(2 * s), zero], dim=-1)
        a = torch.stack([-self.A * self.W ** 2 * torch.sin(s), -2.0 * self.A * self.W ** 2 * torch.sin(2 * s), zero], dim=-1)
        return p, v, a

    def attitude(self, t):
        """Reference (roll, pitch, yaw) at times ``t``: ``(*t.shape, 3)``."""
        _, _, a = self.pos_vel_acc(t)
        return torch.stack([-a[..., 1] / G_ACC, a[..., 0] / G_ACC, torch.zeros_like(t) + self.yaw], dim=-1)

    def state(self, t):
        """Reference state ``(p, v, eta, omega)`` at times ``t``: ``(*t.shape, 12)``; ``omega`` from a centered finite difference of the attitude (roll and pitch rates, zero yaw rate)."""
        p, v, _ = self.pos_vel_acc(t)
        eta = self.attitude(t)
        omega = (self.attitude(t + self.fd) - self.attitude(t - self.fd)) / (2.0 * self.fd)
        return torch.cat([p, v, eta, omega], dim=-1)

    def window(self, t0, steps, dt):
        """Reference states at ``t0 + k dt`` for ``k = 1..steps``: ``t0`` (B,) -> ``(B, steps, 12)``."""
        t = t0[:, None] + dt * torch.arange(1, steps + 1, device=t0.device, dtype=t0.dtype)[None]
        return self.state(t)


def sample_batch(cfg: Config, B, seed, device="cuda", dtype=torch.float64):
    """A batch of independent rollouts: phases ``tau ~ U(0, T_period)`` on the same figure-eight and initial perturbations around ``x_ref(tau)``.

    Returns ``(tau (B,), x0 (B, 12), dx0 (B, 12))``. Only the phase and the perturbation are random; the generator is seeded so a sample set is reproducible and can be saved.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    pt = cfg.perturbation
    u = lambda *shape: 2.0 * torch.rand(*shape, generator=gen, device=device, dtype=dtype) - 1.0
    tau = cfg.reference.period * torch.rand(B, generator=gen, device=device, dtype=dtype)
    dx0 = torch.zeros(B, 12, device=device, dtype=dtype)
    dx0[:, 0:2] = pt.pos_xy * u(B, 2)
    dx0[:, 2] = pt.pos_z * u(B)
    dx0[:, 3:6] = pt.vel * u(B, 3)
    dx0[:, 6:8] = math.radians(pt.roll_pitch_deg) * u(B, 2)
    dx0[:, 8] = math.radians(pt.yaw_deg) * u(B)
    dx0[:, 9:12] = pt.rate * u(B, 3)
    x_ref = Figure8(cfg, device, dtype).state(tau)
    return tau, x_ref + dx0, dx0
