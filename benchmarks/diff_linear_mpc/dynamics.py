"""The differentiable nonlinear Crazyflie plant (PyTorch, float64), the model of the notebooks of ``examples/differentiable``.

State ``x = (p, v, eta, omega)``: position, world velocity, roll-pitch-yaw (ZYX) and body angular velocity. Input: four motor thrusts (N), X configuration with motors front-right,
back-right, back-left, front-left. One simulator step is a semi-implicit Euler step of ``dt_sim``; an MPC action is held for ``substeps`` simulator steps (zero-order hold). Nothing is
detached: autograd differentiates through any number of steps.
"""
import math

import torch

from configs import G_ACC, Config


class Crazyflie:
    """Constants as tensors on ``device``; ``step`` and ``step_zoh`` work on batches ``(B, 12)`` and ``(B, 4)``."""

    def __init__(self, cfg: Config, device="cuda", dtype=torch.float64):
        d = cfg.drone
        self.cfg, self.device, self.dtype = cfg, device, dtype
        t = lambda v: torch.tensor(v, device=device, dtype=dtype)
        self.mass, self.dt, self.substeps = d.mass, cfg.timing.dt_sim, cfg.timing.substeps
        self.inertia = t(d.inertia)
        self.f_hover, self.f_max = d.f_hover, d.f_max
        a = d.arm / math.sqrt(2.0)
        self.motor_x, self.motor_y = t([a, -a, -a, a]), t([-a, -a, a, a])
        self.spin = t([-1.0, 1.0, -1.0, 1.0])
        self.k_yaw = d.k_yaw
        self.gravity = t([0.0, 0.0, G_ACC])

    def hover_state(self, batch=None):
        x = torch.zeros(12, device=self.device, dtype=self.dtype)
        return x if batch is None else x.expand(batch, 12).clone()

    def thrust(self, u):
        """Motor thrusts (N) from the normalized deviation ``u`` (f = f_hover (1 + u))."""
        return self.f_hover * (1.0 + u)

    def step(self, S, f):
        """One simulator step. S: (B, 12), f: (B, 4) motor thrusts in newtons."""
        p, v, eta, w = S[:, 0:3], S[:, 3:6], S[:, 6:9], S[:, 9:12]
        phi, th, psi = eta[:, 0], eta[:, 1], eta[:, 2]
        cph, sph, cth, sth = torch.cos(phi), torch.sin(phi), torch.cos(th), torch.sin(th)
        cps, sps = torch.cos(psi), torch.sin(psi)
        thrust_dir = torch.stack([cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth], dim=1)
        acc = thrust_dir * (f.sum(dim=1) / self.mass)[:, None] - self.gravity
        tau = torch.stack([(self.motor_y * f).sum(dim=1), -(self.motor_x * f).sum(dim=1), self.k_yaw * (self.spin * f).sum(dim=1)], dim=1)
        w_new = w + self.dt * (tau - torch.cross(w, self.inertia * w, dim=1)) / self.inertia
        v_new = v + self.dt * acc
        pr, qr, rr = w_new[:, 0], w_new[:, 1], w_new[:, 2]
        eta_dot = torch.stack([pr + sph * sth / cth * qr + cph * sth / cth * rr, cph * qr - sph * rr, (sph * qr + cph * rr) / cth], dim=1)
        return torch.cat([p + self.dt * v_new, v_new, eta + self.dt * eta_dot, w_new], dim=1)

    def step_zoh(self, S, f):
        """``substeps`` simulator steps with the thrusts ``f`` held constant."""
        for _ in range(self.substeps):
            S = self.step(S, f)
        return S
