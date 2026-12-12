"""The fixed outer loss and the evaluation metrics of a closed-loop step; independent of the learned MPC weights.

Per rollout step ``k`` (state ``x_{k+1}`` after the zero-order-hold action ``u_k``, reference at the same time):

    w_pos |p - p_ref|^2 + w_vel |v - v_ref|^2 + w_att |(roll, pitch) - (roll, pitch)_ref|^2 + w_effort |u_k|^2 + w_rate |u_k - u_{k-1}|^2 + w_violation * violation^2,

where ``violation`` is the sum of the squared hinge violations of the *physical* soft limits (tilt, body rates, altitude band) of the actual state. The loss is the mean over batch and time.
"""
import torch

from configs import Config


def step_terms(cfg: Config, x, x_ref, u, u_prev):
    """Per-problem terms of one step; every entry has shape (B,)."""
    c = cfg.constraints
    pos = ((x[:, 0:3] - x_ref[:, 0:3]) ** 2).sum(1)
    vel = ((x[:, 3:6] - x_ref[:, 3:6]) ** 2).sum(1)
    att = ((x[:, 6:8] - x_ref[:, 6:8]) ** 2).sum(1)
    effort = (u ** 2).sum(1)
    rate = ((u - u_prev) ** 2).sum(1)
    relu = torch.relu
    viol_tilt = (relu(x[:, 6:8].abs() - c.tilt) ** 2).sum(1)
    viol_rate = (relu(x[:, 9:11].abs() - c.rate) ** 2).sum(1)
    viol_alt = relu((x[:, 2] - x_ref[:, 2]).abs() - c.altitude) ** 2
    return dict(pos=pos, vel=vel, att=att, effort=effort, rate=rate, viol_tilt=viol_tilt, viol_rate=viol_rate, viol_alt=viol_alt)


def weighted(cfg: Config, t):
    L = cfg.loss
    return (L.w_pos * t["pos"] + L.w_vel * t["vel"] + L.w_att * t["att"] + L.w_effort * t["effort"] + L.w_rate * t["rate"]
            + L.w_violation * (t["viol_tilt"] + t["viol_rate"] + t["viol_alt"]))
