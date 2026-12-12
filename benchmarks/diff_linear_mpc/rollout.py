"""Closed-loop batched MPC rollouts: gather states, build the condensed QPs, one batched solve per control step, apply the first action, advance the nonlinear plant five steps.

The whole rollout is differentiable (nothing is detached between MPC steps); ``record=True`` additionally stores trajectories and constraint statistics (detached, for evaluation). No
external clamp is applied to the motor commands: the hard limits are rows of the QP, and the largest violation of them is reported as a metric.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from condensing import CondensedMpc
from ocp import OcpMpc
from configs import Config
from dynamics import Crazyflie
from linearization import hover_model
from losses import step_terms, weighted
from reference import Figure8
from solver_adapters import qp_layer


def softplus_inverse(y):
    return torch.log(torch.expm1(y))


class MpcWeights(torch.nn.Module):
    """The eight learned cost-weight groups: ``w = floor + scale * softplus(theta)`` (positive); the motor-effort weight is fixed to one.

    ``scale`` is the typical magnitude of each group (``cfg.mpc.weight_scale``), so that Adam's step size means the same relative change for weights that span three orders of magnitude (with a
    plain ``softplus(theta)`` a weight of 30 would need ``theta = 30`` and barely move); ``theta`` starts at the value that gives ``cfg.mpc.init_weights``.
    """

    def __init__(self, cfg: Config, device="cuda", dtype=torch.float64):
        super().__init__()
        w0 = torch.tensor(cfg.mpc.init_weights, device=device, dtype=dtype)
        self.floor = cfg.mpc.weight_floor
        self.scale = torch.tensor(cfg.mpc.weight_scale, device=device, dtype=dtype) - self.floor
        self.theta = torch.nn.Parameter(softplus_inverse((w0 - self.floor) / self.scale))

    def weights_from(self, theta):
        return self.floor + self.scale * F.softplus(theta)

    def forward(self):
        return self.weights_from(self.theta)


@dataclass
class Setup:
    """Constant objects of an experiment: plant, reference, condensed MPC (all cached once)."""
    cfg: Config
    plant: Crazyflie
    ref: Figure8
    mpc: CondensedMpc
    ocp: OcpMpc


def make_setup(cfg: Config, device="cuda", dtype=torch.float64) -> Setup:
    A, B = hover_model(cfg, device, dtype)
    return Setup(cfg, Crazyflie(cfg, device, dtype), Figure8(cfg, device, dtype), CondensedMpc(cfg, A, B, device, dtype), OcpMpc(cfg, A, B, device, dtype))


def run_rollout(setup: Setup, adapter, w, tau, x0, steps, record=False):
    """Fly the batch ``(tau, x0)`` for ``steps`` MPC steps; returns ``(loss, info)`` with ``loss`` the differentiable scalar (mean over batch and time).

    ``info`` always holds the detached mean of every loss term; with ``record`` also trajectories ``x`` (steps + 1, B, 12), ``ref`` (steps + 1, B, 12), applied inputs ``u`` (steps, B, 4) and
    per-step constraint statistics.
    """
    cfg, plant, ref, mpc = setup.cfg, setup.plant, setup.ref, setup.mpc
    dt = cfg.timing.dt_mpc
    adapter.begin_rollout()
    uncondensed = adapter.formulation == "ocp"
    x = x0
    B = x0.shape[0]
    u_prev = torch.zeros(B, 4, device=x0.device, dtype=x0.dtype)
    total = x0.new_zeros(())
    terms_sum = None
    traj, refs, us, act_hard, act_soft, act_first, slack_mag, slack_on, unconverged, iters = [x0.detach()], [ref.state(tau).detach()], [], [], [], [], [], [], [], []
    for k in range(steps):
        t0 = tau + k * dt
        window = ref.window(t0, mpc.N, dt)                               # (B, N, 12): x_ref at the N steps of the preview
        if uncondensed:
            data = setup.ocp.qp_data(w, x, window)                      # (P_diag, c, b, h)
            z = qp_layer(adapter, *data)                                  # (B, N+1, d)
            u = setup.ocp.first_input(z)                                  # first action of the plan
        else:
            P, q, G, h = mpc.qp_data(w, x, window)
            z = qp_layer(adapter, P, q, G, h)
            u = z[:, 0:4]                                                 # first action of the plan (the motors' hard limits are rows of the QP)
        x = plant.step_zoh(x, plant.thrust(u))
        terms = step_terms(cfg, x, window[:, 0], u, u_prev)
        total = total + weighted(cfg, terms).mean()
        u_prev = u
        with torch.no_grad():
            terms_sum = {kk: v.mean() for kk, v in terms.items()} if terms_sum is None else {kk: terms_sum[kk] + v.mean() for kk, v in terms.items()}
            if record:
                traj.append(x.detach()); refs.append(window[:, 0].detach()); us.append(u.detach())
                scale = 1e-6
                if uncondensed:
                    o = setup.ocp
                    h_ = data[3]
                    soft, motor = o.row_slack(z, h_)                                                        # (B, N+1, 10), (B, N+1, 8)
                    _, _, sigma = o.split(z)
                    sigma = sigma[:, 1:]                                                                    # stages 1..N
                    act_hard.append((motor[:, :o.N] < scale).flatten(1).any(1))
                    act_soft.append((soft[:, 1:] < scale).flatten(1).any(1))
                    first_motor = torch.cat([motor[:, 0, :4], motor[:, 0, 4:]], dim=1)
                    act_first.append((first_motor < scale).any(1) | (soft[:, 1] < scale).any(1))
                    slack_mag.append(sigma.sum((1, 2))); slack_on.append((sigma > 1e-6).flatten(1).any(1))
                else:
                    slack = z[:, mpc.nU:]
                    row_slack = h - z @ G.T                                   # >= 0 for every satisfied row
                    act_hard.append((row_slack[:, :2 * mpc.nU] < scale).any(1))
                    act_soft.append((row_slack[:, 2 * mpc.nU + 3 * mpc.N:] < scale).any(1))
                    # constraints that shape the applied action: the motor bounds of the first input and the soft rows of the first predicted state
                    first_soft = (mpc.rows.stage == 1)
                    act_first.append((row_slack[:, 0:4] < scale).any(1) | (row_slack[:, mpc.nU:mpc.nU + 4] < scale).any(1)
                                     | (row_slack[:, 2 * mpc.nU + 3 * mpc.N:][:, first_soft] < scale).any(1))
                    slack_mag.append(slack.sum(1)); slack_on.append((slack > 1e-6).any(1))
                unconverged.append(~adapter.last_converged)
                if adapter.last_iterations is not None:
                    iters.append(adapter.last_iterations.double())
    loss = total / steps
    info = {kk: (v / steps).item() for kk, v in terms_sum.items()}
    if record:
        info.update(x=torch.stack(traj), ref=torch.stack(refs), u=torch.stack(us), active_hard=torch.stack(act_hard), active_soft=torch.stack(act_soft), active_first=torch.stack(act_first),
                    slack_sum=torch.stack(slack_mag), slack_active=torch.stack(slack_on), unconverged=torch.stack(unconverged),
                    iterations=torch.stack(iters) if iters else None)
    return loss, info
