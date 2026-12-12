"""Hard actuator limits and soft state constraints with explicit grouped slacks, as rows of the common inequality form ``G z <= h``.

Decision ``z = (U, s)`` with ``U`` the ``4N`` normalized thrust deviations (stage-major, motor-minor) and ``s`` the ``3N`` slacks ordered by group: tilt (``N``), body rate (``N``), altitude
(``N``). Each group slack of stage ``k`` relaxes both signs of all constraints of its group at that stage:

    tilt:      |roll_k|, |pitch_k|        <= tilt     + s_tilt,k
    rate:      |wx_k|, |wy_k|             <= rate     + s_rate,k
    altitude:  |pz_k - pz_ref,k|          <= altitude + s_alt,k          (stages k = 1..N, predicted states x_1..x_N)

with ``s >= 0`` and the fixed penalty ``rho1 1's + 1/2 rho2 |s|^2`` (in the cost, not here). The actuator rows are ``-1 <= u <= f_max / f_hover - 1`` and always hard.
"""
from dataclasses import dataclass

import torch

from configs import Config

# (group, state index) of the soft constraints of one stage; every entry gives two rows (+ and -)
SOFT_ROWS = (("tilt", 6), ("tilt", 7), ("rate", 9), ("rate", 10), ("altitude", 2))
GROUPS = ("tilt", "rate", "altitude")


@dataclass
class RowSpec:
    """Per soft row: stage (1..N), state index, sign (+1 upper, -1 lower), limit, group number."""
    stage: torch.Tensor
    state_index: torch.Tensor
    sign: torch.Tensor
    limit: torch.Tensor
    group: torch.Tensor
    is_altitude: torch.Tensor


def soft_row_spec(cfg: Config, N, device, dtype) -> RowSpec:
    c = cfg.constraints
    lim = dict(tilt=c.tilt, rate=c.rate, altitude=c.altitude)
    stage, idx, sign, limit, group = [], [], [], [], []
    for k in range(1, N + 1):
        for g, i in SOFT_ROWS:
            for sg in (1.0, -1.0):
                stage.append(k); idx.append(i); sign.append(sg); limit.append(lim[g]); group.append(GROUPS.index(g))
    t = lambda v, dt: torch.tensor(v, device=device, dtype=dt)
    group_t = t(group, torch.long)
    return RowSpec(stage=t(stage, torch.long), state_index=t(idx, torch.long), sign=t(sign, dtype), limit=t(limit, dtype), group=group_t,
                   is_altitude=(group_t == GROUPS.index("altitude")))
