"""Configuration of the differentiable quadrotor MPC benchmark (all dataclasses, serializable to JSON).

Everything is float64. The physical constants are those of the Crazyflie 2.x (cf2x of gym-pybullet-drones), as in the notebooks of ``examples/differentiable``. No parameter of the
plant is ever randomized: a batch differs only in the phase on the figure-eight and in the initial perturbation around the reference state at that phase.

Units of the MPC input: the QP input ``u`` is the motor-thrust deviation from hover in units of the hover thrust, ``f = f_hover (1 + u)``, so ``-1 <= u <= f_max / f_hover - 1`` and the
fixed effort weight ``R = I`` is a meaningful number (physically identical to a deviation in newtons, scaled by ``f_hover``).
"""
import json
import math
from dataclasses import asdict, dataclass, field

G_ACC = 9.81
STATE_NAMES = ("px", "py", "pz", "vx", "vy", "vz", "roll", "pitch", "yaw", "wx", "wy", "wz")
# learned cost-weight groups: name -> state indices
WEIGHT_GROUPS = {
    "pos_xy": (0, 1), "pos_z": (2,), "vel_xy": (3, 4), "vel_z": (5,),
    "roll_pitch": (6, 7), "yaw": (8,), "rate_rp": (9, 10), "rate_yaw": (11,),
}


@dataclass
class DroneParams:
    mass: float = 0.027
    arm: float = 0.0397
    inertia: tuple = (1.4e-5, 1.4e-5, 2.17e-5)
    k_yaw: float = 7.94e-12 / 3.16e-10          # yaw drag torque per newton of thrust [m]
    thrust_to_weight: float = 2.25

    @property
    def f_hover(self) -> float:
        return self.mass * G_ACC / 4.0

    @property
    def f_max(self) -> float:
        return self.thrust_to_weight * self.f_hover


@dataclass
class TimingConfig:
    dt_sim: float = 0.01
    substeps: int = 5                            # simulator steps per MPC action (zero-order hold)

    @property
    def dt_mpc(self) -> float:
        return self.dt_sim * self.substeps


@dataclass
class ReferenceConfig:
    """One fixed horizontal figure-eight (lemniscate of Gerono): x = A sin(W t), y = A/2 sin(2 W t), constant altitude and yaw.

    The plan starts at an 8 s period; with it (and the plan's constraint values) no constraint is ever active and the tracking error is a few millimetres, so there is nothing to learn. The period
    was reduced to 4 s (amplitude 1 m, peak reference tilt 0.50 rad) with the constraint values unchanged: the tilt constraint is then active at the first planned step in about 10% of the
    control steps (see README, 'Calibration of the difficulty').
    """
    amplitude: float = 1.0
    period: float = 4.0
    altitude: float = 1.0
    yaw: float = 0.0
    fd_step: float = 1e-3                        # centered finite difference of the reference attitude (body rates)

    @property
    def omega(self) -> float:
        return 2.0 * math.pi / self.period


@dataclass
class PerturbationConfig:
    """Half-widths of the uniform initial perturbation around the reference state at the sampled phase."""
    pos_xy: float = 0.15                         # m
    pos_z: float = 0.05                          # m
    vel: float = 0.15                            # m/s (all three components)
    roll_pitch_deg: float = 5.0
    yaw_deg: float = 10.0
    rate: float = 0.2                            # rad/s (all three components)


@dataclass
class ConstraintConfig:
    """Soft state constraints (one slack per group and stage) and the fixed slack penalty rho1 * 1's + 1/2 rho2 ||s||^2."""
    tilt: float = 0.45                           # rad, |roll|, |pitch|
    rate: float = 5.0                            # rad/s, |wx|, |wy|
    altitude: float = 0.35                       # m, |pz - pz_ref|
    rho1: float = 1.0e3
    rho2: float = 1.0e2


@dataclass
class MpcConfig:
    horizon: int = 20
    # initial values of the eight learned weight groups (order of WEIGHT_GROUPS); the motor-effort weight is fixed to one. This is a deliberately untuned start: the position weights are
    # ten times smaller than the values a hand-tuned controller uses (30, 30), so that the learning has something to find.
    init_weights: tuple = (3.0, 3.0, 6.0, 6.0, 3.0, 1.0, 0.3, 0.1)
    # typical magnitude of every group (the hand-tuned values): w = floor + weight_scale * softplus(theta), see MpcWeights; independent of the starting point
    weight_scale: tuple = (30.0, 30.0, 6.0, 6.0, 3.0, 1.0, 0.3, 0.1)
    weight_floor: float = 1.0e-3
    terminal_scale: float = 1.0                  # Q_f = terminal_scale * Q


@dataclass
class SolverConfig:
    tol: float = 1.0e-6                          # absolute tolerance of cuPIQP and Moreau (feasibility, duality gap, infeasibility)
    tol_rel: float = 1.0e-7                      # relative tolerance of cuPIQP and Moreau
    qpax_tol: float = 1.0e-4                     # QPAX has a single tolerance
    max_iter: int = 100


@dataclass
class LossConfig:
    """Fixed outer loss (independent of the learned MPC weights); averaged over batch and time."""
    w_pos: float = 1.0                           # |p - p_ref|^2 [m^2]
    w_vel: float = 0.1                           # |v - v_ref|^2
    w_att: float = 0.1                           # roll/pitch error to the reference attitude, rad^2
    w_effort: float = 0.01                       # |u|^2 (normalized thrust deviation)
    w_rate: float = 0.05                         # |u_k - u_{k-1}|^2
    w_violation: float = 100.0                   # squared violation of the soft state limits (tilt, rate, altitude)


@dataclass
class TrainConfig:
    batch_size: int = 256
    rollout_steps: int = 80                      # MPC steps per training rollout (80 * 0.05 s = one 4 s period)
    iterations: int = 100                        # Adam steps
    lr: float = 0.05
    seed: int = 0


@dataclass
class Config:
    name: str = "paper"
    drone: DroneParams = field(default_factory=DroneParams)
    timing: TimingConfig = field(default_factory=TimingConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    constraints: ConstraintConfig = field(default_factory=ConstraintConfig)
    mpc: MpcConfig = field(default_factory=MpcConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # separate fixed sample sets: training batches are drawn from seeds train_seed + iteration, the others are single fixed sets
    seeds: dict = field(default_factory=lambda: dict(train=1000, validation=2000, heldout=3000, timing=4000))

    def to_dict(self):
        return asdict(self)

    def to_json(self, path=None):
        s = json.dumps(self.to_dict(), indent=1)
        if path:
            with open(path, "w") as f:
                f.write(s)
        return s


def make_config(name: str = "paper") -> Config:
    """The configurations of the plan: ``debug``, ``development`` and ``paper``, plus ``development_b256`` (development with batch size 256)."""
    cfg = Config(name=name)
    if name == "debug":
        cfg.mpc.horizon, cfg.train = 10, TrainConfig(batch_size=8, rollout_steps=20, iterations=5)
    elif name == "development":
        cfg.train = TrainConfig(batch_size=64, rollout_steps=40, iterations=60)
    elif name == "development_b256":      # development with a four times larger batch, everything else identical: isolates the effect of the batch size
        cfg.train = TrainConfig(batch_size=256, rollout_steps=40, iterations=60)
    elif name == "paper":
        pass
    else:
        raise ValueError(f"unknown configuration {name!r}")
    return cfg
