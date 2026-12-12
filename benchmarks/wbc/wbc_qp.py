"""Whole-body-control (inverse dynamics) QP of the Unitree G1 for one trajectory frame.

One unified formulation covers every contact mode (left support, right support, flight, double support), with the same
variables, constraint rows and cost pattern. Decision variables:

    z = [ddq (35), tau (29), lambda_left (6), lambda_right (6)]

with ``lambda_i = [fx, fy, fz, mx, my, mz]`` the wrench on the sole frame, expressed in that frame (Pinocchio ``Force``
order: linear, then angular; torque rows ``J_i^T lambda_i`` with the local frame Jacobian).

Hard constraints
    * rigid-body dynamics   ``M ddq + h = S^T tau + sum_i J_i^T lambda_i``  (35 rows, ``S = [0 I]``);
    * rigid contact         ``J_i ddq + dJ_i v = 0`` for every foot in contact (6 rows each); for a foot that is not in
      contact the same 6 rows read ``lambda_i = 0``, so the wrench vanishes and the layout does not change;
    * torque limits and next-step joint velocity / position / acceleration limits (variable bounds);
    * unilateral normal force ``fz >= 0`` and per contact the 10 rows of the linearized friction pyramid
      ``|fx|, |fy| <= mu fz``, centre of pressure ``|mx| <= y_half fz``, ``|my| <= x_half fz`` and torsion ``|mz| <= mu_z fz``.
Soft costs: tracking of the reference (centre of mass, base orientation and height, swing feet, torso, joint
accelerations) with the feedforward acceleration plus PD feedback (zero here: the QP is evaluated at ``q = q_ref``, ``v = v_ref``),
(the swing-foot cost has weight zero for a foot in contact) and regularization of ``tau`` and of the wrenches. Every residual ``A z - b`` with weight ``w`` adds
``2 w A^T A`` to ``P`` and ``-2 w A^T b`` to ``p`` (the objective is ``1/2 z^T P z + p^T z``).
"""
from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

NV, NA = 35, 29
SOLE_OFFSET = np.array([0.035, 0.0, -0.035])        # sole centre in the ankle roll frame (m): the contact spheres of the G1 MJCF
SOLE_HALF = (0.085, 0.0275)                         # half length (x) and half width (y) of the support polygon (m)
FEET = ("left", "right")


@dataclass
class WbcParams:
    dt_wbc: float = 0.02                           # control step of the next-step velocity / position limits (s)
    mu: float = 0.7                                # friction coefficient of the pyramid
    mu_z: float = 0.05                             # torsional friction coefficient (m)
    acc_limit: float = 1000.0                      # joint acceleration limit (rad/s^2)
    # weights of the squared residuals (see the module docstring)
    w_com: float = 100.0
    w_base_orientation: float = 10.0
    w_base_height: float = 10.0
    w_swing_foot: float = 10.0
    w_torso: float = 10.0
    w_joint: float = 1.0
    w_base_regularization: float = 1e-2            # base acceleration towards the reference (makes P positive definite)
    w_tau: float = 1e-4
    w_force: float = 1e-5
    w_moment: float = 1e-4
    kp: float = 100.0                              # PD gains of the feedback part (errors are zero at q = q_ref)
    kd: float = 20.0

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class G1Model:
    model: "pin.Model"
    data: "pin.Data"
    sole: dict = field(default_factory=dict)       # 'left' / 'right' -> frame id of the sole
    torso: int = -1
    base: int = -1


def load_g1():
    """Floating-base G1 with an operational frame at the centre of each sole."""
    from robot_descriptions.loaders.pinocchio import load_robot_description
    robot = load_robot_description("g1_description", root_joint=pin.JointModelFreeFlyer())
    m = robot.model
    assert (m.nq, m.nv) == (36, NV)
    sole = {}
    for side in FEET:
        parent = m.getFrameId(f"{side}_ankle_roll_link")
        fr = m.frames[parent]
        placement = fr.placement * pin.SE3(np.eye(3), SOLE_OFFSET)
        sole[side] = m.addFrame(pin.Frame(f"{side}_sole", fr.parentJoint, parent, placement, pin.FrameType.OP_FRAME))
    return G1Model(m, m.createData(), sole, m.getFrameId("torso_link"), m.getFrameId("pelvis") if m.existFrame("pelvis") else m.getFrameId("root_joint"))


def frame_task(g, q, v, a_ref, frame, rows, ref=pin.LOCAL_WORLD_ALIGNED):
    """``(J_rows, a_star_rows)`` of a frame in ``ref`` axes: the residual is ``J ddq + dJ v - a_star`` with a_star = J a_ref + dJ v.

    Feedforward from the reference acceleration, the PD feedback is zero at q = q_ref and v = v_ref.
    """
    m, d = g.model, g.data
    J = pin.computeFrameJacobian(m, d, q, frame, ref)
    pin.forwardKinematics(m, d, q, v, np.zeros(NV))
    bias = pin.getFrameClassicalAcceleration(m, d, frame, ref).vector
    J = J[rows]
    return J, J @ a_ref + bias[rows], bias[rows]


def build_qp(g, q, v, a_ref, contacts, p: WbcParams):
    """The unified dense QP of one frame: the same size and structure for every contact mode.

    ``contacts`` is the tuple of feet in contact (``'left'``, ``'right'``; empty in flight). The variables always hold both
    wrenches, ``z = [ddq (35), tau (29), lambda_left (6), lambda_right (6)]`` (n = 76), with 47 equality rows (35 dynamics and
    6 per foot) and 20 inequality rows (10 friction / centre-of-pressure / torsion rows per foot). For a foot in contact
    the 6 rows are the rigid contact ``J ddq + dJ v = 0``; for a foot that is not, they are ``lambda = 0`` and the swing-foot
    tracking cost is switched on. The data changes with the mode, the dimensions, the pattern of nonzeros and the
    constraint layout do not, so problems of any contact mode can share a batch.

    Returns a dict with ``P, p, A, b, G, h_u, x_l, x_u`` (``G z <= h_u``; ``A z = b``).
    """
    m, d = g.model, g.data
    n = NV + NA + 12
    iq, it, il = slice(0, NV), slice(NV, NV + NA), NV + NA

    # ---- dynamics (rows 0..34) and one block of 6 rows per foot
    M = pin.crba(m, d, q)
    M = np.triu(M) + np.triu(M, 1).T
    nle = pin.nonLinearEffects(m, d, q, v)
    A = np.zeros((NV + 12, n)); b = np.zeros(NV + 12)
    A[:NV, iq] = M
    A[6:NV, it] = -np.eye(NA)
    b[:NV] = -nle
    for k, side in enumerate(FEET):
        f = g.sole[side]
        pin.forwardKinematics(m, d, q, v, np.zeros(NV))
        Jl = pin.computeFrameJacobian(m, d, q, f, pin.LOCAL)
        pin.forwardKinematics(m, d, q, v, np.zeros(NV))
        bias = pin.getFrameAcceleration(m, d, f, pin.LOCAL).vector
        cols = slice(il + 6 * k, il + 6 * k + 6)
        A[:NV, cols] = -Jl.T                                             # always present; the wrench is zero when not in contact
        r0 = NV + 6 * k
        if side in contacts:
            A[r0:r0 + 6, iq] = Jl
            b[r0:r0 + 6] = -bias
        else:
            A[r0:r0 + 6, cols] = np.eye(6)                               # lambda = 0

    # ---- friction pyramid, centre of pressure and torsion rows (10 per foot)
    xh, yh = SOLE_HALF
    cone = np.array([[1, 0, -p.mu, 0, 0, 0], [-1, 0, -p.mu, 0, 0, 0], [0, 1, -p.mu, 0, 0, 0], [0, -1, -p.mu, 0, 0, 0],
                     [0, 0, -yh, 1, 0, 0], [0, 0, -yh, -1, 0, 0], [0, 0, -xh, 0, 1, 0], [0, 0, -xh, 0, -1, 0],
                     [0, 0, -p.mu_z, 0, 0, 1], [0, 0, -p.mu_z, 0, 0, -1]], dtype=float)
    G = np.zeros((20, n)); h_u = np.zeros(20)
    for k in range(2):
        G[10 * k:10 * k + 10, il + 6 * k:il + 6 * k + 6] = cone

    # ---- variable bounds
    x_l = np.full(n, -np.inf); x_u = np.full(n, np.inf)
    qj, vj = q[7:], v[6:]
    lo_q, hi_q = m.lowerPositionLimit[7:], m.upperPositionLimit[7:]
    vmax = m.velocityLimit[6:]
    dt = p.dt_wbc
    qj = np.clip(qj, lo_q, hi_q)
    lo = np.maximum.reduce([(-vmax - vj) / dt, 2.0 * (lo_q - qj - dt * vj) / dt ** 2, np.full(NA, -p.acc_limit)])
    hi = np.minimum.reduce([(vmax - vj) / dt, 2.0 * (hi_q - qj - dt * vj) / dt ** 2, np.full(NA, p.acc_limit)])
    x_l[6:NV], x_u[6:NV] = lo, hi
    eff = m.effortLimit[6:]
    x_l[it], x_u[it] = -eff, eff
    for k in range(2):
        x_l[il + 6 * k + 2] = 0.0                                        # fz >= 0

    # ---- soft tracking
    Pm = np.zeros((n, n)); pv = np.zeros(n)

    def add(Arow, brow, w):
        nonlocal Pm, pv
        Pm += 2.0 * w * (Arow.T @ Arow)
        pv += -2.0 * w * (Arow.T @ brow)

    def task(frame, rows, w, ref=pin.LOCAL_WORLD_ALIGNED):
        J, a_star, bias = frame_task(g, q, v, a_ref, frame, rows, ref)
        Arow = np.zeros((J.shape[0], n)); Arow[:, iq] = J
        add(Arow, a_star - bias, w)

    Jcom = pin.jacobianCenterOfMass(m, d, q)
    Arow = np.zeros((3, n)); Arow[:, iq] = Jcom
    add(Arow, Jcom @ a_ref, p.w_com)
    task(g.base, [3, 4, 5], p.w_base_orientation)
    task(g.base, [2], p.w_base_height)
    for side in FEET:
        task(g.sole[side], slice(0, 6), p.w_swing_foot if side not in contacts else 0.0)   # weight zero in contact: same pattern
    task(g.torso, [3, 4, 5], p.w_torso)
    Aj = np.zeros((NA, n)); Aj[:, 6:NV] = np.eye(NA)
    add(Aj, a_ref[6:], p.w_joint)
    Ab = np.zeros((6, n)); Ab[:, :6] = np.eye(6)
    add(Ab, a_ref[:6], p.w_base_regularization)
    add(np.hstack([np.zeros((NA, NV)), np.eye(NA), np.zeros((NA, 12))]), np.zeros(NA), p.w_tau)
    for k in range(2):
        for j, w in enumerate([p.w_force] * 3 + [p.w_moment] * 3):
            row = np.zeros((1, n)); row[0, il + 6 * k + j] = 1.0
            add(row, np.zeros(1), w)
    Pm = 0.5 * (Pm + Pm.T)
    return dict(P=Pm, p=pv, A=A, b=b, G=G, h_u=h_u, x_l=x_l, x_u=x_u)


def split(z):
    """``(ddq, tau, wrenches (2, 6))`` of a solution vector (left foot first)."""
    return z[:NV], z[NV:NV + NA], z[NV + NA:].reshape(2, 6)
