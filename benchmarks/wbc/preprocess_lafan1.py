"""Load LAFAN1 G1 trajectories (CSV) into Pinocchio configurations and estimate velocity and acceleration references.

CSV layout of the G1 split of the LAFAN1 Retargeting Dataset (30 Hz, no header, 36 columns):
``x y z`` of the base (m, world frame, z up), the base quaternion ``qx qy qz qw`` and the 29 joint angles (rad) in the order of
the Unitree G1 (left leg 6, right leg 6, waist 3, left arm 7, right arm 7). This is also the order of the joints of the
``g1_description`` Pinocchio model, which is checked by name; a mismatch raises an error.

Velocities are tangent-space (Pinocchio) vectors: ``v = [base linear (local frame), base angular (local frame), joints]``.
"""
import numpy as np
import pinocchio as pin
from scipy.signal import savgol_filter

DT_SOURCE = 1.0 / 30.0
# Joint order of the CSV (Unitree G1, 29 DoF).
CSV_JOINTS = [f"{side}_{j}_joint" for side in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] \
    + [f"waist_{a}_joint" for a in ("yaw", "roll", "pitch")] \
    + [f"{side}_{j}_joint" for side in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


def check_joint_order(model):
    """The actuated joints of ``model`` must appear in the order of the CSV; returns that name list."""
    names = list(model.names)[2:]                       # 'universe', 'root_joint', then the 29 joints
    if names != CSV_JOINTS:
        raise ValueError(f"joint order mismatch:\n model: {names}\n csv:   {CSV_JOINTS}")
    return names


def load_clip(path, model):
    """Configurations ``q`` (T, nq) of one clip: unit quaternions with sign continuity. Raises on NaNs or a wrong shape."""
    arr = np.loadtxt(path, delimiter=",")
    if arr.ndim != 2 or arr.shape[1] != 36:
        raise ValueError(f"{path}: expected 36 columns, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: non-finite values")
    quat = arr[:, 3:7]                                   # x y z w, the Pinocchio order
    norm = np.linalg.norm(quat, axis=1)
    if np.abs(norm - 1.0).max() > 1e-2:
        raise ValueError(f"{path}: quaternions are not unit (max deviation {np.abs(norm - 1).max():.2e})")
    quat = quat / norm[:, None]
    for t in range(1, len(quat)):                        # sign continuity
        if quat[t] @ quat[t - 1] < 0:
            quat[t] = -quat[t]
    q = np.hstack([arr[:, :3], quat, arr[:, 7:]])
    assert q.shape[1] == model.nq
    return q


def tangent_velocity(model, q, dt):
    """Central difference on the manifold, expressed in the frame of ``q[t]``; the first and last frame are NaN."""
    T = len(q)
    v = np.full((T, model.nv), np.nan)
    for t in range(1, T - 1):
        v[t] = 0.5 * (pin.difference(model, q[t], q[t + 1]) - pin.difference(model, q[t], q[t - 1])) / dt
    return v


def references(model, q, dt=DT_SOURCE, window=9, polyorder=3):
    """Velocity and acceleration references ``(v, a)`` and the number of unreliable edge frames.

    The raw manifold velocity is smoothed with a Savitzky-Golay filter (``window`` frames, order ``polyorder``) on the tangent
    components, and the acceleration is the filter's derivative of the same polynomial fit. The first and last
    ``window // 2 + 1`` frames are unreliable.
    """
    raw = tangent_velocity(model, q, dt)
    inner = raw[1:-1]
    v = np.full_like(raw, np.nan)
    a = np.full_like(raw, np.nan)
    v[1:-1] = savgol_filter(inner, window, polyorder, axis=0, mode="interp")
    a[1:-1] = savgol_filter(inner, window, polyorder, deriv=1, delta=dt, axis=0, mode="interp")
    return v, a, window // 2 + 1
