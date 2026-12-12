"""Infer foot contact from forward kinematics (heights and speeds of the soles) with hysteresis.

A foot is in contact when its sole is close to the ground and slow. The ground height of a clip is a low
percentile of the lower sole height. Separate enter / exit thresholds (hysteresis) and a minimum duration of a
contact (and of a gap) suppress chattering.
"""
import numpy as np

MODES = ("left_support", "right_support", "flight", "double_support")


def sole_kinematics(model, data, q, v, frame_ids, pin):
    """World heights (T, 2) and linear speeds (T, 2) of the sole origins of the two feet (left, right)."""
    T = len(q)
    z = np.zeros((T, 2)); speed = np.zeros((T, 2))
    for t in range(T):
        pin.forwardKinematics(model, data, q[t], v[t])
        pin.updateFramePlacements(model, data)
        for k, f in enumerate(frame_ids):
            z[t, k] = data.oMf[f].translation[2]
            speed[t, k] = np.linalg.norm(pin.getFrameVelocity(model, data, f, pin.LOCAL_WORLD_ALIGNED).linear)
    return z, speed


def hysteresis(height, speed, h_enter, h_exit, v_enter, v_exit, min_contact, min_gap):
    """Boolean contact sequence of one foot."""
    T = len(height)
    state = np.zeros(T, bool)
    on = False
    for t in range(T):
        if not on and height[t] < h_enter and speed[t] < v_enter:
            on = True
        elif on and (height[t] > h_exit or speed[t] > v_exit):
            on = False
        state[t] = on
    return _clean(state, min_contact, min_gap)


def _runs(x):
    """Runs of equal values as ``[(start, stop, value)]``."""
    edges = np.flatnonzero(np.diff(x.astype(int))) + 1
    starts = np.concatenate([[0], edges]); stops = np.concatenate([edges, [len(x)]])
    return [(int(a), int(b), bool(x[a])) for a, b in zip(starts, stops)]


def _clean(state, min_contact, min_gap):
    """Remove contact phases shorter than ``min_contact`` and then gaps shorter than ``min_gap`` frames."""
    state = state.copy()
    for a, b, val in _runs(state):
        if val and b - a < min_contact:
            state[a:b] = False
    for a, b, val in _runs(state):
        if not val and b - a < min_gap and a > 0 and b < len(state):
            state[a:b] = True
    return state


def classify(left, right):
    """Mode index (into ``MODES``) per frame from the two contact sequences."""
    mode = np.full(len(left), 2)                          # flight
    mode[left & ~right] = 0
    mode[~left & right] = 1
    mode[left & right] = 3
    return mode
