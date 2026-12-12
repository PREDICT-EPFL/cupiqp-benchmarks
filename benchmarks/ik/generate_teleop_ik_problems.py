"""Generate batched differential-IK QPs from real teleoperation trajectories.

Two workloads, 20 000 QPs each:

* ``franka``: single-arm IK of a Franka Panda (n = 7) from DROID (LeRobot conversion
  ``lerobot/droid_1.0.1``, one Parquet shard, 15 Hz);
* ``aloha``: bimanual IK of two ViperX 300S arms (n = 12) from ALOHA Static Tape
  (``lerobot/aloha_static_tape``, 50 episodes, 50 Hz), with a relative-pose task between
  the two end effectors.

Every QP is built from a recorded measured configuration ``q`` and a recorded command; nothing is sampled. The QP has the form of GMR's / mink's ``build_ik`` and its unknown is the joint
increment ``dq``:

    min  1/2 sum_i ||J_i dq - e_i||_W^2 + lam/2 ||dq||^2        s.t.   gain (q_min - q) <= dq <= gain (q_max - q)

where ``e_i = log6(T_i(q)^-1 T_i^des)`` is the pose error in the frame of the end effector (mink's error with the opposite sign), ``J_i`` its Jacobian in that frame, ``W = I`` (position and
orientation cost 1, task gain 1: the target is to be reached in one step), ``lam = 1e-3`` is the global damping (mink's ``damping``, no per-task Levenberg-Marquardt term) and ``gain = 0.95`` is mink's
default gain of its ``ConfigurationLimit``, which is the only limit: no velocity limits and no posture term, as in the G1 QPs recorded from GMR. For Franka the target is the recorded motion applied to
the model frame, ``T^des = T_cmd T_meas^-1 T_ee(q)`` (the DROID Cartesian frame is not the model frame). For ALOHA the targets are the forward kinematics of the recorded leader command, per arm and as
relative pose ``(T_L^des)^-1 T_R^des``. The bounds are stored as +-unit rows of ``G`` (the format of the other IK data, ``h = [gain (q_max - q); gain (q - q_min)]``) and explicitly as ``x_l`` / ``x_u``.

Instances are selected deterministically and balanced over the episodes (the same number
from every episode, as far as episodes have enough valid frames; shorter episodes give
everything they have and the others make up the rest), evenly spaced within an episode.
The QPs are solved with a reference solver (DAQP, float64); frames where it fails are dropped.

Needs pin, mujoco, robot_descriptions, qpsolvers[daqp], pandas, pyarrow, scipy and huggingface_hub
(only to read the dataset revision). Download the Parquet files first (no videos):

    hf download lerobot/aloha_static_tape --repo-type dataset --include "data/**" "meta/**" "README.md" \\
        --local-dir benchmarks/ik/raw/aloha_static_tape
    hf download lerobot/droid_1.0.1 --repo-type dataset --include "data/chunk-000/file-000.parquet" \\
        "meta/info.json" "meta/tasks.parquet" --local-dir benchmarks/ik/raw/droid

    python benchmarks/ik/generate_teleop_ik_problems.py            # both workloads -> benchmarks/ik/data/

(``benchmarks/ik/generate_data.sh`` downloads the data and runs this and ``generate_retargeting_ik_problems.py``.)
"""
import argparse
import json
import os
import subprocess

import numpy as np
import pandas as pd
import pinocchio as pin
import qpsolvers
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
OUT_DIR = os.path.join(HERE, "data")
LAMBDA = 1e-3                         # global damping of the joint increment (mink's ``damping``)
LIMIT_GAIN = 0.95                     # gain of mink's ConfigurationLimit
FRANKA_DT = 1.0 / 15.0                # DROID control rate (only the frame rate of the data: dq does not depend on it)
ALOHA_DT = 1.0 / 50.0                 # ALOHA recording rate
ALOHA_ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]       # state / action entries without the two grippers


# ----------------------------------------------------------------------------------------------
# QP assembly
# ----------------------------------------------------------------------------------------------

def assemble(tasks, n, q, qmin, qmax):
    """``(H, c, lo, hi)`` of the joint increment ``dq`` from ``tasks = [(J (6, n), e (6,)), ...]`` as in mink's ``build_ik`` (cost 1, task gain 1, global damping ``LAMBDA``, configuration limits)."""
    H = LAMBDA * np.eye(n)
    c = np.zeros(n)
    for J, e in tasks:
        H += J.T @ J
        c -= J.T @ e
    lo = LIMIT_GAIN * (qmin - q)
    hi = LIMIT_GAIN * (qmax - q)
    return 0.5 * (H + H.T), c, lo, hi


def reference(H, c, lo, hi):
    res = qpsolvers.solve_problem(qpsolvers.Problem(H, c, lb=lo, ub=hi), solver="daqp")
    return res.x if res.found else None


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------

class Franka:
    n = 7
    dt = FRANKA_DT

    def __init__(self):
        from robot_descriptions.loaders.pinocchio import load_robot_description
        robot = load_robot_description("panda_description", root_joint=None)
        fingers = [robot.model.getJointId("panda_finger_joint1"), robot.model.getJointId("panda_finger_joint2")]
        self.model = pin.buildReducedModel(robot.model, fingers, np.zeros(robot.model.nq))
        self.data = self.model.createData()
        self.frame = self.model.getFrameId("panda_hand_tcp")
        self.qmin, self.qmax = self.model.lowerPositionLimit, self.model.upperPositionLimit

    def qp(self, q, cart_meas, cart_cmd):
        m, d = self.model, self.data
        pin.forwardKinematics(m, d, q); pin.updateFramePlacements(m, d)
        T = d.oMf[self.frame].copy()
        pose = lambda x: pin.SE3(R.from_euler("xyz", x[3:]).as_matrix(), np.asarray(x[:3]))
        T_des = pose(cart_cmd) * pose(cart_meas).inverse() * T
        e = pin.log6(T.inverse() * T_des).vector
        J = pin.computeFrameJacobian(m, d, q, self.frame, pin.LOCAL)
        return assemble([(J, e)], self.n, q, self.qmin, self.qmax)


class Aloha:
    n = 12
    dt = ALOHA_DT

    def __init__(self):
        import mujoco as mj
        from robot_descriptions.loaders.mujoco import load_robot_description
        self.mj = mj
        self.model = load_robot_description("aloha_mj_description")
        self.data = mj.MjData(self.model)
        self.site = [self.model.site("left/gripper").id, self.model.site("right/gripper").id]
        self.dofs = list(range(6)) + list(range(8, 14))                     # the two arms without the grippers
        self.qmin, self.qmax = self.model.jnt_range[self.dofs, 0], self.model.jnt_range[self.dofs, 1]

    def kinematics(self, q):
        """Poses of the two grippers and their Jacobians in the gripper frames, (6, 12) with zero columns of the other arm."""
        mj, m, d = self.mj, self.model, self.data
        d.qpos[:] = 0.0
        d.qpos[self.dofs] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        poses, jacs = [], []
        for s in self.site:
            Rm = d.site_xmat[s].reshape(3, 3).copy()
            poses.append(pin.SE3(Rm, d.site_xpos[s].copy()))
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mj.mj_jacSite(m, d, jp, jr, s)
            jacs.append(np.vstack([Rm.T @ jp[:, self.dofs], Rm.T @ jr[:, self.dofs]]))    # columns of the other arm are zero
        return poses, jacs

    def qp(self, q, q_cmd):
        (TL, TR), (JL, JR) = self.kinematics(q)
        (TLd, TRd), _ = self.kinematics(q_cmd)
        eL = pin.log6(TL.inverse() * TLd).vector
        eR = pin.log6(TR.inverse() * TRd).vector
        Trel, Trel_des = TL.inverse() * TR, TLd.inverse() * TRd
        e_rel = pin.log6(Trel.inverse() * Trel_des).vector
        J_rel = JR - Trel.inverse().action @ JL                            # twist of T_rel in its own frame
        return assemble([(JL, eL), (JR, eR), (J_rel, e_rel)], self.n, q, self.qmin, self.qmax)


# ----------------------------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------------------------

def episode_quotas(valid_counts, total):
    """Frames to take from every episode: the smallest cap ``c`` with ``sum(min(count, c)) >= total``, trimmed to ``total``.

    The surplus over ``total`` is removed one frame at a time from the episodes at the cap, last episode first.
    """
    counts = np.asarray(valid_counts)
    if counts.sum() < total:
        raise RuntimeError(f"only {counts.sum()} valid frames, {total} requested")
    c = 1
    while np.minimum(counts, c).sum() < total:
        c += 1
    quota = np.minimum(counts, c)
    extra = int(quota.sum() - total)
    for e in np.flatnonzero(quota == c)[::-1][:extra]:
        quota[e] -= 1
    return quota


def pick(frames, k):
    """``k`` evenly spaced entries of the sorted array ``frames``."""
    return frames[np.unique(np.round(np.linspace(0, len(frames) - 1, k)).astype(int))] if k < len(frames) else frames


def select_and_solve(candidates, build, total):
    """Select ``total`` QPs episode-balanced from ``candidates = {episode: array of frame ids}`` and solve them.

    ``build(episode, frame)`` returns ``(H, c, lo, hi)``. Frames the reference solver fails on are excluded and the
    selection is repeated until ``total`` solved QPs are obtained.
    """
    bad = set()
    while True:
        eps = sorted(candidates)
        valid = {e: np.array([f for f in candidates[e] if (e, f) not in bad], dtype=int) for e in eps}
        quota = episode_quotas([len(valid[e]) for e in eps], total)
        chosen = [(e, int(f)) for e, k in zip(eps, quota) if k for f in pick(valid[e], int(k))]
        out = dict(P=[], q=[], lo=[], hi=[], dq=[], ep=[], fr=[])
        failed = []
        for e, f in chosen:
            H, c, lo, hi = build(e, f)
            x = reference(H, c, lo, hi)
            if x is None:
                failed.append((e, f)); continue
            out["P"].append(H); out["q"].append(c); out["lo"].append(lo); out["hi"].append(hi)
            out["dq"].append(x); out["ep"].append(e); out["fr"].append(f)
        if not failed:
            return {k: np.array(v) for k, v in out.items()}
        bad.update(failed)
        print(f"  reference solver failed on {len(failed)} frames; reselecting", flush=True)


# ----------------------------------------------------------------------------------------------
# Workloads
# ----------------------------------------------------------------------------------------------

def stack(x):
    return np.stack(x.values).astype(np.float64)


def franka_candidates():
    path = os.path.join(RAW, "droid", "data", "chunk-000", "file-000.parquet")
    cols = ["episode_index", "frame_index", "is_last", "is_terminal", "observation.state.joint_position",
            "observation.state.cartesian_position", "action.cartesian_position"]
    df = pd.read_parquet(path, columns=cols)
    q, meas, cmd = (stack(df[c]) for c in cols[4:])
    model = Franka()
    ok = (np.isfinite(q).all(1) & np.isfinite(meas).all(1) & np.isfinite(cmd).all(1)
          & (q >= model.qmin).all(1) & (q <= model.qmax).all(1) & ~df["is_last"].values & ~df["is_terminal"].values)
    cand = {int(e): g["frame_index"].values[ok[g.index]] for e, g in df.groupby("episode_index")}
    cand = {e: f for e, f in cand.items() if len(f)}
    lookup = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(df["episode_index"].values, df["frame_index"].values))}
    print(f"franka: {len(df)} frames, {ok.sum()} valid, {len(cand)} episodes")
    return model, cand, lambda e, f: model.qp(q[lookup[(e, f)]], meas[lookup[(e, f)]], cmd[lookup[(e, f)]])


def aloha_candidates():
    path = os.path.join(RAW, "aloha_static_tape", "data", "chunk-000", "file-000.parquet")
    df = pd.read_parquet(path)
    state, action = stack(df["observation.state"]), stack(df["action"])
    q, q_cmd = state[:, ALOHA_ARM], action[:, ALOHA_ARM]
    model = Aloha()
    ok = (np.isfinite(q).all(1) & np.isfinite(q_cmd).all(1)
          & (q >= model.qmin).all(1) & (q <= model.qmax).all(1))
    cand = {int(e): g["frame_index"].values[ok[g.index]] for e, g in df.groupby("episode_index")}
    lookup = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(df["episode_index"].values, df["frame_index"].values))}
    print(f"aloha: {len(df)} frames, {ok.sum()} valid, {len(cand)} episodes")
    return model, cand, lambda e, f: model.qp(q[lookup[(e, f)]], q_cmd[lookup[(e, f)]])


def revision(repo):
    try:
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(repo)
        return info.sha, [t for t in info.tags if t.startswith("license")]
    except Exception:
        return "unknown", []


def generate(name, total, out_dir):
    model, cand, build = (franka_candidates if name == "franka" else aloha_candidates)()
    d = select_and_solve(cand, lambda e, f: build(e, f), total)
    N, n = d["q"].shape
    eye = np.eye(n)
    G = np.broadcast_to(np.vstack([eye, -eye]), (N, 2 * n, n)).copy()
    h = np.concatenate([d["hi"], -d["lo"]], axis=1)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "franka_droid.npz" if name == "franka" else "aloha_tape.npz")
    np.savez_compressed(path, P=d["P"], q=d["q"], G=G, h=h, dq_ref=d["dq"], x_l=d["lo"], x_u=d["hi"],
                        episode=d["ep"], frame=d["fr"])
    repo = "lerobot/droid_1.0.1" if name == "franka" else "lerobot/aloha_static_tape"
    sha, lic = revision(repo)
    meta = dict(
        workload=name, n=n, instances=N, dataset=repo, dataset_revision=sha, dataset_license=lic,
        robot_model=("robot_descriptions panda_description (Pinocchio), fingers locked, frame panda_hand_tcp" if name == "franka"
                     else "robot_descriptions aloha_mj_description (MuJoCo Menagerie), sites left/gripper and right/gripper"),
        form="joint increment dq, GMR/mink build_ik form", data_rate_dt=model.dt, damping_lambda=LAMBDA, task_weights="identity (position and orientation 1), task gain 1, no Levenberg-Marquardt term",
        posture="none", relative_pose_task=(name == "aloha"),
        joint_position_limits=[model.qmin.tolist(), model.qmax.tolist()], limit_gain=LIMIT_GAIN, limits="configuration limits only (mink ConfigurationLimit, gain 0.95)",
        selection="episode-balanced (water-filling quota), evenly spaced frames within an episode; finite, within-limit, non-terminal frames",
        reference_solver="qpsolvers daqp, default tolerances, float64", episodes_used=int(len(np.unique(d["ep"]))))
    with open(path.replace(".npz", ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    act = ((np.einsum("tmn,tn->tm", G, d["dq"]) >= h - 1e-7).sum(1) > 0).mean()
    print(f"{name}: {N} QPs, n={n}, episodes {meta['episodes_used']}, active-limit share {act:.2f}, |dq|inf median "
          f"{np.median(np.abs(d['dq']).max(1)):.2e} -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workloads", nargs="+", default=["franka", "aloha"], choices=["franka", "aloha"])
    ap.add_argument("--count", type=int, default=20000)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    for name in args.workloads:
        generate(name, args.count, args.out_dir)


if __name__ == "__main__":
    main()
