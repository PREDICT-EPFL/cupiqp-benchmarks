"""Record the inverse kinematics QPs of human-motion retargeting (GMR) for G1, Talos and G1 with hands.

GMR (General Motion Retargeting, https://github.com/YanjieZe/GMR, MIT licence) retargets
human motion capture to humanoids: for every frame it runs a few damped differential-IK
iterations (mink) that track the human's link poses with the robot's links, subject to the
joint limits. This script runs it on the LAFAN1 motion capture dataset
(https://github.com/ubisoft/ubisoft-laforge-animation-dataset, CC BY-NC-ND 4.0, 77 clips of
walking, running, dancing, fighting, jumping, getting up, ...) and saves a subsample of
the QPs it solves

    min  1/2 dq^T H dq + c^T dq      s.t.   G dq <= h

(mink's ``build_ik``: the task costs with damping and the joint limits). GMR runs with the global damping ``DAMPING`` = 1e-3 and without the per-task Levenberg-Marquardt
term (GMR's own settings are 0.5 and 1), the same regularization as the Franka and ALOHA QPs,
in the folder ``data`` that ``ik_data.py`` reads, as ``P`` (N, n, n), ``q`` (N, n), ``G`` (N, m, n),
``h`` (N, m) and the reference solution ``dq_ref`` (N, n) (``benchmarks/ik/generate_data.sh`` runs it).

These start far from their targets (the
human moves between frames and the targets of the two task tables differ), involve many
tracked links and have many active joint limits, so they take more iterations.

Run it in an environment with mink, mujoco, qpsolvers[daqp], torch (CPU) and the GMR
package installed (``pip install -e GMR --no-deps``)::

    python benchmarks/ik/generate_retargeting_ik_problems.py --lafan1 ~/Documents/solvers/GMR/data
"""
import argparse
import glob
import multiprocessing as mp
import os

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ROBOTS = {"g1": "unitree_g1", "talos": "pal_talos", "g1_hands": "unitree_g1_with_hands"}     # G1 with hands: 29 + 14 hand joints
BURN_IN = 30            # frames before the recording starts (the retargeter starts from the default pose)
DAMPING = 1e-3          # global damping of GMR's IK (mink's ``damping``): GMR's default is 0.5; 1e-3 is the damping of the Franka and ALOHA QPs
LM_DAMPING = 0.0        # per-task Levenberg-Marquardt damping of the tasks (GMR sets 1): off, as in the Franka and ALOHA QPs


def record_file(job):
    """Retarget one BVH clip and return every ``stride``-th QP solved: (P, q, G, h, dq, meta)."""
    bvh, robot, stride = job
    import mink
    import qpsolvers
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    frames, height = load_bvh_file(bvh, format="lafan1")
    gmr = GMR(src_human="bvh_lafan1", tgt_robot=ROBOTS[robot], actual_human_height=height, damping=DAMPING, verbose=False)
    for task in list(gmr.tasks1) + list(gmr.tasks2):
        task.lm_damping = LM_DAMPING
    state = dict(call=0, frame=0, it=0, last=None)
    out = dict(P=[], q=[], G=[], h=[], dq=[], meta=[])

    def solve_ik(configuration, tasks, dt, solver, damping, limits):
        problem = mink.build_ik(configuration, tasks, dt, damping, limits)
        result = qpsolvers.solve_problem(problem, solver=solver)
        if not result.found:
            raise RuntimeError(f"{bvh}: reference solver failed at frame {state['frame']}")
        table = 1 if tasks is gmr.tasks1 else 2
        state["it"] = state["it"] + 1 if state["last"] == (state["frame"], table) else 0
        state["last"] = (state["frame"], table)
        if state["frame"] >= BURN_IN and state["call"] % stride == 0:
            out["P"].append(np.asarray(problem.P)); out["q"].append(np.asarray(problem.q))
            out["G"].append(np.asarray(problem.G)); out["h"].append(np.asarray(problem.h))
            out["dq"].append(result.x.copy()); out["meta"].append((state["frame"], table, state["it"]))
        state["call"] += 1
        return result.x / dt

    mink.solve_ik = solve_ik            # GMR calls mink.solve_ik(configuration, tasks, dt, solver, damping, limits)
    for state["frame"], human in enumerate(frames):
        gmr.retarget(human)
    return os.path.basename(bvh), {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lafan1", required=True, help="folder with the LAFAN1 *.bvh files")
    ap.add_argument("--robots", nargs="+", default=list(ROBOTS), choices=list(ROBOTS))
    ap.add_argument("--count", type=int, default=16384, help="QPs per robot to keep (spread evenly over the clips)")
    ap.add_argument("--stride", type=int, default=48, help="record every stride-th QP solved")
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(os.path.expanduser(args.lafan1), "*.bvh")))
    os.makedirs(args.out_dir, exist_ok=True)
    for robot in args.robots:
        with mp.get_context("spawn").Pool(args.processes) as pool:
            parts = []
            for k, (name, d) in enumerate(pool.imap(record_file, [(f, robot, args.stride) for f in files])):
                parts.append((name, d))
                print(f"[{robot}] {k + 1}/{len(files)} {name}: {len(d['q'])} QPs", flush=True)
        cat = {k: np.concatenate([d[k] for _, d in parts]) for k in ("P", "q", "G", "h", "dq", "meta")}
        clip = np.concatenate([[i] * len(d["q"]) for i, (_, d) in enumerate(parts)])
        total = len(cat["q"])
        idx = np.linspace(0, total - 1, min(args.count, total)).astype(int)
        path = os.path.join(args.out_dir, f"{robot}.npz")
        np.savez_compressed(path, P=cat["P"][idx], q=cat["q"][idx], G=cat["G"][idx], h=cat["h"][idx],
                            dq_ref=cat["dq"][idx], meta=cat["meta"][idx], clip=clip[idx],
                            clips=np.array([n for n, _ in parts]), damping=DAMPING, lm_damping=LM_DAMPING)
        print(f"{robot}: kept {len(idx)} of {total} QPs, n={cat['q'].shape[1]} m_ineq={cat['h'].shape[1]} -> {path}")


if __name__ == "__main__":
    main()
