"""Solve the WBC QPs of consecutive frames of one clip with cuPIQP and keep the forces and torques along time.

The QPs of a time window are independent, so they are solved as ONE batch. For every frame the sole wrenches (given in the sole
frames) are also expressed in the world frame, together with the sole positions and the centre of pressure,
so that ``plot_wbc_trajectory.py`` and ``render_wbc_video.py`` can show them.

    python benchmarks/wbc/wbc_trajectory.py --clip sprint1_subject2 --start-time 118 --duration 10
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, HERE)

import pinocchio as pin
from solver_interface import QPDataHost, load_solver
from wbc_data import DATA_DIR, MODES
from wbc_qp import NA, NV, load_g1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clip", default="sprint1_subject2")
    ap.add_argument("--start-time", type=float, default=None, help="s in the clip (default: the most dynamic window of the clip)")
    ap.add_argument("--duration", type=float, default=10.0, help="s")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = np.load(os.path.join(DATA_DIR, "unified.npz"))
    clip = list(d["clip_names"]).index(args.clip)
    t = d["source_time"]
    start = args.start_time
    if start is None:
        # most dynamic window: largest mean norm of the reference joint accelerations among windows without gaps
        sel = np.flatnonzero(d["clip"] == clip)
        sel = sel[np.argsort(d["source_frame"][sel])]
        frames = d["source_frame"][sel]
        metric = np.linalg.norm(d["a_ref"][sel][:, 6:], axis=1)
        n_win = int(round(args.duration * 30))
        best, start = -1.0, t[sel][0]
        for i0 in range(len(sel) - 1):
            i1 = np.searchsorted(frames, frames[i0] + n_win)
            if i1 - i0 < 0.95 * n_win or i1 > len(sel):
                continue
            val = metric[i0:i1].mean()
            if val > best:
                best, start = val, t[sel][i0]
        print(f"most dynamic {args.duration:.0f} s window of {args.clip} starts at {start:.1f} s (mean joint acceleration norm {best:.0f} rad/s^2)")
    idx = np.flatnonzero((d["clip"] == clip) & (t >= start) & (t < start + args.duration))
    idx = idx[np.argsort(d["source_frame"][idx])]
    if len(idx) == 0:
        raise SystemExit("no QPs in that window")
    data = QPDataHost(P=d["P"][idx], c=d["p"][idx], A=d["A"][idx], b=d["b"][idx], G=d["G"][idx], h_u=d["h"][idx], x_l=d["x_l"][idx], x_u=d["x_u"][idx])
    r = load_solver("cupiqp-dense")(tol_abs=args.tol).benchmark(data, n_repeats=1, warmup_ms=0, min_time_ms=0)
    z = np.asarray(r.x, dtype=np.float64)
    print(f"{len(idx)} frames solved with cuPIQP: {r.n_solved}/{len(idx)} reported solved, iterations median {np.median(r.iters):.0f} max {r.iters.max()}; "
          f"max difference to the CPU reference {np.abs(z - d['z_ref'][idx]).max():.2e}")

    g = load_g1(); m = g.model
    q = d["q_ref"][idx]
    T = len(idx)
    force_w = np.zeros((T, 2, 3)); moment_w = np.zeros((T, 2, 3)); sole_pos = np.zeros((T, 2, 3)); cop_w = np.full((T, 2, 3), np.nan)
    wrench = z[:, NV + NA:].reshape(T, 2, 6)
    for i in range(T):
        pin.forwardKinematics(m, g.data, q[i]); pin.updateFramePlacements(m, g.data)
        for k, side in enumerate(("left", "right")):
            X = g.data.oMf[g.sole[side]]
            f, mo = wrench[i, k, :3], wrench[i, k, 3:]
            force_w[i, k] = X.rotation @ f
            moment_w[i, k] = X.rotation @ mo
            sole_pos[i, k] = X.translation
            if f[2] > 5.0:                                                   # centre of pressure on the sole plane, in the sole frame
                cop_local = np.array([-mo[1] / f[2], mo[0] / f[2], 0.0])
                cop_w[i, k] = X.translation + X.rotation @ cop_local
    out = args.out or os.path.join(HERE, "results", f"trajectory_{args.clip}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, time=t[idx], frame=d["source_frame"][idx], mode=d["contact_mode"][idx], mode_names=np.array(MODES), q=q,
             ddq=z[:, :NV], tau=z[:, NV:NV + NA], wrench_local=wrench, force_world=force_w, moment_world=moment_w, sole_pos=sole_pos,
             cop_world=cop_w, effort_limit=m.effortLimit[6:], mass=sum(i.mass for i in m.inertias),
             joint_names=np.array(list(m.names)[2:]), clip=args.clip, z_ref=d["z_ref"][idx])
    print("wrote", out)


if __name__ == "__main__":
    main()
