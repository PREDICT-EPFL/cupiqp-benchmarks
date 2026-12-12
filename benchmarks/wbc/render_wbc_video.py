"""Render the G1 motion with the contact forces of the WBC QP solutions as arrows (MuJoCo, offscreen).

The robot follows the recorded reference configurations of ``wbc_trajectory.py``; at the centre of pressure of every foot in
contact an arrow shows the world-frame contact force (length proportional to the force; blue = left foot, orange =
right foot). The overlay shows the time, the inferred contact mode and the vertical forces in body weights.
Needs ffmpeg and an offscreen OpenGL context (here EGL on the NVIDIA GPU):

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 python benchmarks/wbc/render_wbc_video.py benchmarks/wbc/results/trajectory_sprint1_subject2.npz
"""
import argparse
import os

import mediapy as media
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robot_descriptions import g1_mj_description

HERE = os.path.dirname(os.path.abspath(__file__))
G = 9.81
COLORS = [(0.0, 0.447, 0.698, 1.0), (0.835, 0.369, 0.0, 1.0)]       # left, right


def set_pose(model, data, q, joint_names):
    """Pinocchio configuration (x y z qx qy qz qw, joints in the CSV order) -> MuJoCo qpos."""
    data.qpos[:3] = q[:3]
    data.qpos[3:7] = [q[6], q[3], q[4], q[5]]
    for k, name in enumerate(joint_names):
        data.qpos[model.joint(str(name)).qposadr[0]] = q[7 + k]


def add_arrow(scene, p0, p1, rgba, width):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, dtype=np.float32))
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, width, np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64))
    scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=float, default=0.0022, help="arrow length per newton (m/N)")
    ap.add_argument("--slowdown", type=float, default=2.0, help="video plays this many times slower than real time")
    ap.add_argument("--size", nargs=2, type=int, default=[1280, 720])
    ap.add_argument("--distance", type=float, default=2.6)
    args = ap.parse_args()

    d = np.load(args.npz)
    t, mode, q = d["time"], d["mode"], d["q"]
    names = d["joint_names"]; mode_names = [str(n).replace("_", " ") for n in d["mode_names"]]
    W = float(d["mass"]) * G
    F, cop, sole = d["force_world"], d["cop_world"], d["sole_pos"]

    model = mj.MjModel.from_xml_path(os.path.join(os.path.dirname(g1_mj_description.MJCF_PATH), "scene.xml"))
    model.vis.global_.offwidth, model.vis.global_.offheight = args.size
    data = mj.MjData(model)
    renderer = mj.Renderer(model, args.size[1], args.size[0])
    cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE; cam.distance = args.distance; cam.elevation = -12
    move = q[-1, :2] - q[0, :2]
    heading = np.degrees(np.arctan2(move[1], move[0])) if np.linalg.norm(move) > 0.5 else 0.0
    cam.azimuth = heading + 90.0                                         # side view
    out = args.out or os.path.join(HERE, "results", "figures", "wbc_contact_forces.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fps = 30.0 / args.slowdown
    smooth = np.zeros(3)
    font = ImageFont.load_default(size=22)
    with media.VideoWriter(out, shape=(args.size[1], args.size[0]), fps=fps, codec="h264") as video:
        for i in range(len(t)):
            set_pose(model, data, q[i], names)
            mj.mj_forward(model, data)
            smooth = 0.8 * smooth + 0.2 * q[i, :3] if i else q[i, :3].copy()          # camera follows the base smoothly
            cam.lookat[:] = [smooth[0], smooth[1], 0.7]
            renderer.update_scene(data, camera=cam)
            for k in range(2):
                fz = F[i, k, 2]
                if fz > 5.0:
                    start = cop[i, k] if np.isfinite(cop[i, k]).all() else sole[i, k]
                    add_arrow(renderer.scene, start, start + args.scale * F[i, k], COLORS[k], 0.03)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            txt = [f"clip {d['clip']}   t = {t[i]:.2f} s   contact: {mode_names[mode[i]]}",
                   f"left foot  Fz = {F[i, 0, 2] / W:4.2f} body weights", f"right foot Fz = {F[i, 1, 2] / W:4.2f} body weights"]
            for j, line in enumerate(txt):
                color = (255, 255, 255) if j == 0 else tuple(int(255 * c) for c in COLORS[j - 1][:3])
                draw.text((20, 18 + 32 * j), line, font=font, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
            video.add_image(np.asarray(image))
    print(f"wrote {out}: {len(t)} frames at {fps:.0f} fps ({len(t) / fps:.1f} s), {args.size[0]}x{args.size[1]}")


if __name__ == "__main__":
    main()
