"""Real-time video of the closed-loop tracking of the initial and the learned MPC weights on one held-out member, side by side, on a dark scene.

    MUJOCO_GL=egl python render_video.py --run outputs/development_cupiqp        # writes videos/development_cupiqp_initial_vs_learned.mp4

The states are those of the held-out rollouts that ``evaluate.py`` saved (the simulated plant of this benchmark); they are drawn with the Crazyflie 2 meshes of MuJoCo Menagerie rendered with
MuJoCo (not part of any timing). The states are saved at the 20 Hz control rate and linearly interpolated to 50 frames per second; one video second is one simulated second. The grey curve is
the reference figure-8 and the green dot the reference position; the drone is drawn DRONE_SCALE times larger than real. The scene is dark (gradient sky, dark checkerboard floor, as in the other
videos of the project) and framed tightly around the two figure-eights.
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CF2_XML = os.path.join(os.path.expanduser("~"), ".cache", "robot_descriptions", "mujoco_menagerie", "bitcraze_crazyflie_2", "cf2.xml")   # fetched by robot_descriptions
FPS = 50
DRONE_SCALE = 4.5
ORANGE, BLUE = (1.00, 0.62, 0.18), (0.36, 0.68, 1.00)          # initial and learned weights (propellers and trails)


def interpolate(x, dt, fps):
    t = np.arange(0, (len(x) - 1) * dt + 1e-9, 1.0 / fps)
    return np.stack([np.interp(t, dt * np.arange(len(x)), x[:, i]) for i in range(x.shape[1])], axis=1)


def euler_to_quat_wxyz(eta):
    from scipy.spatial.transform import Rotation as R
    sh = eta.shape[:-1]
    q = R.from_euler("ZYX", np.stack([eta[..., 2], eta[..., 1], eta[..., 0]], -1).reshape(-1, 3)).as_quat()
    return np.concatenate([q[:, 3:4], q[:, :3]], axis=1).reshape(*sh, 4)


def frame_qpos(states, offsets):
    """Newton states (n, 12) (position, velocity, Euler angles, rates) -> MuJoCo qpos (n * 7,)."""
    pos = states[:, 0:3] + offsets
    return np.concatenate([pos, euler_to_quat_wxyz(states[:, 6:9])], axis=1).reshape(-1)


def font(px):
    from PIL import ImageFont
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", px)


class Camera:
    """Free camera and its pinhole projection (matches ``mujoco.Renderer``'s frustum), used to draw overlays on the raster."""

    def __init__(self, lookat, distance, azimuth, elevation, width, height, fovy=40.0):
        self.lookat, self.distance, self.azimuth, self.elevation = np.asarray(lookat, float), distance, azimuth, elevation
        self.width, self.height, self.fovy = width, height, fovy
        az, el = np.radians(azimuth), np.radians(elevation)
        self.forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.pos = self.lookat - distance * self.forward
        right = np.cross(self.forward, [0, 0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)

    def mj_camera(self):
        import mujoco
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.lookat
        cam.distance, cam.azimuth, cam.elevation = self.distance, self.azimuth, self.elevation
        return cam

    def project(self, pts):
        v = np.asarray(pts, float) - self.pos
        z = v @ self.forward
        x, y = v @ self.right, v @ self.up
        f = 1.0 / np.tan(np.radians(self.fovy) / 2)
        sx = f * (self.height / self.width) * x / z
        sy = f * y / z
        return np.stack([(sx * 0.5 + 0.5) * self.width, (1 - (sy * 0.5 + 0.5)) * self.height], axis=-1)


def build_scene_dark(n, width, height, scale, colors):
    """Dark studio: gradient sky, dark checkerboard floor with a faint reflection, soft directional light with shadows, ``n`` Crazyflies (free bodies ``drone_k``) with tinted propellers."""
    import mujoco
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    spec.visual.global_.fovy = 40.0
    spec.stat.extent = 30.0
    spec.stat.center = [0.0, 0.0, 0.5]
    spec.visual.quality.shadowsize = 8192
    spec.visual.headlight.ambient = [0.34, 0.35, 0.40]
    spec.visual.headlight.diffuse = [0.40, 0.40, 0.44]
    spec.visual.headlight.specular = [0.05, 0.05, 0.06]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.16, 0.17, 0.24], rgb2=[0.015, 0.015, 0.03], width=512, height=3072)
    spec.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.19, 0.20, 0.26], rgb2=[0.14, 0.15, 0.20], width=512, height=512,
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.10, 0.11, 0.15])
    mat = spec.add_material(name="floor", texrepeat=[2.0, 2.0], texuniform=True, reflectance=0.12, specular=0.15)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[300, 300, 0.1], material="floor", contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[-4, -8, 12], dir=[0.30, 0.55, -0.9], castshadow=1, diffuse=[0.62, 0.62, 0.66], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    cf = mujoco.MjSpec.from_file(CF2_XML)
    visual = [g for g in cf.worldbody.bodies[0].geoms if g.group == 2]
    mats = {m.name: np.array(m.rgba) for m in cf.materials}
    spec.meshdir = os.path.join(os.path.dirname(CF2_XML), "assets")
    for g in visual:
        spec.add_mesh(name=g.meshname, file=g.meshname + ".obj", scale=[scale, scale, scale])
    for k in range(n):
        body = spec.worldbody.add_body(name=f"drone_{k}")
        body.add_freejoint()
        for g in visual:
            rgba = mats[g.material].copy()
            if g.material == "propeller_plastic":
                rgba[:3] = 0.15 * rgba[:3] + 0.85 * np.array(colors[k])
            body.add_geom(name=f"d{k}_{g.meshname}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=g.meshname, pos=np.array(g.pos) * scale, quat=g.quat, rgba=rgba, contype=0, conaffinity=0, mass=1e-4)
    model = spec.compile()
    return model, mujoco.MjData(model)


def render_dark(states, ref, offsets, colors, labels, out_path, size, title, subtitle, tail_text, cam_kw, supersample=1, trail_len=80):
    """Render ``states`` (T, n, 12) with the reference curve; ``labels`` are the per-figure captions drawn above every figure-eight."""
    import mediapy as media
    import mujoco
    from PIL import Image, ImageDraw
    T, n, _ = states.shape
    W, H = size[0] * supersample, size[1] * supersample
    model, data = build_scene_dark(n, W, H, DRONE_SCALE, colors)
    renderer = mujoco.Renderer(model, H, W, max_geom=30000)
    k_ = W / 1920.0
    f_title, f_sub, f_lab, f_tail = font(int(40 * k_)), font(int(27 * k_)), font(int(34 * k_)), font(int(30 * k_))
    frames = []
    uniq = np.unique(offsets, axis=0)
    for t in range(T):
        frac = t / max(T - 1, 1)
        cam = Camera(lookat=cam_kw["lookat"], distance=cam_kw["distance"], azimuth=cam_kw["az0"] + cam_kw["daz"] * frac, elevation=cam_kw["elevation"], width=W, height=H, fovy=40.0)
        data.qpos[:] = frame_qpos(states[t], offsets)
        mujoco.mj_kinematics(model, data)
        renderer.update_scene(data, cam.mj_camera())
        im = Image.fromarray(renderer.render().copy()).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for o in uniq:                                                              # reference figure-8
            pts = cam.project(ref + o)
            d.line([tuple(p) for p in pts], fill=(205, 210, 228, 150), width=max(2, int(3.5 * k_)))
        for o in uniq:                                                              # reference position
            p = cam.project(ref[min(t, len(ref) - 1)] + o)
            r0 = 11 * k_
            d.ellipse([p[0] - r0, p[1] - r0, p[0] + r0, p[1] + r0], fill=(70, 220, 130, 255), outline=(255, 255, 255, 255), width=max(1, int(2.5 * k_)))
        for b in range(n):                                                          # trails
            seg = states[max(0, t - trail_len):t + 1, b, 0:3] + offsets[b]
            if len(seg) < 2:
                continue
            pts = cam.project(seg)
            col = tuple(int(255 * c) for c in colors[b])
            for i in range(1, len(pts)):
                a = int(235 * (i / len(pts)) ** 1.2)
                d.line([tuple(pts[i - 1]), tuple(pts[i])], fill=col + (a,), width=max(2, int(5 * k_)))
        im = Image.alpha_composite(im, ov).convert("RGB")
        d = ImageDraw.Draw(im)
        d.text((int(34 * k_), int(22 * k_)), title, fill=(236, 238, 246), font=f_title)
        d.text((int(34 * k_), int(74 * k_)), subtitle, fill=(160, 166, 184), font=f_sub)
        for (txt, o, col) in labels:                                                # caption above every figure-8
            p = cam.project(np.array(o))
            for li, line in enumerate(txt.split("\n")):
                d.text((p[0] - d.textlength(line, font=f_lab) / 2, p[1] + li * 40 * k_), line, fill=tuple(int(255 * c) for c in col) if li == 0 else (200, 205, 220), font=f_lab)
        for j, line in enumerate(tail_text(t)):
            d.text((int(34 * k_), H - int((54 + 40 * (len(tail_text(t)) - 1 - j)) * k_)), line, fill=(214, 218, 232), font=f_tail)
        frames.append(np.asarray(im.resize(size, Image.LANCZOS) if supersample > 1 else im))
    renderer.close()
    media.write_video(out_path, frames, fps=FPS, qp=18)
    print("wrote", out_path, f"({len(frames)} frames at {FPS} fps = {len(frames) / FPS:.1f} s, real time)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--member", type=int, default=None, help="held-out member (default: median initial error, as in visualize_tracking.py)")
    ap.add_argument("--seconds", type=float, default=None, help="video length (default: the whole rollout)")
    ap.add_argument("--resolution", type=int, nargs=2, default=(1920, 900), help="frame size; the wide default suits two figure-eights side by side")
    ap.add_argument("--supersample", type=int, default=1)
    ap.add_argument("--distance", type=float, default=3.45, help="camera distance (smaller: tighter framing)")
    ap.add_argument("--separation", type=float, default=2.2, help="distance between the two figure-eights [m]")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = np.load(os.path.join(a.run, "eval_heldout.npz"))
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    dt = cfg["timing"]["dt_sim"] * cfg["timing"]["substeps"]
    err0 = np.linalg.norm(d["initial_x"][:, :, :3] - d["initial_ref"][:, :, :3], axis=2)
    rms = np.sqrt((err0[1:] ** 2).mean(0))
    m = a.member if a.member is not None else int(np.argsort(rms)[len(rms) // 2])
    names = ("initial", "trained")
    states = np.stack([interpolate(d[f"{k}_x"][:, m], dt, FPS) for k in names], axis=1)         # (T, 2, 12)
    ref = interpolate(d["trained_ref"][:, m, :3], dt, FPS)
    if a.seconds:
        T = int(a.seconds * FPS)
        states, ref = states[:T], ref[:T]
    T = len(states)
    err = np.linalg.norm(states[:, :, :3] - ref[:T, None, :], axis=2) * 100                      # cm
    colors = [ORANGE, BLUE]
    offsets = np.array([[-a.separation / 2, 0.0, 0.0], [a.separation / 2, 0.0, 0.0]])
    steady = [np.sqrt(np.mean(err[int(2 * FPS):, i] ** 2)) for i in range(2)]
    top = 0.95                                                                                   # captions sit just behind the top of the loops, at the altitude of the reference
    labels = [(f"initial weights\nerror after 2 s: {steady[0]:.1f} cm rms", [offsets[0][0], top, 1.0], ORANGE),
              (f"learned weights\nerror after 2 s: {steady[1]:.1f} cm rms", [offsets[1][0], top, 1.0], BLUE)]

    def tail(t):
        return [f"t = {t / FPS:5.2f} s     tracking error   initial {err[min(t, T - 1), 0]:5.1f} cm    learned {err[min(t, T - 1), 1]:5.1f} cm"]

    out = a.out or os.path.join(HERE, "videos", f"{os.path.basename(os.path.normpath(a.run))}_initial_vs_learned.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    render_dark(states, ref, offsets, colors, labels, out, tuple(a.resolution), "Differentiable MPC: initial vs learned cost weights",
                f"held-out figure-8, member {m}; grey curve: reference, green dot: reference position", tail,
                dict(lookat=[0.0, 0.05, 0.8], distance=a.distance, elevation=-55.0, az0=88.0, daz=3.0), supersample=a.supersample)


if __name__ == "__main__":
    main()
