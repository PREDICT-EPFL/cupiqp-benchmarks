"""Generate batched whole-body-control QPs from LAFAN1 run / sprint trajectories retargeted to the Unitree G1.

For every valid frame of every clip (``raw/g1/<clip>.csv``, see ``download_lafan1.py``; the clips are ``DEFAULT_CLIPS``) one inverse-dynamics QP (``wbc_qp.py``) is
built at ``q = q_ref``, ``v = v_ref`` with the reference acceleration from a Savitzky-Golay filter, classified by its foot contact mode
(left support, right support, flight, double support) and solved with a float64 CPU reference solver (Clarabel). All contact modes share ONE unified QP
(same size, constraint layout and cost pattern, see ``wbc_qp.py``), saved in ``data/unified.npz`` with the contact mode of every QP,
and ``data/summary.json`` holds the filtering counts,
parameters and numerical ranges. Diagnostic plots of the contact inference are written to ``results/figures/diagnostics/``.

    python benchmarks/wbc/generate_wbc_problems.py
    python benchmarks/wbc/generate_wbc_problems.py --clips run1_subject2 sprint1_subject2
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict

import numpy as np

# Frames with infeasible QPs are expected (the motion asks for more than the contacts can give); they are counted in summary.json.
warnings.filterwarnings("ignore", message="Clarabel.rs terminated with status")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Dynamic motions without ground contact of the body (hands, knees, torso): running, sprinting, jumping, fighting and fast dancing.
DEFAULT_CLIPS = ["run1_subject2", "run1_subject5", "run2_subject1", "run2_subject4", "sprint1_subject2", "sprint1_subject4",
                 "jumps1_subject1", "jumps1_subject5", "fight1_subject2", "fight1_subject5",
                 "fightAndSports1_subject1", "fightAndSports1_subject4", "dance2_subject1"]

DATASET = dict(url="https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset",
               license="CC BY-NC-ND 4.0 (LAFAN1, Ubisoft); not redistributed here",
               source_motion="Ubisoft LAFAN1", robot="Unitree G1, 29 DoF, free-floating base", rate_hz=30)


def process_clip(job):
    """Preprocess one clip and build and solve all its QPs. Returns a dict of per-mode lists, counts and diagnostics."""
    path, cfg = job
    import pinocchio as pin
    import qpsolvers
    from contact_detection import MODES, classify, hysteresis, sole_kinematics
    from preprocess_lafan1 import DT_SOURCE, check_joint_order, load_clip, references
    from wbc_qp import FEET, NA, NV, WbcParams, build_qp, load_g1, split

    name = os.path.splitext(os.path.basename(path))[0]
    g = load_g1(); m = g.model
    joint_order = check_joint_order(m)
    q = load_clip(path, m)
    T = len(q)
    v, a, edge = references(m, q, DT_SOURCE, cfg["window"], cfg["polyorder"])
    counts = dict(raw=T)
    keep = np.zeros(T, bool); keep[edge:T - edge] = True
    counts["edge_window"] = int(T - keep.sum())

    # static padding at both ends: trim until the robot moves
    speed_base = np.linalg.norm(np.nan_to_num(v[:, :3]), axis=1)
    speed_joint = np.linalg.norm(np.nan_to_num(v[:, 6:]), axis=1)
    moving = (speed_base > cfg["static_base_speed"]) | (speed_joint > cfg["static_joint_speed"])
    first, last = (np.flatnonzero(moving & keep)[[0, -1]] if (moving & keep).any() else (0, -1))
    trimmed = keep.copy(); trimmed[:first] = False; trimmed[last + 1:] = False
    counts["static_padding"] = int(keep.sum() - trimmed.sum()); keep = trimmed

    lo_q, hi_q = m.lowerPositionLimit[7:], m.upperPositionLimit[7:]
    bad = np.zeros(T, bool)
    reasons = {}
    def flag(name_, cond):
        cond = cond & keep & ~bad
        reasons[name_] = int(cond.sum()); bad[cond] = True
    with np.errstate(invalid="ignore"):
        flag("joint_position_outside_limits", ((q[:, 7:] < lo_q - cfg["limit_tol"]) | (q[:, 7:] > hi_q + cfg["limit_tol"])).any(1))
        flag("base_too_low_(ground_contact)", q[:, 2] < cfg["min_base_height"])
        flag("joint_velocity_implausible", (np.abs(v[:, 6:]) > cfg["vel_factor"] * m.velocityLimit[6:]).any(1))
        flag("joint_acceleration_implausible", (np.abs(a[:, 6:]) > cfg["max_joint_acc"]).any(1))
        flag("base_acceleration_implausible", np.linalg.norm(a[:, :3], axis=1) > cfg["max_base_acc"])
    counts.update(reasons); keep &= ~bad

    # contact inference on the frames that survive (heights and speeds from forward kinematics)
    idx_all = np.flatnonzero(~np.isnan(v[:, 0]))
    fids = [g.sole["left"], g.sole["right"]]
    z, sp = sole_kinematics(m, g.data, q[idx_all], v[idx_all], fids, pin)
    ground = np.percentile(z.min(1), cfg["ground_percentile"])
    height = z - ground
    left = hysteresis(height[:, 0], sp[:, 0], cfg["h_enter"], cfg["h_exit"], cfg["v_enter"], cfg["v_exit"], cfg["min_contact"], cfg["min_gap"])
    right = hysteresis(height[:, 1], sp[:, 1], cfg["h_enter"], cfg["h_exit"], cfg["v_enter"], cfg["v_exit"], cfg["min_contact"], cfg["min_gap"])
    mode_all = np.full(T, -1); mode_all[idx_all] = classify(left, right)

    # body-ground contact (hands, knees or torso on the ground): rejected, with a margin of a few frames around it
    parts = [(m.getFrameId(f"{s_}_{n_}_link"), th) for s_ in FEET for n_, th in (("wrist_yaw", cfg["body_contact_height"]), ("knee", cfg["body_contact_height"]))]
    parts.append((g.torso, cfg["torso_contact_height"]))
    low = np.zeros(len(idx_all), bool)
    for i, t_ in enumerate(idx_all):
        pin.forwardKinematics(m, g.data, q[t_]); pin.updateFramePlacements(m, g.data)
        low[i] = any(g.data.oMf[f_].translation[2] - ground < th for f_, th in parts)
    low = np.convolve(low.astype(int), np.ones(2 * cfg["body_contact_margin"] + 1, int), mode="same") > 0
    body_low = np.zeros(T, bool); body_low[idx_all] = low
    counts["body_ground_contact"] = int((body_low & keep).sum()); keep &= ~body_low
    contacts_of = {0: ("left",), 1: ("right",), 2: (), 3: ("left", "right")}

    p = WbcParams(**cfg["wbc"])
    D = dict(P=[], p=[], A=[], b=[], G=[], h=[], x_l=[], x_u=[], z=[], q=[], v=[], a=[], frame=[], res=[], mode=[])
    failures = []
    t0 = time.perf_counter()
    for t in np.flatnonzero(keep):
        md = int(mode_all[t])
        qp = build_qp(g, q[t], v[t], a[t], contacts_of[md], p)
        prob = qpsolvers.Problem(qp["P"], qp["p"], qp["G"], qp["h_u"], qp["A"], qp["b"], lb=qp["x_l"], ub=qp["x_u"])
        stats = dict(clip=name, frame=int(t), mode=MODES[md], n=int(qp["P"].shape[0]), P_max=float(np.abs(qp["P"]).max()))
        try:
            res = qpsolvers.solve_problem(prob, solver="clarabel", tol_gap_abs=cfg["ref_tol"], tol_gap_rel=cfg["ref_tol"], tol_feas=cfg["ref_tol"])
            ok = bool(res.found)
        except Exception as e:                                                   # noqa: BLE001
            ok, res = False, None
            stats["error"] = repr(e)[:100]
        if not ok:
            st = getattr(res, "extras", {}).get("status", "") if res is not None else ""
            stats["failure"] = f"Clarabel status {getattr(st, 'name', st) or 'unknown'}"
            failures.append(stats); continue
        zs = res.x
        r_eq = float(np.abs(qp["A"] @ zs - qp["b"]).max())
        r_in = float(max(0.0, (qp["G"] @ zs - qp["h_u"]).max())) if len(qp["h_u"]) else 0.0
        r_bd = float(max(0.0, (qp["x_l"] - zs).max(), (zs - qp["x_u"]).max()))
        grad = qp["P"] @ zs + qp["p"] + qp["A"].T @ res.y + (qp["G"].T @ res.z if len(qp["h_u"]) else 0.0)
        r_dual = float(np.abs(grad + res.z_box).max()) if res.z_box is not None else float(np.abs(grad).max())
        # wrench constraints of the active contacts (the pyramid rows hold by construction; check fz >= 0 explicitly)
        _, _, lam = split(zs)
        r_fz = float(max(0.0, -lam[:, 2].min()))
        for key in ("P", "p", "A", "b", "G", "x_l", "x_u"):
            D[key].append(qp[key])
        D["h"].append(qp["h_u"]); D["z"].append(zs); D["q"].append(q[t]); D["v"].append(v[t]); D["a"].append(a[t])
        D["frame"].append(int(t)); D["res"].append([r_eq, r_in, r_bd, r_dual, r_fz]); D["mode"].append(md)
    solve_time = time.perf_counter() - t0
    counts["reference_failures"] = len(failures)

    # diagnostics figure
    diag = dict(t=idx_all * DT_SOURCE, height=height, speed=sp, left=left, right=right, base_speed=np.linalg.norm(v[idx_all, :3], axis=1),
                mode=mode_all[idx_all], kept=keep[idx_all], ground=float(ground))
    return dict(clip=name, counts=counts, out=D, failures=failures, diag=diag, joint_order=joint_order, solve_time=solve_time,
                model_frames=dict(left=m.frames[g.sole["left"]].name, right=m.frames[g.sole["right"]].name, torso=m.frames[g.torso].name, base=m.frames[g.base].name))


def plot_diagnostics(result, cfg, out_dir, window=8.0):
    """Sole heights and speeds, inferred contacts and base speed over ``window`` seconds around the fastest base speed.

    The background colour is the inferred contact mode; frames dropped by the filters are hatched.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from contact_detection import MODES
    d = result["diag"]
    t = d["t"]
    t0 = float(np.clip(t[np.argmax(d["base_speed"])] - window / 2, t[0], max(t[0], t[-1] - window)))
    sel = (t >= t0) & (t <= t0 + window)
    colors = ["#56B4E9", "#E69F00", "#CC79A7", "#009E73"]
    fig, ax = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(t[sel], d["height"][sel, 0], label="left sole"); ax[0].plot(t[sel], d["height"][sel, 1], label="right sole")
    ax[0].axhline(cfg["h_enter"], color="k", lw=0.6, ls="--"); ax[0].axhline(cfg["h_exit"], color="k", lw=0.6, ls=":")
    ax[0].set_ylim(0, 0.2); ax[0].set_ylabel("sole height [m]"); ax[0].legend(loc="upper right", ncol=2)
    ax[1].plot(t[sel], d["speed"][sel, 0]); ax[1].plot(t[sel], d["speed"][sel, 1])
    ax[1].axhline(cfg["v_enter"], color="k", lw=0.6, ls="--"); ax[1].axhline(cfg["v_exit"], color="k", lw=0.6, ls=":")
    ax[1].set_ylim(0, 4); ax[1].set_ylabel("sole speed [m/s]")
    ax[2].step(t[sel], d["left"][sel] * 1.0 + 1.5, where="post"); ax[2].step(t[sel], d["right"][sel] * 1.0, where="post")
    ax[2].set_yticks([0.5, 2.0]); ax[2].set_yticklabels(["right", "left"]); ax[2].set_ylabel("contact")
    ax[3].plot(t[sel], d["base_speed"][sel]); ax[3].set_ylabel("base speed [m/s]"); ax[3].set_xlabel("time [s]")
    mode, kept = d["mode"][sel], d["kept"][sel]
    ts = t[sel]
    for a_ in ax:
        for s, e in _runs_all(mode):
            a_.axvspan(ts[s], ts[min(e, len(ts) - 1)], color=colors[mode[s]], alpha=0.15, lw=0)
        for s, e in _runs(~kept):
            a_.axvspan(ts[s], ts[min(e, len(ts) - 1)], facecolor="none", edgecolor="red", hatch="//", lw=0)
    ax[0].legend(handles=[Patch(color=colors[i], alpha=0.3, label=m_) for i, m_ in enumerate(MODES)] + ax[0].get_legend_handles_labels()[0],
                 loc="upper left", ncol=3, fontsize=7)
    full = np.bincount(d["mode"][d["mode"] >= 0], minlength=4)
    fig.suptitle(f"{result['clip']}: ground {d['ground']:.3f} m; whole clip " + ", ".join(f"{m_}={n}" for m_, n in zip(MODES, full)))
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{result['clip']}.pdf"), bbox_inches="tight")
    plt.close(fig)


def _runs_all(x):
    """Runs of equal values ``[(start, stop)]`` of an integer array."""
    edges = np.flatnonzero(np.diff(x)) + 1
    starts = np.concatenate([[0], edges]); stops = np.concatenate([edges, [len(x)]])
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def _runs(x):
    edges = np.flatnonzero(np.diff(x.astype(int))) + 1
    starts = np.concatenate([[0], edges]); stops = np.concatenate([edges, [len(x)]])
    return [(int(a), int(b)) for a, b in zip(starts, stops) if x[a]]


def ranges(arr):
    arr = np.asarray(arr)
    f = arr[np.isfinite(arr)]
    if f.size == 0:
        return None
    nz = np.abs(f[f != 0])
    return dict(min=float(f.min()), max=float(f.max()), abs_min_nonzero=float(nz.min()) if len(nz) else 0.0, p1=float(np.percentile(f, 1)), p99=float(np.percentile(f, 99)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=os.path.join(HERE, "raw", "g1"))
    ap.add_argument("--clips", nargs="*", default=DEFAULT_CLIPS, help="clip names in --raw (default: DEFAULT_CLIPS)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--fig-dir", default=os.path.join(HERE, "results", "figures", "diagnostics"))
    ap.add_argument("--processes", type=int, default=6)
    # derivatives and frame filters
    ap.add_argument("--window", type=int, default=9, help="Savitzky-Golay window (frames)")
    ap.add_argument("--polyorder", type=int, default=3)
    ap.add_argument("--static-base-speed", type=float, default=0.1, help="m/s; below this and the joint speed the robot is static")
    ap.add_argument("--static-joint-speed", type=float, default=0.3, help="rad/s (norm of the joint velocities)")
    ap.add_argument("--limit-tol", type=float, default=1e-3, help="rad tolerance of the joint position limits")
    ap.add_argument("--min-base-height", type=float, default=0.45, help="m; lower base: body-ground contact, rejected")
    ap.add_argument("--body-contact-height", type=float, default=0.05, help="m above the ground; a wrist or knee lower than this is ground contact")
    ap.add_argument("--torso-contact-height", type=float, default=0.15, help="m above the ground (torso link origin)")
    ap.add_argument("--body-contact-margin", type=int, default=3, help="frames rejected around a body-ground contact")
    ap.add_argument("--vel-factor", type=float, default=1.0, help="reject frames with a joint velocity above this factor of the limit")
    ap.add_argument("--max-joint-acc", type=float, default=500.0, help="rad/s^2")
    ap.add_argument("--max-base-acc", type=float, default=100.0, help="m/s^2")
    # contact inference
    ap.add_argument("--h-enter", type=float, default=0.03); ap.add_argument("--h-exit", type=float, default=0.05)
    ap.add_argument("--v-enter", type=float, default=0.6); ap.add_argument("--v-exit", type=float, default=1.0)
    ap.add_argument("--min-contact", type=int, default=2); ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--ground-percentile", type=float, default=1.0)
    ap.add_argument("--ref-tol", type=float, default=1e-9, help="tolerance of the float64 reference solver")
    # WBC
    ap.add_argument("--dt-wbc", type=float, default=0.02)
    ap.add_argument("--mu", type=float, default=0.7)
    ap.add_argument("--mu-z", type=float, default=0.05)
    args = ap.parse_args()

    from contact_detection import MODES
    from wbc_qp import WbcParams
    wbc = WbcParams(dt_wbc=args.dt_wbc, mu=args.mu, mu_z=args.mu_z)
    cfg = dict(window=args.window, polyorder=args.polyorder, static_base_speed=args.static_base_speed, static_joint_speed=args.static_joint_speed,
               limit_tol=args.limit_tol, min_base_height=args.min_base_height, vel_factor=args.vel_factor, max_joint_acc=args.max_joint_acc,
               max_base_acc=args.max_base_acc, body_contact_height=args.body_contact_height, torso_contact_height=args.torso_contact_height,
               body_contact_margin=args.body_contact_margin, h_enter=args.h_enter, h_exit=args.h_exit, v_enter=args.v_enter, v_exit=args.v_exit,
               min_contact=args.min_contact, min_gap=args.min_gap, ground_percentile=args.ground_percentile, ref_tol=args.ref_tol, wbc=asdict(wbc))
    files = sorted(glob.glob(os.path.join(args.raw, "*.csv")))
    files = [f for f in files if os.path.basename(f)[:-4] in args.clips]
    if not files:
        raise SystemExit(f"no clips found in {args.raw}; run download_lafan1.py first")
    print(f"{len(files)} clips: {[os.path.basename(f)[:-4] for f in files]}")
    with mp.get_context("spawn").Pool(min(args.processes, len(files))) as pool:
        results = pool.map(process_clip, [(f, cfg) for f in files])
    results.sort(key=lambda r: r["clip"])                                         # deterministic order

    os.makedirs(args.out_dir, exist_ok=True)
    summary = dict(dataset=DATASET, command=" ".join(sys.argv), config=cfg, clips=[], failures=[], modes={}, joint_order=results[0]["joint_order"],
                   frame_names=results[0]["model_frames"], versions=_versions())
    for r in results:
        plot_diagnostics(r, cfg, args.fig_dir)
        summary["clips"].append(dict(clip=r["clip"], counts=r["counts"], solve_time_s=r["solve_time"]))
        summary["failures"] += r["failures"]
    clip_names = [r["clip"] for r in results]
    parts = [r["out"] for r in results]
    N = sum(len(p_["frame"]) for p_ in parts)
    stack = lambda k: np.concatenate([np.array(p_[k]) for p_ in parts if len(p_[k])])
    clip_idx = np.concatenate([[i] * len(p_["frame"]) for i, p_ in enumerate(parts)]).astype(int)
    frame, mode = stack("frame"), stack("mode")
    arrays = dict(P=stack("P"), p=stack("p"), A=stack("A"), b=stack("b"), G=stack("G"), h=stack("h"), x_l=stack("x_l"), x_u=stack("x_u"),
                  z_ref=stack("z"), residuals=stack("res"), q_state=stack("q"), v_state=stack("v"), q_ref=stack("q"), v_ref=stack("v"), a_ref=stack("a"),
                  contact_mode=mode, clip=clip_idx, source_frame=frame, source_time=frame / 30.0)
    np.savez_compressed(os.path.join(args.out_dir, "unified.npz"), **arrays, clip_names=np.array(clip_names), mode_names=np.array(MODES))
    P = arrays["P"]
    eig = np.linalg.eigvalsh(P[:: max(1, N // 400)])
    summary["unified"] = dict(
        count=int(N), n=int(P.shape[1]), m_eq=int(arrays["A"].shape[1]), m_ineq=int(arrays["G"].shape[1]),
        symmetric_error=float(np.abs(P - P.transpose(0, 2, 1)).max()), min_eigenvalue=float(eig.min()), max_eigenvalue=float(eig.max()),
        ranges=dict(P=ranges(P), p=ranges(arrays["p"]), A=ranges(arrays["A"]), b=ranges(arrays["b"]), G=ranges(arrays["G"]),
                    x_u_finite=ranges(np.where(np.isfinite(arrays["x_u"]), arrays["x_u"], np.nan)), a_ref=ranges(arrays["a_ref"]),
                    v_ref=ranges(arrays["v_ref"]), z_ref=ranges(arrays["z_ref"])),
        reference_residual_max=dict(zip(["equality", "inequality", "bounds", "stationarity", "negative_fz"], arrays["residuals"].max(0).tolist())))
    for md, name_ in enumerate(MODES):
        summary["modes"][name_] = dict(count=int((mode == md).sum()))
    total = N
    summary["total_qps"] = int(total)
    summary["shortfall_vs_20000"] = int(max(0, 20000 - total))
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print_summary(summary)


def _versions():
    import pinocchio, qpsolvers, scipy
    v = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pinocchio=pinocchio.__version__, qpsolvers=qpsolvers.__version__)
    try:
        import clarabel; v["clarabel"] = clarabel.__version__
    except Exception:                                                               # noqa: BLE001
        pass
    try:
        import robot_descriptions.g1_description as g
        v["g1_description"] = getattr(g, "PACKAGE_PATH", "") or getattr(g, "REPOSITORY_PATH", "")
    except Exception:                                                               # noqa: BLE001
        pass
    return v


def print_summary(s):
    print("\nclip counts (raw -> reasons)")
    for c in s["clips"]:
        print(f"  {c['clip']:18s} " + ", ".join(f"{k}={v}" for k, v in c["counts"].items()))
    u = s["unified"]
    print(f"\nunified QP: N={u['count']} n={u['n']} eq={u['m_eq']} ineq={u['m_ineq']} eig[{u['min_eigenvalue']:.1e},{u['max_eigenvalue']:.1e}] "
          f"ref residual max {max(u['reference_residual_max'].values()):.1e}")
    print("frames per contact mode: " + ", ".join(f"{k}={v['count']}" for k, v in s["modes"].items()))
    print(f"\ntotal QPs {s['total_qps']} (shortfall to 20000: {s['shortfall_vs_20000']}); reference failures {len(s['failures'])}")


if __name__ == "__main__":
    main()
