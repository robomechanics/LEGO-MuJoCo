#!/usr/bin/env python3
"""Mass properties: the hardware analysis' Onshape mass model vs. the MuJoCo model.

Hardware: the ICRA analysis pipeline's own massmodel.Model (code.zip, naomi_assembly-2.zip,
onshape_export.zip, unpacked to a cache dir): every Onshape part's mass and COM mapped onto
the URDF's segments (Lhip/Lleg = stator half, Rhip/Rleg = rotor half). The per-part inertia
tensors in onshape_export/parts.json (about each part's COM, part frame) are rotated into
the same base frame with the Onshape->URDF alignment, refit here from the matched COMs.
Sim: Bigfoot/robot.xml (2 bodies: "motor" = stator half, the hip child = rotor half).

Common frame for both, at the zero hip angle: origin on the hip axle nearest the feet
midpoint, x along the axle toward the stator half's foot, z up (perpendicular to the axle,
from the feet toward it), y = z x x (the robot's forward, in attitude.py's convention).

Also compared: the foot soles (lowest point, curvature along y and x), and the standing
pose the mocap measured (results/<session>/attitude/rest_tilt.csv) against the sim's
settled spawn (body pitch about the axle, roll, hip split), with and without the
FOOT_X/FOOT_Y offsets the controllers apply.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import mujoco
import numpy as np

import replay_hw_timeseries as rh
import test_sim_sweep as sweep

ANALYSIS = rh.ANALYSIS
CACHE = Path(os.environ.get("TMPDIR", "/tmp")) / "bigfoot_hw_model"
OUT_DIR = Path("data/inertia_compare")
SOLE_BAND_M = 0.06  # half-width of the sole region fitted for curvature
Z = np.array([0.0, 0.0, 1.0])


# ── hardware ───────────────────────────────────────────────────────────────────
def hardware_model():
    if not (CACHE / "code/massmodel.py").exists():
        for z in ("code.zip", "naomi_assembly-2.zip", "onshape_export.zip"):
            zipfile.ZipFile(ANALYSIS / z).extractall(CACHE)
    sys.path.insert(0, str(CACHE / "code"))
    import massmodel  # noqa: E402

    return massmodel, massmodel.Model()


def kabsch(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t with B ~ R A + t."""
    ac, bc = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ac).T @ (B - bc))
    R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    return R, bc - R @ ac


def hw_bodies(mm, M) -> dict:
    """Per-link mass, COM and inertia (about link COM) in the URDF base frame."""
    parts = {p["name"]: p for p in json.load(open(CACHE / "onshape_export/parts.json"))["parts"]}
    links = [lk for lk in M.mass]
    comw = {}
    for lk in links:
        p = parts[M.onshape_part[lk]]
        Tw = np.array(p["T_world_part"])
        comw[lk] = Tw[:3, :3] @ np.array(p["com"]) + Tw[:3, 3]
    R, t = kabsch(np.array([M.g0[lk] for lk in links]), np.array([comw[lk] for lk in links]))
    fit = max(np.linalg.norm(R @ M.g0[lk] + t - comw[lk]) for lk in links)
    out = {}
    for lk in links:
        p = parts[M.onshape_part[lk]]
        Rw = np.array(p["T_world_part"])[:3, :3]
        I_w = Rw @ np.array(p["inertia"]) @ Rw.T
        out[lk] = (M.mass[lk], M.g0[lk], R.T @ I_w @ R)
    # check the inertia convention against onshape-to-robot's merged URDF link
    m = np.array([v[0] for v in out.values()])
    gw = np.array([comw[lk] for lk in links])
    cw = (m[:, None] * gw).sum(0) / m.sum()
    Iw = sum(R @ out[lk][2] @ R.T + out[lk][0] * shift(comw[lk] - cw) for lk in links)
    return out, float(fit), Iw, (R, t, parts)


def shift(d: np.ndarray) -> np.ndarray:
    """Parallel-axis term per unit mass for offset d."""
    return float(d @ d) * np.eye(3) - np.outer(d, d)


def combine(items) -> tuple[float, np.ndarray, np.ndarray]:
    """[(m, com, I_about_com)] -> total m, com, I about the total com."""
    m = sum(i[0] for i in items)
    c = sum(i[0] * i[1] for i in items) / m
    I = sum(i[2] + i[0] * shift(i[1] - c) for i in items)
    return m, c, I


def frame(axis_pt, axis_dir, stator_foot, rotor_foot) -> tuple[np.ndarray, np.ndarray]:
    """Rows = (x, y, z) unit vectors and origin; see module docstring."""
    a = axis_dir / np.linalg.norm(axis_dir)
    if (stator_foot - axis_pt) @ a < 0:
        a = -a
    mid = 0.5 * (stator_foot + rotor_foot)
    o = axis_pt + ((mid - axis_pt) @ a) * a
    up = o - mid
    up -= (up @ a) * a
    z = up / np.linalg.norm(up)
    return np.vstack([a, np.cross(z, a), z]), o


def to_frame(F, o, m, c, I):
    return m, F @ (c - o), F @ I @ F.T


# ── sim ────────────────────────────────────────────────────────────────────────
def sim_bodies(model: mujoco.MjModel):
    d = mujoco.MjData(model)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0  # freejoint identity: world = stator body frame
    mujoco.mj_forward(model, d)
    hip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, sweep.JOINT_NAME)
    rotor = int(model.jnt_bodyid[hip])
    bodies = {}
    for b, name in ((1, "stator"), (rotor, "rotor")):
        R = d.ximat[b].reshape(3, 3)
        bodies[name] = (float(model.body_mass[b]), d.xipos[b].copy(), R @ np.diag(model.body_inertia[b]) @ R.T)
    return d, bodies, d.xanchor[hip].copy(), d.xaxis[hip].copy(), rotor


def geom_verts(model, d, gid) -> np.ndarray:
    mid = model.geom_dataid[gid]
    v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    return v @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]


def lower_profile(s: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower convex-hull chain of points (s, z): the profile the foot rolls on."""
    from scipy.spatial import ConvexHull

    pts = np.column_stack([s, z])
    hv = pts[ConvexHull(pts).vertices]
    i0, i1 = np.argmin(hv[:, 0]), np.argmax(hv[:, 0])
    n = len(hv)
    a = [hv[(i0 + k) % n] for k in range((i1 - i0) % n + 1)]
    b = [hv[(i0 - k) % n] for k in range((i0 - i1) % n + 1)]
    chain = np.array(min((a, b), key=lambda c: np.mean(np.array(c)[:, 1])))
    o = np.argsort(chain[:, 0])
    return chain[o, 0], chain[o, 1]


def sole(verts_f: np.ndarray) -> dict:
    """Lowest point and rocker radius (lower convex profile) along y (forward) and x (axle)."""
    lo = verts_f[np.argmin(verts_f[:, 2])]
    out = {"bottom_z": float(lo[2]), "bottom_x": float(lo[0]), "bottom_y": float(lo[1]),
           "length_y": float(np.ptp(verts_f[:, 1])), "width_x": float(np.ptp(verts_f[:, 0]))}
    for ax, key in ((1, "radius_y"), (0, "radius_x")):
        s, z = lower_profile(verts_f[:, ax], verts_f[:, 2])
        g = np.linspace(lo[ax] - SOLE_BAND_M, lo[ax] + SOLE_BAND_M, 41)
        g = g[(g >= s[0]) & (g <= s[-1])]
        c2 = np.polyfit(g - lo[ax], np.interp(g, s, z), 2)[0]  # z ~ c2 s^2 -> radius 1/(2 c2)
        out[key] = float(1.0 / (2.0 * c2)) if c2 > 1e-6 else float("inf")
    return out


def sim_rest_tilt(foot_x: float, foot_y: float, F_st: np.ndarray, F_ro: np.ndarray, tweak=None,
                  settle_damping: float = 0.0) -> dict:
    """Settle like the controllers do; pitch of each half's frame-up about the axle vs gravity."""
    rh_foot = (rh.FOOT_X, rh.FOOT_Y)
    rh.FOOT_X, rh.FOOT_Y = foot_x, foot_y
    try:
        ctx, _ = rh.make_ctx(tweak, settle_damping)
    finally:
        rh.FOOT_X, rh.FOOT_Y = rh_foot
    m, d = ctx.model, ctx.data
    hip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, sweep.JOINT_NAME)
    a = d.xmat[1].reshape(3, 3) @ F_st[0]  # stator-frame x (axle toward stator foot), world
    f = np.cross(Z, a)
    f /= np.linalg.norm(f)
    pitch = {}
    for b, Fb in ((1, F_st), (int(m.jnt_bodyid[hip]), F_ro)):
        u = d.xmat[b].reshape(3, 3) @ Fb[2]
        pitch[b] = float(np.degrees(np.arctan2(u @ f, u @ Z)))
    st, ro = pitch[1], pitch[int(m.jnt_bodyid[hip])]
    return {"body_pitch": 0.5 * (st + ro), "stator_pitch": st, "rotor_pitch": ro, "hip_split": st - ro,
            "body_roll": float(np.degrees(np.arcsin(np.clip(a[2], -1, 1)))),
            "hip_deg": float(np.degrees(d.qpos[ctx.qpos_idx])),
            "com_height": float(d.subtree_com[1][2] - min(
                d.geom_xpos[g][2] for g in ctx.foot_collision_geom_ids["right"] + ctx.foot_collision_geom_ids["left"]))}


def hw_rest_tilt() -> dict:
    out = {}
    for se in ("40amp", "43amp", "45amp"):
        rows = list(csv.DictReader((ANALYSIS / "results" / se / "attitude/rest_tilt.csv").open()))
        out[se] = {k: float(np.median([float(r[k]) for r in rows if r[k]]))
                   for k in ("body_pitch", "Lhip_pitch", "Rhip_pitch", "hip_split", "body_roll")}
    return out


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mm, M = hardware_model()
    hb, fit, Iw_check, (R_al, t_al, parts) = hw_bodies(mm, M)

    def hw_foot_verts(lk):  # Onshape mesh at its assembly pose, into the URDF base frame
        p = parts[M.onshape_part[lk]]
        Tw = np.array(p["T_world_part"])
        v = mm.load_stl(str(CACHE / "onshape_export/assets" / p["mesh"])).reshape(-1, 3)
        return (v @ Tw[:3, :3].T + Tw[:3, 3] - t_al) @ R_al

    # hardware frame: feet = the foot links' COMs (Lleg = stator)
    feet = {M.seg_of[lk]: lk for lk in hb if M.mesh.get(lk) in mm.FOOT_MESHES}
    F_hw, o_hw = frame(M.motor_origin_base, M.motor_axis_base, hb[feet["Lleg"]][1], hb[feet["Rleg"]][1])
    hw = {}
    for name, segs in (("stator", ("Lhip", "Lleg")), ("rotor", ("Rhip", "Rleg")),
                       ("whole", ("Lhip", "Lleg", "Rhip", "Rleg"))):
        hw[name] = to_frame(F_hw, o_hw, *combine([hb[lk] for lk in hb if M.seg_of[lk] in segs]))
    hw_sole = {}
    hw_v = {}
    for seg, lk in feet.items():
        hw_v[seg] = (hw_foot_verts(lk) - o_hw) @ F_hw.T
        hw_sole["stator" if seg == "Lleg" else "rotor"] = sole(hw_v[seg])

    # sim
    model = mujoco.MjModel.from_xml_path(str(rh.MODEL_XML))
    d, sb, anchor, axis, rotor_id = sim_bodies(model)
    gid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("right_foot_1_col", "left_foot_1_col")}
    st_foot, ro_foot = (gid["right_foot_1_col"], gid["left_foot_1_col"])
    assert model.geom_bodyid[st_foot] == 1 and model.geom_bodyid[ro_foot] == rotor_id
    F_sim, o_sim = frame(anchor, axis, d.geom_xpos[st_foot], d.geom_xpos[ro_foot])
    sim = {k: to_frame(F_sim, o_sim, *v) for k, v in sb.items()}
    sim["whole"] = to_frame(F_sim, o_sim, *combine(list(sb.values())))
    sim_sole = {k: sole((geom_verts(model, d, g) - o_sim) @ F_sim.T)
                for k, g in (("stator", st_foot), ("rotor", ro_foot))}
    feet_f = {"hw": {k: F_hw @ (hb[feet[s]][1] - o_hw) for k, s in (("stator", "Lleg"), ("rotor", "Rleg"))},
              "sim": {k: F_sim @ (d.geom_xpos[g] - o_sim) for k, g in (("stator", st_foot), ("rotor", ro_foot))}}

    # per-body frames (each half's x/z at zero hip, in its own body coordinates) for rest tilt
    R_st, R_ro = d.xmat[1].reshape(3, 3), d.xmat[rotor_id].reshape(3, 3)
    F_st, F_ro = F_sim @ R_st, F_sim @ R_ro  # rows: frame axes in each body's coordinates
    rest = {"hardware": hw_rest_tilt(),
            "sim (no foot offsets)": sim_rest_tilt(0.0, 0.0, F_st, F_ro),
            f"sim (foot offsets {rh.FOOT_X:+.3f}/{rh.FOOT_Y:+.3f})": sim_rest_tilt(rh.FOOT_X, rh.FOOT_Y, F_st, F_ro)}

    (OUT_DIR / "hardware_halves.json").write_text(json.dumps({
        "frame": "x = hip axle toward the stator foot, y = Z x x (forward), z = up; origin on the axle",
        "halves": {k: {"mass": hw[k][0], "com": hw[k][1].tolist(), "inertia": hw[k][2].tolist()}
                   for k in ("stator", "rotor")},
        "foot_com": {k: v.tolist() for k, v in feet_f["hw"].items()},
        "rest_tilt": rest["hardware"],
    }, indent=1))
    report(hw, sim, hw_sole, sim_sole, feet_f, rest, fit, Iw_check)
    plot(hw, sim, hw_sole, sim_sole, feet_f, rest, hw_v, model, d, F_sim, o_sim, st_foot, ro_foot)


def report(hw, sim, hw_sole, sim_sole, feet_f, rest, fit, Iw_check) -> None:
    lines = [f"Onshape->URDF alignment refit: max COM residual {1e3 * fit:.2f} mm",
             f"Inertia convention check, merged about COM (Onshape frame) diag: {np.round(np.diag(Iw_check), 4)} "
             "vs onshape_export/bigfoot.urdf 1.36809 1.62654 0.442327", "",
             "Frame: x = axle (toward stator foot), y = forward, z = up; origin on the axle. "
             "Inertia about each body's own COM; I_axle about the hip axle.", ""]
    hdr = f"{'':8s} {'':4s} {'mass':>6s} {'com_x':>7s} {'com_y':>7s} {'com_z':>7s} {'Ixx':>7s} {'Iyy':>7s} {'Izz':>7s} {'Ixy':>7s} {'Ixz':>7s} {'Iyz':>7s} {'I_axle':>7s}"
    lines.append(hdr)
    rows = []
    for part in ("stator", "rotor", "whole"):
        for src, data in (("hw", hw), ("sim", sim)):
            m, c, I = data[part]
            ia = I[0, 0] + m * (c[1] ** 2 + c[2] ** 2)
            vals = [m, *c, I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2], ia]
            rows.append(dict(part=part, source=src, **dict(zip(
                ("mass_kg", "com_x", "com_y", "com_z", "Ixx", "Iyy", "Izz", "Ixy", "Ixz", "Iyz", "I_axle"), vals))))
            lines.append(f"{part:8s} {src:4s} " + " ".join(f"{v:7.4f}" if abs(v) < 10 else f"{v:7.3f}" for v in vals))
        lines.append("")
    lines.append("Foot COM / sole (frame coords, m; radius = sole curvature radius near the lowest point)")
    for half in ("stator", "rotor"):
        for src, s, ff in (("hw", hw_sole, feet_f["hw"]), ("sim", sim_sole, feet_f["sim"])):
            f = ff[half]
            lines.append(f"  {half:6s} {src:3s} foot com ({f[0]:+.4f}, {f[1]:+.4f}, {f[2]:+.4f})  "
                         + "  ".join(f"{k} {v:+.4f}" for k, v in s[half].items()))
    lines += ["", "Standing pose (deg; hardware = median over takes, mocap; sim = settled spawn)"]
    for k, v in rest.items():
        if k == "hardware":
            for se, r in v.items():
                lines.append(f"  hardware {se}: " + "  ".join(f"{a} {b:+.2f}" for a, b in r.items()))
        else:
            lines.append(f"  {k}: " + "  ".join(f"{a} {b:+.3f}" for a, b in v.items()))
    text = "\n".join(lines)
    print(text)
    (OUT_DIR / "report.txt").write_text(text + "\n")
    with (OUT_DIR / "mass_properties.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def plot(hw, sim, hw_sole, sim_sole, feet_f, rest, hw_v, model, d, F_sim, o_sim, st_foot, ro_foot) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    ink, muted, surf = "#0b0b0b", "#52514e", "#fcfcfb"
    C = {"hw": "#2a78d6", "sim": "#eb6834"}
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3)
    ax_front, ax_side = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_I, ax_Ia, ax_rest = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ax_sole = fig.add_subplot(gs[1, 2])

    # foot outlines from mesh vertices (convex hull in each view)
    from scipy.spatial import ConvexHull

    def outline(ax, v, i, j, color, ls):
        h = ConvexHull(v[:, [i, j]])
        p = v[h.vertices][:, [i, j]]
        ax.fill(p[:, 0], p[:, 1], fc=color, alpha=0.12, ec=color, ls=ls, lw=1.2)

    sim_v = {k: (geom_verts(model, d, g) - o_sim) @ F_sim.T for k, g in (("st", st_foot), ("ro", ro_foot))}
    for ax, (i, j), title in ((ax_front, (0, 2), "Front view (x along axle, z up)"),
                              (ax_side, (1, 2), "Side view (y forward, z up)")):
        for v in hw_v.values():
            outline(ax, v, i, j, C["hw"], "-")
        for v in sim_v.values():
            outline(ax, v, i, j, C["sim"], "--")
        for src, data in (("hw", hw), ("sim", sim)):
            for part, mk in (("stator", "o"), ("rotor", "s"), ("whole", "*")):
                m, c, _ = data[part]
                ax.plot(c[i], c[j], mk, color=C[src], ms=8 + 3 * m, mec=surf, mew=1.2,
                        label=f"{'Hardware' if src == 'hw' else 'Sim'} {part} COM ({m:.2f} kg)")
        ax.axhline(0, color=muted, lw=0.6)
        ax.axvline(0, color=muted, lw=0.6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(title, loc="left", color=ink)
        ax.set_xlabel(f"{'xyz'[i]} (m)")
        ax.set_ylabel("z (m)")
        ax.grid(True)
    ax_front.legend(frameon=False, fontsize=7.5, loc="center left", ncol=1)

    # inertia about own COM, whole robot + halves
    labels, idx = [], []
    for part in ("whole", "stator", "rotor"):
        for k, nm in ((0, "Ixx\n(pitch)"), (1, "Iyy\n(roll)"), (2, "Izz\n(yaw)")):
            labels.append(f"{part}\n{nm}")
            idx.append((part, k))
    x = np.arange(len(idx))
    for off, src, data in ((-0.2, "hw", hw), (0.2, "sim", sim)):
        ax_I.bar(x + off, [data[p][2][k, k] for p, k in idx], width=0.38, color=C[src],
                 label="Hardware (Onshape)" if src == "hw" else "Sim (robot.xml)")
    ax_I.set_xticks(x, labels, fontsize=7)
    ax_I.set_ylabel("kg·m²")
    ax_I.set_title("Inertia about each body's own COM", loc="left", color=ink)
    ax_I.legend(frameon=False, fontsize=9)
    ax_I.grid(True, axis="y")

    # mass and inertia about the axle per half
    cats = ("stator mass (kg)", "rotor mass (kg)", "stator I_axle", "rotor I_axle")
    for off, src, data in ((-0.2, "hw", hw), (0.2, "sim", sim)):
        vals = [data["stator"][0], data["rotor"][0]] + [
            data[p][2][0, 0] + data[p][0] * (data[p][1][1] ** 2 + data[p][1][2] ** 2) for p in ("stator", "rotor")]
        ax_Ia.bar(np.arange(4) + off, vals, width=0.38, color=C[src])
        for xi, v in zip(np.arange(4) + off, vals):
            ax_Ia.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=ink)
    ax_Ia.set_xticks(np.arange(4), [c.replace(" ", "\n", 1) for c in cats], fontsize=8)
    ax_Ia.set_title("Half masses and inertia about the hip axle (kg·m²)", loc="left", color=ink)
    ax_Ia.grid(True, axis="y")

    # standing pose
    hwr = rest["hardware"]
    sims = {k: v for k, v in rest.items() if k != "hardware"}
    keys = (("body_pitch", "Body pitch\n(fwd lean)"), ("hip_split", "Hip split\n(stator−rotor)"),
            ("body_roll", "Body roll"))
    xs = np.arange(len(keys))
    for i, se in enumerate(hwr):
        ax_rest.plot(xs - 0.25 + 0.08 * i, [hwr[se][k] for k, _ in keys], "o", color=C["hw"], ms=8, mec=surf,
                     label="Hardware (mocap, 40/43/45° sessions)" if i == 0 else None)
    for i, (nm, r) in enumerate(sims.items()):
        ax_rest.plot(xs + 0.1 + 0.15 * i, [r[k] for k, _ in keys], "s" if i == 0 else "D", color=C["sim"],
                     ms=8, mec=surf, mfc=C["sim"] if i else "none", mew=1.5, label=nm)
    ax_rest.axhline(0, color=muted, lw=0.6)
    ax_rest.set_xticks(xs, [lb for _, lb in keys])
    ax_rest.set_ylabel("deg")
    ax_rest.set_title("Standing pose: measured vs. settled sim", loc="left", color=ink)
    ax_rest.legend(frameon=False, fontsize=8)
    ax_rest.grid(True, axis="y")

    # soles
    rows = (("bottom_z", "axle→sole (m)", -1), ("radius_y", "sole radius fwd (m)", 1), ("radius_x", "sole radius lat (m)", 1),
            ("length_y", "foot length (m)", 1), ("width_x", "foot width (m)", 1))
    xs = np.arange(len(rows))
    for off, src, s in ((-0.2, "hw", hw_sole), (0.2, "sim", sim_sole)):
        vals = [sgn * np.mean([s[h][k] for h in ("stator", "rotor")]) for k, _, sgn in rows]
        ax_sole.bar(xs + off, vals, width=0.38, color=C[src])
        for xi, v in zip(xs + off, vals):
            ax_sole.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=ink)
    ax_sole.set_xticks(xs, [lb.replace(" (", "\n(") for _, lb, _ in rows], fontsize=8)
    ax_sole.set_title("Feet (mean of both): reach and sole curvature", loc="left", color=ink)
    ax_sole.grid(True, axis="y")

    fig.suptitle("Bigfoot mass properties: hardware analysis model (Onshape, 8.08 kg) vs. MuJoCo robot.xml, "
                 "zero hip angle\nBlue = hardware, orange = sim; foot outlines solid = hardware mesh, dashed = sim "
                 "collision mesh", x=0.01, ha="left", color=ink, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "inertia_compare.png", dpi=130, facecolor=surf)
    print("wrote", OUT_DIR / "inertia_compare.png")


if __name__ == "__main__":
    main()
