#!/usr/bin/env python3
"""Walking with compliant leg clamps: does adding the give measured on the fixed-leg rig make the
sim walk more like the hardware?

Fixed-leg rig (fixed_leg_compare.py + marker groups, Test_002/003): each carbon leg tube + foot
moves as one rigid piece, but turns relative to its hip bracket, about an axis parallel to the hip
axis, roughly in proportion to hip torque: stator side ~1.4 deg/N m (~40 N m/rad), rotor side
~0.6 deg/N m (~95 N m/rad). In the CAD each tube hangs from a short rod along the motor axle by a
cross-clamp, so the clamp is modelled as a hinge about that rod (parallel to the hip axis).

Model (generated beside robot.xml as robot_clamps.xml + scene_clamps.xml):
  stator: tube + right foot -> body "stator_leg", hinge "stator_clamp" at (-0.179, 0, 0), axis x
  rotor:  tube + left foot  -> body "rotor_leg",  hinge "rotor_clamp"  at (0, 0, -0.154), axis z
  Each leg body: 1.46 kg (hardware leg segment: foot 1.13, tube + clamps 0.33), mass from its
  geoms; the hip bodies keep the rest of their lumped inertial (totals unchanged).

Walking: test_sim_closedloop settings (Kp 29.2 / Kd 5, 10 ms hold, dcmotor, mu 1.5, condim 4,
torsion 0.02, foot offsets 0.004/-0.023), the hardware's 45 deg command (hw_reference), 20 s.
Compared with the 45 deg hardware: COM path and forward speed (13 mocap takes), and the first two
steps' foot motion (8 logged takes, foot_startup_compare).

    python walk_clamps.py -> data/walk_clamps/{walk_clamps.png, summary.csv}
"""

from __future__ import annotations

import csv
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import mujoco
import numpy as np

import foot_startup_compare as fsc
import friction_sweep as fsw
import mit_hip_test as mt
import plot_com_45 as pc
import replay_hw_timeseries as rh
import test_sim_sweep as sweep

ROBOT = Path("Bigfoot/robot.xml")
ROBOT_CLAMPS = Path("Bigfoot/robot_clamps.xml")
SCENE_CLAMPS = Path("Bigfoot/scene_clamps.xml")
K_STATOR, K_ROTOR = 40.0, 95.0  # N m/rad, fixed-leg rig
LEG_MASS, FOOT_MASS = 1.46, 1.13  # kg, hardware leg segment (massmodel Lleg/Rleg) and foot
LEGS = {  # parent body, new body, joint, pivot (parent frame), axis, foot geoms
    "stator": ("motor", "stator_leg", "stator_clamp", (-0.179, 0.0, 0.0), (1, 0, 0), ("right_foot_1", "right_foot_1_col")),
    "rotor": ("simplified_motor___arm_rod", "rotor_leg", "rotor_clamp", (0.0, 0.0, -0.154), (0, 0, 1), ("left_foot_1", "left_foot_1_col")),
}
CONDITIONS = {  # name -> (stiffness scale, damping N m s/rad); None = original rigid model
    "rigid": None,
    "clamps (rig k)": (1.0, 0.5),
    "clamps k x2": (2.0, 0.5),
    "clamps k x3": (3.0, 0.5),
    "clamps k x5": (5.0, 0.5),
    "clamps k x10": (10.0, 0.5),
}
# Flip the hip axis in memory (robot.xml on disk is left as it is). With the flipped axis the sim's
# first step matches the hardware's (stator foot first, away from the Pi housing; first_swing check).
FLIP_HIP_AXIS = True
KP, KD, CMD_PERIOD, LEG_AMP_DEG = 29.2, 5.0, 0.010, 45.0
FLOOR_MU, CONTACT_CONDIM, TORSIONAL_FRICTION = 1.5, 4, 0.02
WALK_S = 20.0
OUT_DIR = Path("data/walk_clamps")


# ── model ──────────────────────────────────────────────────────────────────────
def _write(tree: ET.ElementTree) -> None:
    tree.write(ROBOT_CLAMPS, encoding="unicode")
    SCENE_CLAMPS.write_text(Path("Bigfoot/scene.xml").read_text().replace('file="robot.xml"', f'file="{ROBOT_CLAMPS.name}"'))


def build() -> None:
    """robot.xml -> robot_clamps.xml: tube + foot of each leg on a sprung hinge at its clamp."""
    tree = ET.parse(ROBOT)
    bodies = {b.get("name"): b for b in tree.iter("body")}
    for parent_name, leg_name, joint, pivot, axis, feet in LEGS.values():
        parent = bodies[parent_name]
        pv = np.array(pivot)
        leg = ET.Element("body", name=leg_name, pos=" ".join(f"{x:g}" for x in pv))
        ET.SubElement(leg, "joint", name=joint, type="hinge", axis=" ".join(map(str, axis)), stiffness=f"{K_STATOR:g}",
                      damping="0.5", frictionloss="0", armature="0")
        moved = [g for g in list(parent.findall("geom")) if g.get("mesh") == "cf_rod___leg" or g.get("name") in feet]
        for g in moved:
            parent.remove(g)
            g.set("pos", " ".join(f"{x:.6g}" for x in np.array(g.get("pos").split(), float) - pv))
            is_col = g.get("class") == "collision"
            g.set("mass", f"{(FOOT_MASS if g.get('name') in feet else LEG_MASS - FOOT_MASS) if is_col else 0.0:g}")
            leg.append(g)
        kids = list(parent)
        parent.insert(next((i for i, e in enumerate(kids) if e.tag == "body"), len(kids)), leg)
    _write(tree)
    # pass 2: take the leg bodies' mass properties out of the hip bodies' lumped inertials
    m = mujoco.MjModel.from_xml_path(str(ROBOT_CLAMPS))
    for parent_name, leg_name, *_ in LEGS.values():
        bl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, leg_name)
        inert = bodies[parent_name].find("inertial")
        M0, c0 = float(inert.get("mass")), np.array(inert.get("pos").split(), float)
        f = np.array(inert.get("fullinertia").split(), float)
        I0 = np.array([[f[0], f[3], f[4]], [f[3], f[1], f[5]], [f[4], f[5], f[2]]])
        ml, cl = float(m.body_mass[bl]), m.body_pos[bl] + m.body_ipos[bl]  # leg frame = parent frame shifted
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[bl])
        R = R.reshape(3, 3)
        Il = R @ np.diag(m.body_inertia[bl]) @ R.T
        Mh = M0 - ml
        ch = (M0 * c0 - ml * cl) / Mh
        Ih = I0 + M0 * sweep._parallel(c0 - ch) - (Il + ml * sweep._parallel(cl - ch))
        inert.set("mass", f"{Mh:.6g}")
        inert.set("pos", " ".join(f"{x:.6g}" for x in ch))
        inert.set("fullinertia", " ".join(f"{x:.6g}" for x in (Ih[0, 0], Ih[1, 1], Ih[2, 2], Ih[0, 1], Ih[0, 2], Ih[1, 2])))
    _write(tree)
    # check: same total mass and COM at the zero pose
    for path in (ROBOT, ROBOT_CLAMPS):
        mm = mujoco.MjModel.from_xml_path(str(path))
        d = mujoco.MjData(mm)
        mujoco.mj_forward(mm, d)
        print(f"{path.name}: mass {mm.body_subtreemass[1]:.4f} kg, COM {np.round(d.subtree_com[1], 5)}")


def set_clamps(m: mujoco.MjModel, k_scale: float, damping: float) -> None:
    for name, k in (("stator_clamp", K_STATOR), ("rotor_clamp", K_ROTOR)):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        m.jnt_stiffness[j] = k * k_scale
        m.dof_damping[m.jnt_dofadr[j]] = damping


# ── walking ────────────────────────────────────────────────────────────────────
def foot_points(m: mujoco.MjModel) -> dict:
    """Mocap foot-marker centroids, as points fixed to each foot collision geom (same in both models)."""
    base = mujoco.MjModel.from_xml_path(str(rh.MODEL_XML.parent / "robot.xml"))
    pts = fsc.marker_points(base)
    out = {}
    for half, (body, local) in pts.items():
        g = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_GEOM, fsc.GEOMS[half])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, base.geom_quat[g])
        out[half] = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fsc.GEOMS[half]), R.reshape(3, 3).T @ (local - base.geom_pos[g]))
    return out


def run(cond: str) -> tuple[str, dict]:
    spec = CONDITIONS[cond]
    rh.MODEL_XML = Path("Bigfoot/scene.xml") if spec is None else SCENE_CLAMPS
    rh.ACTUATOR, rh.KP, rh.KD, rh.CMD_DELAY_STEPS = "dcmotor", KP, KD, 0
    rh.FOOT_X, rh.FOOT_Y, rh.WALK_TIME_S = pc.FOOT_X, pc.FOOT_Y, WALK_S
    sweep.T_WAIT = rh.T_WAIT

    def tweak(m):
        fsw.apply_friction(m, mu=FLOOR_MU, condim=CONTACT_CONDIM, tors=TORSIONAL_FRICTION, roll=1e-4, hip_fl=0.1)
        if FLIP_HIP_AXIS:
            m.jnt_axis[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, sweep.JOINT_NAME)] *= -1
        if spec is not None:
            set_clamps(m, *spec)

    ctx, spawn = rh.make_ctx(tweak)
    m = ctx.model
    pts = foot_points(m)
    P = {h: [] for h in pts}
    clamp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ("stator_clamp", "rotor_clamp")]
    cq = []

    def on_step(_m, d):
        for h, (g, local) in pts.items():
            P[h].append(d.geom_xmat[g].reshape(3, 3) @ local + d.geom_xpos[g])
        cq.append([np.degrees(d.qpos[m.jnt_qposadr[j]]) if j >= 0 else 0.0 for j in clamp])

    amp = np.radians(LEG_AMP_DEG)
    held = lambda t: mt.hw_reference(np.floor(t / CMD_PERIOD + 1e-9) * CMD_PERIOD, amp, rh.T_WAIT)  # noqa: E731
    res = rh.run_trial(ctx, spawn, held, on_step)
    t = res["t"] - rh.T_WAIT
    i0 = int(np.searchsorted(t, 0.0))
    # COM path in the hardware's start frame (mirrored model: forward = away from the Pi, lateral flipped)
    st, ro = P["stator"][i0][:2], P["rotor"][i0][:2]
    x = (st - ro) / np.linalg.norm(st - ro)
    p = pc.to_start_frame(res["com"][i0:, :2], np.array([-x[1], x[0]]))
    p[:, 1] *= -1
    keep = t > -fsc.T_PRE - 0.1
    feet = fsc.onset_frame(t[keep], {h: np.array(v)[keep] for h, v in P.items()}, -1)
    cq = np.array(cq)
    ss = t > 3.0
    return cond, {"t": t[i0:], "path": p, "fell": bool(res["fell"]), "v": float(p[-1, 0] / t[-1]),
                  "v_lat": float(p[-1, 1] / t[-1]), "t_feet": t[keep], "feet": feet,
                  "hip_pp": float(np.ptp(np.degrees(res["q"][ss]))),
                  "clamp_pp": [float(np.ptp(cq[ss, k])) for k in range(2)]}


def window(t, F, h, comp, a, b, fn):
    k = (t >= a) & (t <= b)
    return float(fn(1e3 * F[h][k, comp]))


def main() -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    build()
    with ProcessPoolExecutor() as ex:
        sim = dict(ex.map(run, CONDITIONS))
    hw_paths = pc.hardware_paths()
    hw_feet = fsc.hardware()
    hv = np.array([p[-1, 0] / t[-1] for t, p in hw_paths.values()])
    hl = np.array([p[-1, 1] / t[-1] for t, p in hw_paths.values()])

    # first two steps (onset frame, mm): stator step 0.25-0.6 s, rotor step 0.6-1.4 s
    metrics = {
        "stator lift": ("stator", 2, 0.0, 0.7, np.max), "stator travel": ("stator", 1, 0.0, 0.7, np.min),
        "rotor lift": ("rotor", 2, 0.5, 1.5, np.max), "rotor travel": ("rotor", 1, 0.5, 1.5, np.min),
    }
    hw_m = {k: np.nanmedian([window(t, F, *spec) for _, t, F in hw_feet]) for k, spec in metrics.items()}
    rows = [{"condition": "hardware (median)", "v_fwd": float(np.median(hv)), "v_lat": float(np.median(hl)), "fell": "",
             "hip_pp_deg": "", "stator_clamp_pp_deg": "", "rotor_clamp_pp_deg": "", **{k: v for k, v in hw_m.items()}}]
    for c, s in sim.items():
        rows.append({"condition": c, "v_fwd": s["v"], "v_lat": s["v_lat"], "fell": s["fell"], "hip_pp_deg": s["hip_pp"],
                     "stator_clamp_pp_deg": s["clamp_pp"][0], "rotor_clamp_pp_deg": s["clamp_pp"][1],
                     **{k: window(s["t_feet"], s["feet"], *spec) for k, spec in metrics.items()}})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"\nhardware speed range {hv.min():+.3f} to {hv.max():+.3f} m/s")
    print(f"{'condition':20s} {'v fwd':>7s} {'v lat':>7s} {'fell':>5s} {'hip pp':>7s} {'clamps pp':>11s} "
          f"{'st lift':>7s} {'st trav':>7s} {'ro lift':>7s} {'ro trav':>7s}")
    for r in rows:
        f = lambda k, fmt: (format(r[k], fmt) if isinstance(r[k], float) else str(r[k]))  # noqa: E731
        clamps = f"{r['stator_clamp_pp_deg']:.1f}/{r['rotor_clamp_pp_deg']:.1f}" if isinstance(r["stator_clamp_pp_deg"], float) else ""
        print(f"{r['condition']:20s} {f('v_fwd', '+7.3f'):>7s} {f('v_lat', '+7.3f'):>7s} {str(r['fell']):>5s} "
              f"{f('hip_pp_deg', '7.1f'):>7s} {clamps:>11s} {r['stator lift']:7.0f} {r['stator travel']:7.0f} "
              f"{r['rotor lift']:7.0f} {r['rotor travel']:7.0f}")

    ink, muted, surf, hw_col = "#0b0b0b", "#52514e", "#fcfcfb", "#8a8984"
    cols = {"rigid": "#eb6834", "clamps (rig k)": "#a9c8ef", "clamps k x2": "#6fa3e0", "clamps k x3": "#2a78d6",
            "clamps k x5": "#123f73", "clamps k x10": "#3aa37a"}
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    fig = plt.figure(figsize=(15, 10))
    g = fig.add_gridspec(2, 2, height_ratios=(1.2, 1))
    ax_xy, ax_t = fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1])
    ax_l, ax_r = fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])
    for i, (t, p) in enumerate(hw_paths.values()):
        lab = f"Hardware, {len(hw_paths)} takes" if i == 0 else None
        ax_xy.plot(p[:, 0], p[:, 1], color=hw_col, lw=1.0, alpha=0.8, label=lab)
        ax_t.plot(t, p[:, 0], color=hw_col, lw=1.0, alpha=0.8, label=lab)
    for i, (_, t, F) in enumerate(hw_feet):
        lab = "Hardware, 8 takes" if i == 0 else None
        ax_l.plot(t, 1e3 * F["stator"][:, 2], color=hw_col, lw=1.0, label=lab)
        ax_r.plot(t, 1e3 * F["rotor"][:, 2], color=hw_col, lw=1.0, label=lab)
    for c, s in sim.items():
        lab = f"Sim, {c}{' (fell)' if s['fell'] else ''}"
        ax_xy.plot(s["path"][:, 0], s["path"][:, 1], color=cols[c], lw=1.8, label=lab)
        ax_t.plot(s["t"], s["path"][:, 0], color=cols[c], lw=1.8, label=lab)
        ax_l.plot(s["t_feet"], 1e3 * s["feet"]["stator"][:, 2], color=cols[c], lw=1.6, label=lab)
        ax_r.plot(s["t_feet"], 1e3 * s["feet"]["rotor"][:, 2], color=cols[c], lw=1.6, label=lab)
    ax_xy.plot(0, 0, "s", color=ink, ms=7)
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set(xlabel="Forward from start (m)", ylabel="Left (m)")
    ax_xy.set_title("COM path, 20 s", loc="left", color=ink)
    ax_xy.legend(frameon=False, fontsize=8)
    ax_t.set(xlabel="Time from onset (s)", ylabel="Forward (m)")
    ax_t.set_title("Forward progress", loc="left", color=ink)
    for ax, h in ((ax_l, "Stator"), (ax_r, "Rotor")):
        ax.set_xlim(-0.2, 1.6)
        ax.set(xlabel="Time from onset (s)", ylabel="Foot lift (mm)")
        ax.set_title(f"{h} foot lift, first steps (marker centroid)", loc="left", color=ink)
    for ax in (ax_xy, ax_t, ax_l, ax_r):
        ax.grid(True)
    fig.suptitle("45° walking: rigid legs vs. compliant leg clamps (rig stiffness: stator 40, rotor 95 N m/rad)"
                 + (", hip axis flipped" if FLIP_HIP_AXIS else ""),
                 x=0.01, ha="left", color=ink)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "walk_clamps.png", dpi=130, facecolor=surf)
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
