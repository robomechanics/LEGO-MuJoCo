#!/usr/bin/env python3
"""Foot motion at gait onset: hardware mocap vs. sim, the same body-fixed point on each foot.

Point: each foot's three-marker centroid, the mocap's Lfoot_* (stator) / Rfoot_* (rotor) columns.
Its place on the foot comes from the ICRA analysis' CAD marker set (massmodel), put in the common
axle frame of inertia_compare (x = axle toward the stator foot, z up, y = z x x), mirrored
front-to-back (y -> -y; Bigfoot/robot.xml is the robot's mirror image) and attached to the sim's
foot bodies.

Displacements from the pose just before onset, in the onset frame (convention-free):
  along    horizontal, rotor foot -> stator foot
  toward Pi horizontal, perpendicular to that, toward the Pi housing side (+y on the robot,
           -y in the mirrored model)
  up       vertical
Hardware: the 45 deg takes with motor logs, mocap aligned to the motor clock (transient_compare).
Sim: test_sim_closedloop.py settings (as plot_com_45.py).

    python foot_startup_compare.py -> data/foot_startup/foot_startup_45.png
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import mujoco
import numpy as np

import friction_sweep as fsw
import gait_compare as gc
import inertia_compare as ic
import mit_hip_test as mt
import replay_hw_timeseries as rh
import test_sim_sweep as sweep
import transient_compare as tc

SESSION = "45amp"
KP, KD, LEG_AMP_DEG, CMD_PERIOD = 29.2, 5.0, 45.0, 0.010
FLOOR_MU, CONTACT_CONDIM, TORSIONAL_FRICTION = 1.5, 4, 0.02
FOOT_X, FOOT_Y = 0.004, -0.023
T_PRE, T_END = 0.3, 1.5
OUT = Path("data/foot_startup/foot_startup_45.png")
GEOMS = {"stator": "right_foot_1_col", "rotor": "left_foot_1_col"}
HW_COLS = {"stator": "Lfoot", "rotor": "Rfoot"}


def marker_points(model) -> dict:
    """Foot-marker centroid of each half, in that half's sim body coordinates."""
    mm, M = ic.hardware_model()
    hb, *_ = ic.hw_bodies(mm, M)
    feet = {M.seg_of[lk]: lk for lk in hb if M.mesh.get(lk) in mm.FOOT_MESHES}
    F_hw, o_hw = ic.frame(M.motor_origin_base, M.motor_axis_base, hb[feet["Lleg"]][1], hb[feet["Rleg"]][1])
    d, _, anchor, axis, rotor = ic.sim_bodies(model)
    g = {h: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for h, n in GEOMS.items()}
    F_sim, o_sim = ic.frame(anchor, axis, d.geom_xpos[g["stator"]], d.geom_xpos[g["rotor"]])
    out = {}
    for half, seg, body in (("stator", "Lleg", 1), ("rotor", "Rleg", rotor)):
        c = np.mean([M.markers[n] for n in M.foot_marker_names(seg)], axis=0)
        c_f = F_hw @ (c - o_hw) * np.array([1.0, -1.0, 1.0])  # common frame, mirrored
        p = o_sim + F_sim.T @ c_f  # sim world at zero pose
        R = d.xmat[body].reshape(3, 3)
        out[half] = (body, R.T @ (p - d.xpos[body]))
        v = ic.geom_verts(model, d, g[half])
        print(f"{half}: marker centroid (frame) {np.round(c_f, 4)}, "
              f"nearest sim foot vertex {1e3 * np.min(np.linalg.norm(v - p, axis=1)):.0f} mm")
    return out


def onset_frame(t, P, pi_sign):
    pre = (t > -T_PRE) & (t < 0)
    s0, r0 = np.nanmean(P["stator"][pre], 0), np.nanmean(P["rotor"][pre], 0)
    x = (s0 - r0)[:2] / np.linalg.norm((s0 - r0)[:2])
    y = pi_sign * np.array([-x[1], x[0]])
    return {h: np.column_stack([(P[h][:, :2] - p0[:2]) @ x, (P[h][:, :2] - p0[:2]) @ y, P[h][:, 2] - p0[2]])
            for h, p0 in (("stator", s0), ("rotor", r0))}


def hardware() -> list:
    gc._init()
    out = []
    for se, tk, _ in gc.RUNS:
        if se != SESSION:
            continue
        rows = list(csv.DictReader((gc.RESULTS / se / "trajectories" / f"{tk}.csv").open()))
        t = np.array([float(r["t_s"]) for r in rows]) - tc.mocap_lag(se, tk) - rh.T_WAIT
        num = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])  # noqa: E731
        P = {h: np.column_stack([num(f"{c}_x"), num(f"{c}_y"), num(f"{c}_z")]) for h, c in HW_COLS.items()}
        keep = (t > -T_PRE - 0.1) & (t < T_END)
        out.append((tk, t[keep], onset_frame(t[keep], {h: v[keep] for h, v in P.items()}, +1)))
    return out


def sim() -> tuple:
    rh.ACTUATOR, rh.KP, rh.KD, rh.CMD_DELAY_STEPS = "dcmotor", KP, KD, 0
    rh.FOOT_X, rh.FOOT_Y, rh.WALK_TIME_S = FOOT_X, FOOT_Y, T_END + 0.1
    sweep.T_WAIT = rh.T_WAIT
    ctx, spawn = rh.make_ctx(lambda m: fsw.apply_friction(m, mu=FLOOR_MU, condim=CONTACT_CONDIM,
                                                           tors=TORSIONAL_FRICTION, roll=1e-4, hip_fl=0.1))
    pts = marker_points(ctx.model)
    P = {h: [] for h in pts}

    def on_step(_m, d):
        for h, (b, local) in pts.items():
            P[h].append(d.xmat[b].reshape(3, 3) @ local + d.xpos[b])

    amp = np.radians(LEG_AMP_DEG)
    held = lambda t: mt.hw_reference(np.floor(t / CMD_PERIOD + 1e-9) * CMD_PERIOD, amp, rh.T_WAIT)  # noqa: E731
    res = rh.run_trial(ctx, spawn, held, on_step)
    t = res["t"] - rh.T_WAIT
    keep = t > -T_PRE - 0.1
    return t[keep], onset_frame(t[keep], {h: np.array(v)[keep] for h, v in P.items()}, -1)


def main() -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    hw = hardware()
    t_s, S = sim()

    ink, muted, surf, hw_col, sim_col = "#0b0b0b", "#52514e", "#fcfcfb", "#8a8984", "#eb6834"
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    comps = ("along rotor→stator", "toward Pi side", "up")
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5), sharex=True)
    for j, half in enumerate(("stator", "rotor")):
        for i, comp in enumerate(comps):
            ax = axes[i, j]
            for k, (tk, t, F) in enumerate(hw):
                ax.plot(t, 1e3 * F[half][:, i], color=hw_col, lw=1.1, alpha=0.8,
                        label=f"Hardware, {len(hw)} takes" if k == 0 else None)
            ax.plot(t_s, 1e3 * S[half][:, i], color=sim_col, lw=2.2, label="Sim")
            ax.axvline(0, color=muted, lw=0.8, ls=":")
            ax.axhline(0, color=muted, lw=0.6)
            ax.grid(True)
            if i == 0:
                ax.set_title(f"{half.capitalize()} foot (marker centroid)", loc="left", color=ink)
            if j == 0:
                ax.set_ylabel(f"{comp} (mm)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Time from gait onset (s)")
    fig.suptitle(f"Foot motion at onset, {LEG_AMP_DEG:g}° — hardware mocap vs. sim "
                 f"(μ {FLOOR_MU:g}, condim {CONTACT_CONDIM}, torsion {TORSIONAL_FRICTION:g})",
                 x=0.01, ha="left", color=ink)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140, facecolor=surf)

    for tt in (0.1, 0.2, 0.3, 0.4, 0.6, 1.0):
        def at(t, F, h):
            return 1e3 * F[h][int(np.argmin(np.abs(t - tt)))]
        hwv = {h: np.array([at(t, F, h) for _, t, F in hw]) for h in ("stator", "rotor")}
        line = f"t={tt:.1f}"
        for h in ("stator", "rotor"):
            m, s = np.nanmedian(hwv[h], 0), at(t_s, S, h)
            line += f" | {h} hw ({m[0]:+4.0f},{m[1]:+5.0f},{m[2]:+4.0f}) sim ({s[0]:+4.0f},{s[1]:+5.0f},{s[2]:+4.0f})"
        print(line)
    print("(along, toward Pi, up) mm; hw = median of takes; wrote", OUT)


if __name__ == "__main__":
    main()
