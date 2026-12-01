#!/usr/bin/env python3
"""COM paths: the 45 deg hardware takes vs. the sim as test_sim_closedloop.py now runs it.

Hardware: results/45amp/trajectories/<take>.csv, walking frames of every take the speed
analysis used. Sim: a headless run with test_sim_closedloop.py's settings (copied below; that
script opens a viewer, so it is not imported).

Every path starts at (0, 0) and is rotated so the robot's forward direction at the start is +x.
Forward is body-fixed: the hardware's walking direction relative to its axle
(gait_compare.HW_FORWARD_SIGN).

Bigfoot/robot.xml is the front-to-back mirror image of the real robot (e.g. the Pi housing sits
45 mm in front of the axle on the robot, 54 mm behind it in the model; the foot meshes are swapped
to match). With MIRROR_SIM the sim's path is mirrored before comparing: its forward is the opposite
body direction, and left/right are swapped (a mirror reverses which way a turn looks from above).

    python plot_com_45.py   -> data/com_compare/com_45deg.png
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
import mit_hip_test as mt
import replay_hw_timeseries as rh
import test_sim_sweep as sweep

# ── test_sim_closedloop.py settings ───────────────────────────────────────────
KP, KD = 29.2, 5.0
LEG_AMP_DEG = 45.0
CMD_PERIOD = 0.010
FLOOR_MU, CONTACT_CONDIM, TORSIONAL_FRICTION = 1.5, 4, 0.02
FOOT_X, FOOT_Y = 0.004, -0.023

MIRROR_SIM = True  # compare the mirror-image model as the robot it mirrors (see docstring)

WALK_S = 20.0
HEADING_AVG_S = 1.9  # average the hardware heading over the first stride
OUT = Path("data/com_compare/com_45deg.png")
Z = np.array([0.0, 0.0, 1.0])


def to_start_frame(xy: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """Shift to start at the origin and rotate so fwd -> +x (left of fwd -> +y)."""
    f = fwd / np.linalg.norm(fwd)
    left = np.array([-f[1], f[0]])
    rel = xy - xy[0]
    return np.column_stack([rel @ f, rel @ left])


def hardware_paths() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with (gc.RESULTS / "45amp/speed/by_take.csv").open() as fh:
        takes = [r["take"] for r in csv.DictReader(fh) if r["used"] == "True"]
    out = {}
    for take in takes:
        with (gc.RESULTS / "45amp/trajectories" / f"{take}.csv").open() as fh:
            rows = [r for r in csv.DictReader(fh) if r["label"] == "walk" and r["com_x"] and r["heading_x"]]
        t = np.array([float(r["t_s"]) for r in rows])
        t -= t[0]
        keep = t <= WALK_S
        xy = np.array([[float(r["com_x"]), float(r["com_y"])] for r in rows])[keep]
        heading = np.array([[float(r["heading_x"]), float(r["heading_y"])] for r in rows])
        fwd = heading[t <= HEADING_AVG_S].mean(axis=0)
        out[take] = (t[keep], to_start_frame(xy, fwd))
    return out


def sim_path() -> tuple[np.ndarray, np.ndarray, bool]:
    rh.ACTUATOR, rh.KP, rh.KD, rh.CMD_DELAY_STEPS = "dcmotor", KP, KD, 0
    rh.FOOT_X, rh.FOOT_Y, rh.WALK_TIME_S = FOOT_X, FOOT_Y, WALK_S
    sweep.T_WAIT = rh.T_WAIT
    friction = dict(mu=FLOOR_MU, condim=CONTACT_CONDIM, tors=TORSIONAL_FRICTION, roll=1e-4, hip_fl=0.1)
    ctx, spawn = rh.make_ctx(lambda m: fsw.apply_friction(m, **friction))
    amp = np.radians(LEG_AMP_DEG)
    held = lambda t: mt.hw_reference(np.floor(t / CMD_PERIOD + 1e-9) * CMD_PERIOD, amp, rh.T_WAIT)  # noqa: E731
    m = ctx.model
    gs, gr = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("right_foot_1_col", "left_foot_1_col"))
    feet = []
    res = rh.run_trial(ctx, spawn, held, lambda _m, d: feet.append((d.geom_xpos[gs, :2].copy(), d.geom_xpos[gr, :2].copy())))
    i0 = int(np.searchsorted(res["t"], rh.T_WAIT))
    # forward = horizontal, perpendicular to rotor foot -> stator foot, away from the Pi housing
    # (the hardware walks that way; no joint-axis sign involved). Pi side: +y of (x = rotor->stator,
    # y = z cross x) on the robot, -y in the mirrored model.
    st, ro = feet[i0]
    x = (st - ro) / np.linalg.norm(st - ro)
    y = np.array([-x[1], x[0]])
    fwd = y if MIRROR_SIM else -y
    t = res["t"][i0:] - rh.T_WAIT
    p = to_start_frame(res["com"][i0:, :2], fwd)
    if MIRROR_SIM:
        p[:, 1] = -p[:, 1]
    return t, p, bool(res["fell"])


def main() -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    hw = hardware_paths()
    t_sim, p_sim, fell = sim_path()

    ink, muted, grid, surf, hw_col, sim_col = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#8a8984", "#eb6834"
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": grid, "font.size": 10,
    })
    fig, (ax_xy, ax_t) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": (1.25, 1)})

    for i, (take, (t, p)) in enumerate(hw.items()):
        lab = f"Hardware, {len(hw)} takes" if i == 0 else None
        ax_xy.plot(p[:, 0], p[:, 1], color=hw_col, lw=1.2, alpha=0.8, label=lab)
        ax_xy.plot(p[-1, 0], p[-1, 1], "o", color=hw_col, ms=5, mec=surf)
        ax_t.plot(t, p[:, 0], color=hw_col, lw=1.2, alpha=0.8, label=lab)
    sim_lab = (f"Sim (test_sim_closedloop settings{', mirrored' if MIRROR_SIM else ''})"
               f"{'  — fell' if fell else ''}")
    ax_xy.plot(p_sim[:, 0], p_sim[:, 1], color=sim_col, lw=2.4, label=sim_lab)
    ax_xy.plot(p_sim[-1, 0], p_sim[-1, 1], "X" if fell else "o", color=sim_col, ms=10, mec=surf, mew=1.5)
    ax_t.plot(t_sim, p_sim[:, 0], color=sim_col, lw=2.4, label=sim_lab)

    ax_xy.plot(0, 0, "s", color=ink, ms=8, label="Start")
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set_xlabel("Forward from start (m)")
    ax_xy.set_ylabel("Left from start (m)")
    ax_xy.set_title(f"COM path, first {WALK_S:g} s of walking (● end)", loc="left", color=ink)
    ax_xy.grid(True)
    ax_xy.legend(frameon=False, fontsize=9, loc="best")

    ax_t.axhline(0, color=muted, lw=0.8)
    ax_t.set_xlabel("Time from start (s)")
    ax_t.set_ylabel("Forward distance from start (m)")
    ax_t.set_title("Forward progress (along the starting forward direction)", loc="left", color=ink)
    ax_t.grid(True)

    fig.suptitle(
        f"45° hip amplitude: hardware mocap vs. sim (Kp {KP:g}, Kd {KD:g}, μ {FLOOR_MU:g}, condim {CONTACT_CONDIM}, "
        f"torsion {TORSIONAL_FRICTION:g}, foot offsets {FOOT_X:+.3f}/{FOOT_Y:+.3f})",
        x=0.01, ha="left", color=ink, fontsize=10.5)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140, facecolor=surf)

    ends = np.array([p[-1, 0] / t[-1] for t, p in hw.values()])
    print(f"hardware: {len(hw)} takes, forward speed from start {ends.mean():+.3f} m/s (range {ends.min():+.3f} to {ends.max():+.3f})")
    print(f"sim: forward speed from start {p_sim[-1, 0] / t_sim[-1]:+.3f} m/s, fell={fell}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
