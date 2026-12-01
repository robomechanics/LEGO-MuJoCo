#!/usr/bin/env python3
"""Bigfoot sim calibrated to the mocap (the mocap is taken as the real robot).

On top of Bigfoot/robot.xml, apply_hw_model:
  1. gives each half (stator body "motor", rotor = the hip child) the ICRA analysis mass
     model's mass, COM and inertia (data/inertia_compare/hardware_halves.json, written by
     inertia_compare.py: Onshape mass properties carried onto the mocap segments);
  2. moves the foot geoms so each foot's centroid sits at that model's foot COM;
  3. shifts both halves' COMs by com_fwd along the common frame's y. The mocap shows the
     robot resting 9-12 deg about the axle, which on the 0.84 m rocker soles needs the
     real COM ~3-4 cm off the CAD's; com_fwd is calibrated per session so the settled
     sim (settle_damping, i.e. set down gently) rests at that session's measured lean.
No controller foot offsets (FOOT_X = FOOT_Y = 0): the mocap fits put the feet where the CAD does.

Common frame: x = hip axle toward the stator foot, y = z x x, z = up (inertia_compare.frame).
The hardware walks toward -y (gait_compare.HW_FORWARD_SIGN).

    python hw_calibrated_model.py      -> data/hw_calibrated/calibration.json
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import mujoco
import numpy as np

import friction_sweep as fsw
import inertia_compare as ic
import replay_hw_timeseries as rh

HALVES_JSON = ic.OUT_DIR / "hardware_halves.json"
OUT_DIR = Path("data/hw_calibrated")
CALIBRATION_JSON = OUT_DIR / "calibration.json"
SETTLE_DAMPING = 20.0  # N m s/rad on the freejoint rotation, settle only
# Walks all 19 logs for com_fwd 2.0-3.5 cm; condim 4 fails every log at some com_fwd values
FRICTION = dict(mu=2.0, condim=3, tors=0.005, roll=1e-4, hip_fl=1.5)
COM_FWD_GRID = np.round(np.arange(0.0, 0.0601, 0.0025), 4)
FOOT_GEOMS = {"stator": ("right_foot_1", "right_foot_1_col"), "rotor": ("left_foot_1", "left_foot_1_col")}


@lru_cache(maxsize=1)
def sim_frame() -> dict:
    """Common frame and each body's pose in it, from the unmodified model at zero hip."""
    model = mujoco.MjModel.from_xml_path(str(rh.MODEL_XML))
    d, _, anchor, axis, rotor = ic.sim_bodies(model)
    gid = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, v[1]) for k, v in FOOT_GEOMS.items()}
    F, o = ic.frame(anchor, axis, d.geom_xpos[gid["stator"]], d.geom_xpos[gid["rotor"]])
    bodies = {"stator": 1, "rotor": rotor}
    return {
        "F": F, "o": o, "bodies": bodies,
        "R": {k: d.xmat[b].reshape(3, 3).copy() for k, b in bodies.items()},
        "p": {k: d.xpos[b].copy() for k, b in bodies.items()},
        "foot": {k: d.geom_xpos[g].copy() for k, g in gid.items()},
        "F_body": {k: F @ d.xmat[b].reshape(3, 3) for k, b in bodies.items()},  # frame axes, body coords
    }


@lru_cache(maxsize=1)
def hw_halves() -> dict:
    return json.loads(HALVES_JSON.read_text())


def apply_hw_model(model: mujoco.MjModel, com_fwd: float = 0.0) -> None:
    """Hardware mass model + feet + forward COM shift; see module docstring."""
    fr, hw = sim_frame(), hw_halves()
    F, o = fr["F"], fr["o"]
    for half, b in fr["bodies"].items():
        R, p = fr["R"][half], fr["p"][half]
        h = hw["halves"][half]
        com_w = o + F.T @ (np.array(h["com"]) + [0.0, com_fwd, 0.0])
        I_body = R.T @ (F.T @ np.array(h["inertia"]) @ F) @ R
        vals, vecs = np.linalg.eigh(I_body)
        if np.linalg.det(vecs) < 0:
            vecs[:, 0] = -vecs[:, 0]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, vecs.flatten())
        model.body_mass[b] = h["mass"]
        model.body_ipos[b] = R.T @ (com_w - p)
        model.body_inertia[b] = vals
        model.body_iquat[b] = q
        shift_body = R.T @ (o + F.T @ np.array(hw["foot_com"][half]) - fr["foot"][half])
        for name in FOOT_GEOMS[half]:
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            model.geom_pos[g] += shift_body


def set_hip_range(model: mujoco.MjModel, hip_range_deg: tuple[float, float] | None) -> None:
    """Limit the hip joint (sim q, motor sign, 0 = CAD zero pose) to hip_range_deg; None = free.

    The mocap shows the hip holding near -30 deg each stride in the 45 deg session with the
    motor still pushing, a candidate mechanical stop (see mit_hip_test.hip_stop_stats).
    """
    hip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip")
    model.jnt_limited[hip] = hip_range_deg is not None
    if hip_range_deg is not None:
        model.jnt_range[hip] = np.radians(hip_range_deg)


def apply_calibrated(model: mujoco.MjModel, com_fwd: float, hip_range_deg=None, **friction) -> None:
    fsw.apply_friction(model, **(friction or FRICTION))
    apply_hw_model(model, com_fwd)
    set_hip_range(model, hip_range_deg)


def make_ctx(com_fwd: float, hip_range_deg=None, **friction):
    """Settled context of the calibrated model (no controller foot offsets)."""
    saved = (rh.FOOT_X, rh.FOOT_Y)
    rh.FOOT_X, rh.FOOT_Y = 0.0, 0.0
    try:
        return rh.make_ctx(lambda m: apply_calibrated(m, com_fwd, hip_range_deg, **friction), SETTLE_DAMPING)
    finally:
        rh.FOOT_X, rh.FOOT_Y = saved


def rest_pitch(com_fwd: float) -> dict:
    fr = sim_frame()
    return ic.sim_rest_tilt(0.0, 0.0, fr["F_body"]["stator"], fr["F_body"]["rotor"],
                            lambda m: apply_calibrated(m, com_fwd), SETTLE_DAMPING)


def load_calibration() -> dict:
    return json.loads(CALIBRATION_JSON.read_text())


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(18, len(COM_FWD_GRID))) as pool:
        curve = list(pool.map(rest_pitch, COM_FWD_GRID))
    pitch = np.array([c["body_pitch"] for c in curve])
    print("com_fwd (cm) -> settled body pitch (deg), hardware mass model, no foot offsets")
    for dy, c in zip(COM_FWD_GRID, curve):
        print(f"  {100 * dy:5.2f}  {c['body_pitch']:+7.2f}  roll {c['body_roll']:+.2f}  hip split {c['hip_split']:+.2f}")
    sessions = {}
    for se, r in hw_halves()["rest_tilt"].items():
        target = r["body_pitch"]
        ok = np.abs(pitch) < 45.0  # exclude settles that toppled
        i = int(np.argmin(np.where(ok, np.abs(pitch - target), np.inf)))
        sessions[se] = {"com_fwd": float(COM_FWD_GRID[i]), "rest_pitch_sim": float(pitch[i]),
                        "rest_pitch_hw": target}
        print(f"{se}: hardware rest pitch {target:+.2f} -> com_fwd {100 * COM_FWD_GRID[i]:.2f} cm "
              f"(sim {pitch[i]:+.2f})")
    CALIBRATION_JSON.write_text(json.dumps({
        "settle_damping": SETTLE_DAMPING, "friction": FRICTION,
        "curve": {"com_fwd": COM_FWD_GRID.tolist(), "body_pitch": pitch.tolist(),
                  "body_roll": [c["body_roll"] for c in curve], "hip_split": [c["hip_split"] for c in curve]},
        "sessions": sessions,
    }, indent=1))
    print("wrote", CALIBRATION_JSON)


if __name__ == "__main__":
    main()
