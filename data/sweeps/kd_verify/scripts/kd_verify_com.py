#!/usr/bin/env python3
"""Kd verification sweep on top of the COMMITTED test_sim_sweep.run_single_trial.

Nothing in the repo is edited. Runtime-only overrides on the imported module:
  - ITERATION_DURATION = T_WAIT + 20 s  (20 s after gait onset; committed default is 30 s total)
  - settle_spawn_orientation wrapped: calls the committed settle, then applies the
    initial-state perturbation (hip angle, body roll/pitch) to the post-settle state.
  - check_has_fallen wrapped: logs telemetry each control step, then delegates unchanged.
Fall rule = committed check_has_fallen (torso z < 0.5 m immediately, or tilt > 55 deg held 0.5 s).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path("/home/rickycastr0/RML_Work/Bigfoot/LEGO-MuJoCo")
sys.path.insert(0, str(REPO))
os.chdir(REPO)
os.environ["TEST_SIM_SWEEP_VERBOSE"] = "0"

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import test_sim_sweep as sweep  # noqa: E402

MODEL_XML = REPO / "Bigfoot/scene.xml"
KP = 29.1
START_AMP_MULT = 1.31
START_FREQ_MULT = 1.93
FOOT_X = 0.004
FOOT_Y = -0.023
FREQ_HZ = 0.53
TORQUE_LIMIT = 25.0
WALK_S = 20.0
WALK_MIN_M = 0.2

AMPS = (40.0, 43.0, 45.0, 47.0)
KDS = (8.2, 5.0, 3.2)
# id: (d_hip_deg, d_roll_deg, d_pitch_deg)  roll about heading, pitch about lateral axis
PERTURB = {
    0: (0.0, 0.0, 0.0),
    1: (+0.5, 0.0, 0.0),
    2: (-0.5, 0.0, 0.0),
    3: (0.0, +1.0, +1.0),
    4: (0.0, -1.0, -1.0),
    5: (+0.5, +1.0, -1.0),
}
SCALE = float(os.environ.get("KDV_PERTURB_SCALE", "1.0"))  # supplementary run uses 0.1

_CTX = None
_PERT = (0.0, 0.0, 0.0)
_LOG: list = []
_ORIG_SETTLE = sweep.settle_spawn_orientation
_ORIG_FALL = sweep.check_has_fallen
_PERT_INFO: dict = {}
_HIP_JNT = -1
_ROOT_BODY = -1


def axis_angle_mat(axis: np.ndarray, ang: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), float(ang))
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def heading_from(axis: np.ndarray, torso_xmat: np.ndarray) -> np.ndarray:
    """Columns: heading (horizontal, perpendicular to hip axis, signed toward -torso_y),
    lateral (horizontal, along hip axis), up.  NOTE: test_sim_sweep.get_heading_axes uses
    torso x, which is parallel to the hip axis in Bigfoot/scene.xml, so it is not used."""
    fwd = np.cross(axis, [0.0, 0.0, 1.0]); fwd[2] = 0.0; fwd /= np.linalg.norm(fwd)
    if fwd @ -np.asarray(torso_xmat).reshape(3, 3)[:, 1] < 0:
        fwd = -fwd
    lat = np.cross([0.0, 0.0, 1.0], fwd)
    return np.column_stack([fwd, lat, [0.0, 0.0, 1.0]])


def heading_frame(ctx) -> np.ndarray:
    return heading_from(ctx.data.xaxis[_HIP_JNT], ctx.data.xmat[ctx.torso_body_id])


def min_foot_floor_dist(ctx) -> float:
    m, d = ctx.model, ctx.data
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ft = np.zeros(6)
    ids = ctx.foot_collision_geom_ids["right"] + ctx.foot_collision_geom_ids["left"]
    return float(min(mujoco.mj_geomDistance(m, d, g, floor, 1.0, ft) for g in ids))


def settle_and_perturb(ctx, **kw):
    out = _ORIG_SETTLE(ctx, **kw)
    d = ctx.data
    dist0 = min_foot_floor_dist(ctx)
    dh, dr, dp = _PERT
    if dh or dr or dp:
        H = heading_frame(ctx)
        R = axis_angle_mat(H[:, 0], np.deg2rad(dr)) @ axis_angle_mat(H[:, 1], np.deg2rad(dp))
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.flatten())
        qn = np.zeros(4)
        mujoco.mju_mulQuat(qn, q, d.qpos[3:7].copy())  # world-frame rotation applied first
        d.qpos[3:7] = qn / np.linalg.norm(qn)
        d.qpos[ctx.qpos_idx] += np.deg2rad(dh)
        mujoco.mj_forward(ctx.model, d)
        # keep the same foot-floor clearance as the unperturbed post-settle spawn
        dist1 = min_foot_floor_dist(ctx)
        d.qpos[2] += dist0 - dist1
        mujoco.mj_forward(ctx.model, d)
    _PERT_INFO.update(spawn_clear_m=dist0, hip0_deg=float(np.rad2deg(d.qpos[ctx.qpos_idx])))
    _LOG.clear()
    return out


def logging_fall(ctx, **kw):
    d = ctx.data
    _LOG.append((d.time, d.qpos[ctx.qpos_idx], *d.xpos[ctx.torso_body_id], *d.xmat[ctx.torso_body_id],
                 *d.xaxis[_HIP_JNT], float(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),
                 *d.subtree_com[_ROOT_BODY]))  # whole-robot CoM (passive logging only)
    return _ORIG_FALL(ctx, **kw)


def init_worker():
    global _CTX, _HIP_JNT, _ROOT_BODY
    sweep.ITERATION_DURATION = sweep.T_WAIT + WALK_S
    sweep.TORQUE_LIMIT = TORQUE_LIMIT
    sweep.settle_spawn_orientation = settle_and_perturb
    sweep.check_has_fallen = logging_fall
    _CTX = sweep.load_simulation(MODEL_XML)
    _HIP_JNT = mujoco.mj_name2id(_CTX.model, mujoco.mjtObj.mjOBJ_JOINT, sweep.JOINT_NAME)
    free = [j for j in range(_CTX.model.njnt) if _CTX.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == 1
    _ROOT_BODY = int(_CTX.model.jnt_bodyid[free[0]])


def rel_rpy(mats: np.ndarray, r0: np.ndarray, h0: np.ndarray) -> np.ndarray:
    r = mats.reshape(-1, 3, 3)
    m = h0.T @ (r @ r0.T) @ h0
    yaw = np.unwrap(np.arctan2(m[:, 1, 0], m[:, 0, 0]))
    pitch = np.arcsin(np.clip(-m[:, 2, 0], -1, 1))
    roll = np.arctan2(m[:, 2, 1], m[:, 2, 2])
    return np.rad2deg(np.column_stack([roll, pitch, yaw]))


def run(job):
    global _PERT
    amp, kd, pid = job
    _PERT = tuple(SCALE * v for v in PERTURB[pid])
    row = {"amp_deg": amp, "Kd": kd, "perturb_id": pid,
           "d_hip_deg": _PERT[0], "d_roll_deg": _PERT[1], "d_pitch_deg": _PERT[2]}
    params = {"foot_x": FOOT_X, "foot_y": FOOT_Y, "Kp": KP, "Kd": kd,
              "start_amp_mult": START_AMP_MULT, "start_freq_mult": START_FREQ_MULT,
              "amp_deg": amp, "freq_hz": FREQ_HZ}
    try:
        res = sweep.run_single_trial(_CTX, params, verbose=False)
    except Exception as e:  # flag, never drop
        row.update(outcome="CRASH", error=f"{type(e).__name__}: {e}", nan_detected=True)
        traceback.print_exc()
        return row
    L = np.asarray(_LOG, float)
    t, q, pos, mats, axes, finite = L[:, 0], L[:, 1], L[:, 2:5], L[:, 5:14], L[:, 14:17], L[:, 17]
    com = L[:, 18:21]
    nan_detected = bool((finite < 1).any() or not np.isfinite(L).all())
    warn = {mujoco.mjtWarning(i).name: int(_CTX.data.warning[i].number)
            for i in range(len(_CTX.data.warning)) if _CTX.data.warning[i].number}

    t0 = sweep.T_WAIT
    w1 = 2 * np.pi * FREQ_HZ * START_FREQ_MULT
    t_trans = t0 + np.pi / w1
    period = 1.0 / FREQ_HZ
    t_ss = t_trans + period  # steady window starts one full gait period after startup half-cycle
    i0 = int(np.searchsorted(t, t0))
    h0 = heading_from(axes[i0], mats[i0])
    fwd0 = h0[:2, 0]
    # path-integrated progress along the instantaneous heading (robust to turning)
    hd = np.array([heading_from(a, r)[:2, 0] for a, r in zip(axes[i0:], mats[i0:])])
    dxy = np.diff(pos[i0:, :2], axis=0)
    inst_fwd = np.r_[0.0, np.cumsum(np.einsum("ij,ij->i", dxy, hd[:-1]))]
    fell = bool(res["Fell"])
    t_end = float(t[-1])
    disp = pos[-1, :2] - pos[i0, :2]
    fwd_disp = float(disp @ fwd0)

    if fell:
        outcome = "FALL"
    elif nan_detected:
        outcome = "NAN"
    else:
        outcome = "WALK" if inst_fwd[-1] >= WALK_MIN_M else "STAND"

    rpy = rel_rpy(mats, mats[i0].reshape(3, 3), h0)
    n_str = int(np.floor((t_end - t_ss) / period + 1e-9))
    strides = [(t_ss + k * period, t_ss + (k + 1) * period) for k in range(max(n_str, 0))]
    def per_stride_pp(sig):
        vals = [np.ptp(sig[(t >= a) & (t < b)]) for a, b in strides]
        return float(np.mean(vals)) if vals else float("nan")
    if strides:
        ia, ib = int(np.searchsorted(t, strides[0][0])), int(np.searchsorted(t, strides[-1][1])) - 1
        v_ss = float((inst_fwd[ib - i0] - inst_fwd[ia - i0]) / (t[ib] - t[ia]))
    else:
        v_ss = float("nan")
    row.update(
        outcome=outcome,
        fell_code=fell,
        time_to_fall_s=round(t_end - t0, 3) if fell else float("nan"),
        fwd_progress_inst_heading_m=float(inst_fwd[-1]),
        fwd_disp_initial_heading_m=fwd_disp,
        # Hardware definition: CoM displacement (gait onset -> end) on the onset heading / walking time.
        # Walking time = 20 s if no fall, else onset -> fall (as in the hardware methods).
        com_disp_onset_heading_m=float((com[-1, :2] - com[i0, :2]) @ fwd0),
        walk_time_s=float(min(t_end, t0 + WALK_S) - t0),
        speed_hw_def_mps=float((com[-1, :2] - com[i0, :2]) @ fwd0) / float(min(t_end, t0 + WALK_S) - t0),
        net_disp_mag_m=float(np.linalg.norm(disp)),
        lateral_disp_m=float(disp @ h0[:2, 1]),
        code_forward_progress_m=float(res["Forward_Progress"]),  # along torso x == hip axis (lateral!)
        mean_fwd_vel_steady_mps=v_ss,
        n_steady_strides=len(strides),
        hip_p2p_deg=per_stride_pp(np.rad2deg(q)),
        roll_range_deg=per_stride_pp(rpy[:, 0]),
        pitch_range_deg=per_stride_pp(rpy[:, 1]),
        yaw_range_deg=per_stride_pp(rpy[:, 2]),
        net_yaw_deg=float(rpy[-1, 2]),
        alternating_steps=int(res["Alternating_Steps"]),
        code_gait_quality_pass=bool(res["Gait_Quality_Pass"]),
        survival_s=float(res["Survival_Time_s"]),
        spawn_foot_clear_m=_PERT_INFO.get("spawn_clear_m"),
        hip0_deg=_PERT_INFO.get("hip0_deg"),
        nan_detected=nan_detected,
        mj_warnings=json.dumps(warn) if warn else "",
        error="",
    )
    return row


def main():
    out = Path(sys.argv[1]).resolve() if Path(sys.argv[1]).is_absolute() else None
    assert out is not None, "pass an absolute output dir"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a, k, p) for k in KDS for a in AMPS for p in PERTURB]
    if len(sys.argv) > 2 and sys.argv[2] == "smoke":
        jobs = [(45.0, 8.2, p) for p in PERTURB]
    with ProcessPoolExecutor(max_workers=min(18, len(jobs)), initializer=init_worker) as pool:
        rows = []
        for r in pool.map(run, jobs):
            rows.append(r)
            print(f"amp={r['amp_deg']:g} Kd={r['Kd']:g} p{r['perturb_id']} -> {r['outcome']} "
                  f"fwd={r.get('fwd_progress_inst_heading_m', float('nan')):.3f} fwd0={r.get('fwd_disp_initial_heading_m', float('nan')):.3f} yaw={r.get('net_yaw_deg', float('nan')):.0f} ttf={r.get('time_to_fall_s', '')}", flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / "results.csv")


if __name__ == "__main__":
    main()
