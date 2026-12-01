import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.stats import qmc


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


VERBOSE = _env_flag("TEST_SIM_SWEEP_VERBOSE", True)


def vprint(*args, verbose: bool = True, **kwargs) -> None:
    if verbose:
        print(*args, **kwargs)


JOINT_NAME = "hip"
TORSO_BODY_NAME = "motor"
T_WAIT = 3.0
USE_RAMP = False
RAMP_TIME = 1.0
CMD_DELAY_STEPS = 1
ITERATION_DURATION = 30.0
FULL_SURVIVAL_S = ITERATION_DURATION - 0.1
MIN_SWING_CLEARANCE = 0.02
MIN_ALTERNATING_STEPS = 1
ANALYSIS_STRIDE = 2

# Fall rule: height collapse is immediate. Brief tips that recover must not kill
# a trial — require sustained lean before calling it a fall.
FALL_HEIGHT_M = 0.5
FALL_TILT_DEG = 55.0
FALL_TILT_HOLD_S = 0.50

# After applying foot offsets, zero-amp settle then bake freejoint quat before gait.
# Needed whenever hip/foot offsets change so spawn lean matches stance.
SETTLE_BEFORE_TRIAL = True
SETTLE_BEFORE_TRIAL_S = 8.0
SETTLE_AVG_WINDOW_S = 2.0
SETTLE_KP = 45.0
SETTLE_KD = 7.0

RANGES = {
    "foot_x": (-0.078, 0.078),
    "foot_y": (-0.065, 0.0),
    "Kp": (20.0, 90.0),
    "Kd": (2.0, 15.0),
    "start_amp_mult": (0.8, 1.8),
    "start_freq_mult": (0.7, 1.4),
    "amp_deg": (20.0, 40.0),
    "freq_hz": (0.4, 0.8),
}

# Foot placement for Bigfoot CAD export is already baked into robot.xml.
# Runtime offsets stay zero unless you intentionally shift feet in scripts.
FIXED_FOOT_X = 0.0
FIXED_FOOT_Y = 0.0


def fixed_foot_params() -> dict[str, float]:
    return {"foot_x": FIXED_FOOT_X, "foot_y": FIXED_FOOT_Y}

FOOT_GEOM_NAMES = [
    "right_foot_1",
    "right_foot_2",
    "right_foot_3",
    "left_foot_1",
    "left_foot_2",
    "left_foot_3",
    "right_foot_1_col",
    "right_foot_2_col",
    "right_foot_3_col",
    "left_foot_1_col",
    "left_foot_2_col",
    "left_foot_3_col",
]

RIGHT_COLLISION_GEOM_NAMES = [
    "right_foot_1_col",
    "right_foot_2_col",
    "right_foot_3_col",
]

LEFT_COLLISION_GEOM_NAMES = [
    "left_foot_1_col",
    "left_foot_2_col",
    "left_foot_3_col",
]


@dataclass
class SimulationContext:
    model: mujoco.MjModel
    data: mujoco.MjData
    total_mass: float
    gravity: float
    torso_body_id: int
    qpos_idx: int
    qvel_idx: int
    original_geom_pos: dict[str, np.ndarray]
    foot_parent_body_ids: tuple[int, ...]
    original_body_ipos: dict[int, np.ndarray]
    original_body_inertia: dict[int, tuple[np.ndarray, np.ndarray]]
    debug_geom_id: int
    foot_collision_geom_ids: dict[str, tuple[int, ...]]


def generate_lhs_samples(n_trials: int) -> list[dict]:
    """Latin Hypercube sampler for space coverage."""
    sampler = qmc.LatinHypercube(d=8)
    samples = sampler.random(n=n_trials)

    keys = sorted(list(RANGES.keys()))
    bounds_low = [RANGES[k][0] for k in keys]
    bounds_high = [RANGES[k][1] for k in keys]
    scaled = qmc.scale(samples, bounds_low, bounds_high)

    return [dict(zip(keys, row)) for row in scaled]


def load_simulation(model_xml_path: str | Path) -> SimulationContext:
    model = mujoco.MjModel.from_xml_path(str(model_xml_path))
    data = mujoco.MjData(model)
    total_mass = sum(model.body_mass[i] for i in range(model.nbody))
    gravity = 9.81

    torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY_NAME)
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, JOINT_NAME)
    if joint_id == -1 or torso_body_id == -1:
        raise ValueError(f"Could not find joint '{JOINT_NAME}' or body '{TORSO_BODY_NAME}'.")

    qpos_idx = model.jnt_qposadr[joint_id]
    qvel_idx = model.jnt_dofadr[joint_id]

    original_geom_pos = {}
    foot_parent_body_ids = set()
    for name in FOOT_GEOM_NAMES:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id != -1:
            original_geom_pos[name] = model.geom_pos[geom_id].copy()
            foot_parent_body_ids.add(model.geom_bodyid[geom_id])

    original_body_ipos = {bid: model.body_ipos[bid].copy() for bid in foot_parent_body_ids}
    original_body_inertia = {
        bid: (model.body_inertia[bid].copy(), model.body_iquat[bid].copy()) for bid in foot_parent_body_ids
    }
    debug_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_3_col")
    foot_collision_geom_ids = {
        "right": tuple(
            geom_id
            for geom_id in (
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in RIGHT_COLLISION_GEOM_NAMES
            )
            if geom_id != -1
        ),
        "left": tuple(
            geom_id
            for geom_id in (
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in LEFT_COLLISION_GEOM_NAMES
            )
            if geom_id != -1
        ),
    }

    return SimulationContext(
        model=model,
        data=data,
        total_mass=total_mass,
        gravity=gravity,
        torso_body_id=torso_body_id,
        qpos_idx=qpos_idx,
        qvel_idx=qvel_idx,
        original_geom_pos=original_geom_pos,
        foot_parent_body_ids=tuple(sorted(foot_parent_body_ids)),
        original_body_ipos=original_body_ipos,
        original_body_inertia=original_body_inertia,
        debug_geom_id=debug_geom_id,
        foot_collision_geom_ids=foot_collision_geom_ids,
    )


def average_quaternions(quats: np.ndarray) -> np.ndarray:
    q = np.asarray(quats, dtype=float)
    if q.ndim != 2 or q.shape[1] != 4 or len(q) == 0:
        raise ValueError(f"Expected non-empty (N,4) quats, got {getattr(q, 'shape', None)}")
    aligned = q.copy()
    dots = aligned @ aligned[0]
    aligned[dots < 0.0] *= -1.0
    mean = aligned.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-12:
        raise RuntimeError("Quaternion average collapsed to zero.")
    return mean / norm


def quat_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=float)
    w, x, y, z = q
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=float)


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=float,
    )


def lock_quat_yaw(settled_quat: np.ndarray, yaw_reference_quat: np.ndarray) -> np.ndarray:
    """Keep settled roll/pitch, but preserve yaw from the reference spawn quat."""
    settled_rpy = quat_to_rpy(settled_quat)
    ref_rpy = quat_to_rpy(yaw_reference_quat)
    return rpy_to_quat(float(settled_rpy[0]), float(settled_rpy[1]), float(ref_rpy[2]))


def settle_spawn_orientation(
    ctx: SimulationContext,
    *,
    settle_s: float = SETTLE_BEFORE_TRIAL_S,
    avg_window_s: float = SETTLE_AVG_WINDOW_S,
    kp: float = SETTLE_KP,
    kd: float = SETTLE_KD,
) -> np.ndarray:
    """Hold hip at 0, average freejoint quat, reset time with settled lean at spawn xyz.

    Yaw is locked to the pre-settle heading — contact torques otherwise spin the
    freejoint during settle and produce unreproducible spawn leans.
    """
    spawn_xyz = ctx.data.qpos[0:3].copy()
    spawn_quat = ctx.data.qpos[3:7].copy()
    dt = float(ctx.model.opt.timestep)
    n_steps = int(np.ceil(settle_s / dt))
    avg_start_t = settle_s - avg_window_s
    free_quats: list[np.ndarray] = []

    for _ in range(n_steps):
        pos = ctx.data.qpos[ctx.qpos_idx]
        vel = ctx.data.qvel[ctx.qvel_idx]
        tau = kp * (0.0 - pos) + kd * (0.0 - vel)
        ctx.data.ctrl[0] = hip_ctrl(ctx.model, tau, vel)
        mujoco.mj_step(ctx.model, ctx.data)
        if ctx.data.time >= avg_start_t:
            free_quats.append(ctx.data.qpos[3:7].copy())

    if not free_quats:
        raise RuntimeError("Settle collected no quaternion samples.")

    mean_free = lock_quat_yaw(average_quaternions(np.asarray(free_quats)), spawn_quat)

    # Restart gait clock at t=0 with settled orientation (keep spawn translation).
    hip_qpos = float(ctx.data.qpos[ctx.qpos_idx])
    mujoco.mj_resetData(ctx.model, ctx.data)
    ctx.data.qpos[0:3] = spawn_xyz
    ctx.data.qpos[3:7] = mean_free
    ctx.data.qpos[ctx.qpos_idx] = hip_qpos
    ctx.data.qvel[:] = 0.0
    ctx.data.ctrl[:] = 0.0
    mujoco.mj_forward(ctx.model, ctx.data)
    return mean_free


FOOT_MASS_KG = 1.13  # each foot, as weighed (ICRA analysis mass model)


def foot_deltas(foot_x: float, foot_y: float, foot_z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Geom shifts in each foot's parent-body frame: (right on "motor", left on the hip child)."""
    return np.array([foot_x, foot_y, foot_z]), np.array([foot_z, -foot_y, foot_x])


def _parallel(d: np.ndarray) -> np.ndarray:
    return float(d @ d) * np.eye(3) - np.outer(d, d)


def offset_feet(
    model: mujoco.MjModel,
    foot_x: float,
    foot_y: float,
    foot_z: float = 0.0,
    *,
    original_geom_pos: dict[str, np.ndarray],
    original_body: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Move the foot geoms and carry the foot's mass with them.

    Each foot is FOOT_MASS_KG of its parent body's lumped inertial, so the body COM moves by
    (FOOT_MASS_KG / body mass) times the foot's shift, in the same body frame as that foot,
    and the body inertia takes the matching parallel-axis change (foot treated as rigidly
    translated). original_* are the unshifted values, so repeated calls do not accumulate.
    original_body: body id -> (ipos, principal inertia, iquat).
    """
    delta_right, delta_left = foot_deltas(foot_x, foot_y, foot_z)
    moved: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # body -> (foot pos, delta)
    for name in FOOT_GEOM_NAMES:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id == -1:
            continue
        delta = delta_right if "right" in name.lower() else delta_left
        model.geom_pos[geom_id] = original_geom_pos[name] + delta
        moved.setdefault(int(model.geom_bodyid[geom_id]), (original_geom_pos[name], delta))

    for bid, (ipos, inertia, iquat) in original_body.items():
        if bid not in moved:
            continue
        p, delta = moved[bid]
        mass = float(model.body_mass[bid])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, iquat)
        R = R.reshape(3, 3)
        I_old = R @ np.diag(inertia) @ R.T  # about the old COM, body frame
        c_new = ipos + (FOOT_MASS_KG / mass) * delta
        I_c_old = I_old + FOOT_MASS_KG * (_parallel(p + delta - ipos) - _parallel(p - ipos))
        I_new = I_c_old - mass * _parallel(c_new - ipos)
        vals, vecs = np.linalg.eigh(I_new)
        if np.linalg.det(vecs) < 0:
            vecs[:, 0] = -vecs[:, 0]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, vecs.flatten())
        model.body_ipos[bid] = c_new
        model.body_inertia[bid] = vals
        model.body_iquat[bid] = q


def hip_ctrl(model: mujoco.MjModel, tau_hip: float, hip_vel: float) -> float:
    """Hip torque command (N m at the joint) -> ctrl for the hip actuator.

    Bigfoot/robot.xml's hip is a <dcmotor>: ctrl is the winding voltage and MuJoCo applies
    tau = gear * K/R * (V - K * gear * hip_vel). This inverts it, as the MIT driver's current
    loop does (drive the current, cancel back-EMF). The torque limit and the supply clamp are
    the model's own (saturation, motor side; ctrlrange). A plain <motor> takes torque: tau/gear.
    """
    gear = float(model.actuator_gear[0, 0])
    if model.actuator_gaintype[0] != mujoco.mjtGain.mjGAIN_DCMOTOR:
        return float(tau_hip / gear)
    R, K = model.actuator_gainprm[0, 0], model.actuator_gainprm[0, 1]
    return float(R * (tau_hip / gear) / K + K * gear * hip_vel)


def apply_foot_offsets(ctx: SimulationContext, foot_x: float, foot_y: float) -> None:
    """Applies foot offsets, moving each parent body's COM and inertia with its foot."""
    offset_feet(
        ctx.model, foot_x, foot_y,
        original_geom_pos=ctx.original_geom_pos,
        original_body={bid: (ctx.original_body_ipos[bid], *ctx.original_body_inertia[bid])
                       for bid in ctx.foot_parent_body_ids},
    )
    mujoco.mj_setConst(ctx.model, ctx.data)
    mujoco.mj_forward(ctx.model, ctx.data)


def torso_tilt_deg(ctx: SimulationContext) -> float:
    torso_up_z = ctx.data.xmat[ctx.torso_body_id][8]
    return float(np.rad2deg(np.arccos(np.clip(torso_up_z, -1.0, 1.0))))


def check_has_fallen(
    ctx: SimulationContext,
    *,
    fall_state: dict | None = None,
    dt: float | None = None,
    height_threshold: float = FALL_HEIGHT_M,
    angle_threshold_deg: float = FALL_TILT_DEG,
    tilt_hold_s: float = FALL_TILT_HOLD_S,
) -> bool:
    """True when the robot has actually collapsed.

    Height below threshold is an immediate fall. Lean alone is not — a brief tip
    that recovers (common at gait startup) must not kill the trial. Lean only
    counts after it stays above ``angle_threshold_deg`` for ``tilt_hold_s``.

    Pass a mutable ``fall_state`` dict and ``dt`` each step to accumulate lean
    time. Without state, only the height rule applies (safe default).
    """
    if ctx.data.xpos[ctx.torso_body_id][2] < height_threshold:
        return True

    tilt = torso_tilt_deg(ctx)
    if fall_state is None or dt is None:
        return False

    if tilt > angle_threshold_deg:
        fall_state["tilt_hold_s"] = float(fall_state.get("tilt_hold_s", 0.0)) + float(dt)
    else:
        fall_state["tilt_hold_s"] = 0.0
    return fall_state["tilt_hold_s"] >= tilt_hold_s


def calculate_sine_reference(t: float, hip_omega: float, leg_amp_rad: float, start_amp_mult: float, start_freq_mult: float) -> tuple[float, float]:
    w1 = hip_omega * start_freq_mult
    w2 = hip_omega
    t0 = T_WAIT
    at = start_amp_mult * leg_amp_rad
    a_steady = leg_amp_rad
    t_transition = t0 + np.pi / w1

    if t <= t0:
        return 0.0, 0.0
    if t < t_transition:
        phase = w1 * (t - t0)
        return at * np.sin(phase), at * w1 * np.cos(phase)

    phase = w2 * (t - t_transition)
    return -a_steady * np.sin(phase), -a_steady * w2 * np.cos(phase)


def normalize_xy(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    xy = np.asarray(vec[:2], dtype=float)
    norm = np.linalg.norm(xy)
    if norm < 1e-9:
        return fallback.copy()
    return xy / norm


def get_heading_axes(xmat_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rot = np.asarray(xmat_flat, dtype=float).reshape(3, 3)
    forward_xy = normalize_xy(rot[:, 0], fallback=np.array([1.0, 0.0]))
    left_xy = np.array([-forward_xy[1], forward_xy[0]])
    return forward_xy, left_xy


def collect_active_contact_geom_ids(data: mujoco.MjData) -> set[int]:
    active_geom_ids = set()
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]
        active_geom_ids.add(int(contact.geom1))
        active_geom_ids.add(int(contact.geom2))
    return active_geom_ids


def collect_foot_contact_flags(
    data: mujoco.MjData,
    right_geom_ids: tuple[int, ...],
    left_geom_ids: tuple[int, ...],
) -> tuple[bool, bool]:
    right_in_contact = False
    left_in_contact = False
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if not right_in_contact and (geom1 in right_geom_ids or geom2 in right_geom_ids):
            right_in_contact = True
        if not left_in_contact and (geom1 in left_geom_ids or geom2 in left_geom_ids):
            left_in_contact = True
        if right_in_contact and left_in_contact:
            break
    return right_in_contact, left_in_contact


def get_mean_geom_position(data: mujoco.MjData, geom_ids: tuple[int, ...]) -> np.ndarray:
    if not geom_ids:
        return np.zeros(3, dtype=float)
    total = np.zeros(3, dtype=float)
    for geom_id in geom_ids:
        total += data.geom_xpos[geom_id]
    return total / len(geom_ids)


def compute_walk_score(
    fell: bool,
    forward_progress: float,
    lateral_drift: float,
    heading_change_rad: float,
    slip_ratio: float,
    alternating_steps: int,
    min_swing_clearance: float,
) -> float:
    bounded_slip_ratio = min(slip_ratio, 10.0)
    score = forward_progress - 0.5 * lateral_drift - 0.25 * heading_change_rad - 0.1 * bounded_slip_ratio
    if fell:
        score -= 2.0
    if alternating_steps < MIN_ALTERNATING_STEPS:
        score -= 0.5
    if min_swing_clearance < MIN_SWING_CLEARANCE:
        score -= 0.5
    return score


def build_replay_params(params: dict) -> dict[str, float]:
    return {
        "foot_x": float(params["foot_x"]),
        "foot_y": float(params["foot_y"]),
        "Kp": float(params["Kp"]),
        "Kd": float(params["Kd"]),
        "start_amp_mult": float(params["start_amp_mult"]),
        "start_freq_mult": float(params["start_freq_mult"]),
        "amp_deg": float(params["amp_deg"]),
        "freq_hz": float(params["freq_hz"]),
    }


def run_single_trial(ctx: SimulationContext, params: dict, verbose: bool = True) -> dict:
    mujoco.mj_resetData(ctx.model, ctx.data)

    replay_params = build_replay_params(params)

    apply_foot_offsets(ctx, replay_params["foot_x"], replay_params["foot_y"])
    mujoco.mj_forward(ctx.model, ctx.data)

    if SETTLE_BEFORE_TRIAL:
        settle_quat = settle_spawn_orientation(ctx)
        vprint(
            "Settled spawn quat: "
            f"{settle_quat[0]:.5f} {settle_quat[1]:.5f} {settle_quat[2]:.5f} {settle_quat[3]:.5f}",
            verbose=verbose,
        )

    if ctx.debug_geom_id != -1:
        vprint(f"Global Position: {ctx.data.geom_xpos[ctx.debug_geom_id]}", verbose=verbose)

    start_torso_xy = ctx.data.xpos[ctx.torso_body_id][:2].copy()
    start_forward_xy, start_left_xy = get_heading_axes(ctx.data.xmat[ctx.torso_body_id])
    hip_omega = replay_params["freq_hz"] * 2 * np.pi
    leg_amp_rad = np.deg2rad(replay_params["amp_deg"])
    cmd_buffer = [0.0] * CMD_DELAY_STEPS
    fell = False
    max_steps = int(ITERATION_DURATION / ctx.model.opt.timestep)
    energy_used = 0.0
    path_length = 0.0
    prev_torso_xy = start_torso_xy.copy()
    instantaneous_forward_progress = 0.0
    instantaneous_forward_absolute = 0.0
    instantaneous_lateral_progress = 0.0
    right_geom_ids = ctx.foot_collision_geom_ids["right"]
    left_geom_ids = ctx.foot_collision_geom_ids["left"]
    right_in_contact, left_in_contact = collect_foot_contact_flags(ctx.data, right_geom_ids, left_geom_ids)
    foot_metrics = {}
    landing_sequence: list[str] = []
    for side, geom_ids in (("right", right_geom_ids), ("left", left_geom_ids)):
        foot_center = get_mean_geom_position(ctx.data, geom_ids)
        foot_metrics[side] = {
            "geom_ids": geom_ids,
            "baseline_z": float(foot_center[2]),
            "prev_xy": foot_center[:2].copy(),
            "prev_contact": right_in_contact if side == "right" else left_in_contact,
            "current_air_max_clearance": 0.0,
            "max_clearance": 0.0,
            "contact_slip": 0.0,
            "landings": 0,
        }

    def update_gait_metrics() -> None:
        nonlocal path_length
        nonlocal instantaneous_forward_progress
        nonlocal instantaneous_forward_absolute
        nonlocal instantaneous_lateral_progress
        nonlocal prev_torso_xy

        torso_xy = ctx.data.xpos[ctx.torso_body_id][:2].copy()
        torso_delta_xy = torso_xy - prev_torso_xy
        path_length += float(np.linalg.norm(torso_delta_xy))
        current_forward_xy, current_left_xy = get_heading_axes(ctx.data.xmat[ctx.torso_body_id])
        instantaneous_forward_step = float(np.dot(torso_delta_xy, current_forward_xy))
        instantaneous_lateral_step = float(np.dot(torso_delta_xy, current_left_xy))
        instantaneous_forward_progress += instantaneous_forward_step
        instantaneous_forward_absolute += abs(instantaneous_forward_step)
        instantaneous_lateral_progress += abs(instantaneous_lateral_step)
        prev_torso_xy = torso_xy

        right_contact_now, left_contact_now = collect_foot_contact_flags(ctx.data, right_geom_ids, left_geom_ids)
        contact_flags = {"right": right_contact_now, "left": left_contact_now}

        for side, metrics in foot_metrics.items():
            foot_center = get_mean_geom_position(ctx.data, metrics["geom_ids"])
            current_xy = foot_center[:2]
            if metrics["prev_contact"]:
                metrics["contact_slip"] += float(np.linalg.norm(current_xy - metrics["prev_xy"]))
            metrics["prev_xy"] = current_xy.copy()

            clearance = float(foot_center[2] - metrics["baseline_z"])
            metrics["max_clearance"] = max(metrics["max_clearance"], clearance)

            in_contact = contact_flags[side]
            if not in_contact:
                metrics["current_air_max_clearance"] = max(metrics["current_air_max_clearance"], clearance)
            elif not metrics["prev_contact"]:
                if metrics["current_air_max_clearance"] >= MIN_SWING_CLEARANCE:
                    metrics["landings"] += 1
                    landing_sequence.append(side)
                metrics["current_air_max_clearance"] = 0.0

            metrics["prev_contact"] = in_contact

    last_analysis_step = 0
    fall_state = {"tilt_hold_s": 0.0}
    dt = float(ctx.model.opt.timestep)

    for step_idx in range(1, max_steps + 1):
        t = ctx.data.time
        target_pos_rad, target_vel_rad = calculate_sine_reference(
            t,
            hip_omega,
            leg_amp_rad,
            replay_params["start_amp_mult"],
            replay_params["start_freq_mult"],
        )

        current_pos = ctx.data.qpos[ctx.qpos_idx]
        current_vel = ctx.data.qvel[ctx.qvel_idx]

        ramp = min(1.0, t / RAMP_TIME) if USE_RAMP and RAMP_TIME > 0 else 1.0
        tau = (
            replay_params["Kp"] * ramp * (target_pos_rad - current_pos)
            + replay_params["Kd"] * ramp * (target_vel_rad - current_vel)
        )
        cmd_buffer.append(tau)
        ctx.data.ctrl[0] = hip_ctrl(ctx.model, cmd_buffer.pop(0), current_vel)

        mujoco.mj_step(ctx.model, ctx.data)
        # energy from the torque the motor actually delivered (after the model's limit)
        energy_used += abs(ctx.data.qfrc_actuator[ctx.qvel_idx] * current_vel) * ctx.model.opt.timestep

        analysis_due = (step_idx % ANALYSIS_STRIDE) == 0
        if analysis_due:
            update_gait_metrics()
            last_analysis_step = step_idx

        if check_has_fallen(ctx, fall_state=fall_state, dt=dt):
            if not analysis_due:
                update_gait_metrics()
                last_analysis_step = step_idx
            vprint(
                f"   [DEBUG] Fell at t={ctx.data.time:.3f}s. "
                f"Height={ctx.data.xpos[ctx.torso_body_id][2]:.2f}m "
                f"tilt={torso_tilt_deg(ctx):.1f}deg "
                f"tilt_hold={fall_state['tilt_hold_s']:.2f}s",
                verbose=verbose,
            )
            fell = True
            break

    if not fell and last_analysis_step != max_steps:
        update_gait_metrics()

    final_torso_xy = ctx.data.xpos[ctx.torso_body_id][:2].copy()
    displacement_xy = final_torso_xy - start_torso_xy
    distance = float(np.linalg.norm(displacement_xy))
    forward_progress = float(np.dot(displacement_xy, start_forward_xy))
    # Logging-only direction metrics (not used in fitness yet).
    backward_progress = float(max(0.0, -forward_progress))
    walked_backward = bool(forward_progress < -0.01)
    lateral_drift = float(abs(np.dot(displacement_xy, start_left_xy)))
    final_forward_xy, _ = get_heading_axes(ctx.data.xmat[ctx.torso_body_id])
    heading_change_rad = float(
        np.arccos(np.clip(np.dot(start_forward_xy, final_forward_xy), -1.0, 1.0))
    )
    forward_efficiency = forward_progress / path_length if path_length > 1e-6 else 0.0
    total_contact_slip = float(sum(metrics["contact_slip"] for metrics in foot_metrics.values()))
    if forward_progress > 1e-6:
        slip_ratio = total_contact_slip / forward_progress
    else:
        slip_ratio = 999.0 if total_contact_slip > 0 else 0.0
    alternating_steps = sum(
        1 for previous, current in zip(landing_sequence, landing_sequence[1:]) if current != previous
    )
    landing_count = len(landing_sequence)
    min_swing_clearance = float(
        min(metrics["max_clearance"] for metrics in foot_metrics.values()) if foot_metrics else 0.0
    )
    gait_quality_pass = (
        (not fell)
        and instantaneous_forward_absolute > instantaneous_lateral_progress
        and alternating_steps >= MIN_ALTERNATING_STEPS
        and min_swing_clearance >= MIN_SWING_CLEARANCE
    )
    walk_score = compute_walk_score(
        fell=fell,
        forward_progress=forward_progress,
        lateral_drift=lateral_drift,
        heading_change_rad=heading_change_rad,
        slip_ratio=slip_ratio,
        alternating_steps=alternating_steps,
        min_swing_clearance=min_swing_clearance,
    )
    cot = (energy_used / (ctx.total_mass * ctx.gravity * distance)) if distance > 1e-6 else float("inf")
    survival_time_s = float(ctx.data.time)

    return {
        "Foot_X": replay_params["foot_x"],
        "Foot_Y": replay_params["foot_y"],
        "Kp": replay_params["Kp"],
        "Kd": replay_params["Kd"],
        "Start_Amp_Mult": replay_params["start_amp_mult"],
        "Start_Freq_Mult": replay_params["start_freq_mult"],
        "Amplitude_Deg": replay_params["amp_deg"],
        "Frequency_Hz": replay_params["freq_hz"],
        "Replay_Params_JSON": json.dumps(replay_params, sort_keys=True),
        "Fell": fell,
        "Survival_Time_s": survival_time_s,
        "Distance_Traversed": distance,
        "Forward_Progress": forward_progress,
        "Backward_Progress": backward_progress,
        "Walked_Backward": walked_backward,
        "Lateral_Drift": lateral_drift,
        "Instantaneous_Forward_Progress": instantaneous_forward_progress,
        "Instantaneous_Forward_Absolute": instantaneous_forward_absolute,
        "Instantaneous_Lateral_Progress": instantaneous_lateral_progress,
        "Path_Length": path_length,
        "Forward_Efficiency": forward_efficiency,
        "Heading_Change_Deg": float(np.rad2deg(heading_change_rad)),
        "Right_Landings": foot_metrics["right"]["landings"],
        "Left_Landings": foot_metrics["left"]["landings"],
        "Landing_Count": landing_count,
        "Alternating_Steps": alternating_steps,
        "Right_Max_Swing_Clearance": float(foot_metrics["right"]["max_clearance"]),
        "Left_Max_Swing_Clearance": float(foot_metrics["left"]["max_clearance"]),
        "Min_Swing_Clearance": min_swing_clearance,
        "Right_Contact_Slip": float(foot_metrics["right"]["contact_slip"]),
        "Left_Contact_Slip": float(foot_metrics["left"]["contact_slip"]),
        "Total_Contact_Slip": total_contact_slip,
        "Slip_Ratio": slip_ratio,
        "Gait_Quality_Pass": gait_quality_pass,
        "Walk_Score": walk_score,
        "CoT": cot,
    }


def should_save_result(result_row: dict, save_all_results: bool) -> bool:
    passed = result_row["Gait_Quality_Pass"]
    return save_all_results or passed


def attach_metadata(rows: list[dict], metadata: dict | None) -> list[dict]:
    if not metadata:
        return rows
    clean_metadata = {key: value for key, value in metadata.items() if value is not None}
    if not clean_metadata:
        return rows
    return [{**clean_metadata, **row} for row in rows]


def run_parameter_chunk(
    model_xml_path: str | Path,
    parameter_rows: list[dict],
    save_all_results: bool,
    metadata: dict | None = None,
    verbose: bool = True,
    progress_every: int | None = None,
    progress_offset: int = 0,
    total_trials_override: int | None = None,
) -> list[dict]:
    ctx = load_simulation(model_xml_path)
    results = []

    total_trials = len(parameter_rows)
    vprint(
        (
            f"Starting random sweep: {total_trials} trials. "
            "Saving results with gait-quality pass."
        ),
        verbose=verbose,
    )

    for trial_idx, params in enumerate(parameter_rows, 1):
        result_row = run_single_trial(ctx, params, verbose=verbose)
        passed = result_row["Gait_Quality_Pass"]
        vprint(
            f"[{trial_idx:>5}/{total_trials}] "
            f"freq={params['freq_hz']:.2f}Hz amp={params['amp_deg']:.1f}° "
            f"Kp={params['Kp']:.1f} Kd={params['Kd']:.1f} "
            f"fx={params['foot_x']:.3f} fy={params['foot_y']:.3f} | "
            f"fell={result_row['Fell']} survival={result_row['Survival_Time_s']:.2f}s "
            f"dist={result_row['Distance_Traversed']:.2f}m "
            f"forward={result_row['Forward_Progress']:.2f}m "
            f"backward={result_row['Backward_Progress']:.2f}m "
            f"backwards={result_row['Walked_Backward']} "
            f"drift={result_row['Lateral_Drift']:.2f}m "
            f"inst_fwd={result_row['Instantaneous_Forward_Progress']:.2f}m "
            f"inst_fwd_abs={result_row['Instantaneous_Forward_Absolute']:.2f}m "
            f"inst_lat={result_row['Instantaneous_Lateral_Progress']:.2f}m "
            f"steps={result_row['Alternating_Steps']} clearance={result_row['Min_Swing_Clearance']:.3f}m "
            f"score={result_row['Walk_Score']:.3f} CoT={result_row['CoT']:.3f}| "
            f"{'SAVED' if passed else 'skipped'}",
            verbose=verbose,
        )

        if should_save_result(result_row, save_all_results):
            results.append(result_row)

        if progress_every:
            global_trial_idx = progress_offset + trial_idx
            total_for_progress = total_trials_override or total_trials
            if global_trial_idx % progress_every == 0:
                pair_label = metadata.get("Pair_Index") if metadata else "?"
                run_label = metadata.get("Run_Index") if metadata else "?"
                print(
                    f"Pair {pair_label} run {run_label}: completed "
                    f"{global_trial_idx}/{total_for_progress} trials",
                    flush=True,
                )

    vprint(f"Save rate: {len(results)}/{total_trials} = {len(results)/total_trials*100:.1f}%", verbose=verbose)
    return attach_metadata(results, metadata)


def write_results(rows: list[dict], csv_file: str | Path, append: bool = False, verbose: bool = True) -> None:
    if not rows:
        vprint("\nSweep complete. No trials met the criteria.", verbose=verbose)
        return

    csv_file = str(csv_file)
    write_header = True
    if append and os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
        write_header = False

    mode = "a" if append else "w"
    with open(csv_file, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    vprint(f"\nSweep complete. {len(rows)} rows saved to '{csv_file}'.", verbose=verbose)


def main() -> None:
    num_trials = int(os.environ.get("NUM_TRIALS", "500"))
    model_xml_path = os.environ.get("MODEL_XML_PATH", "modified_model.xml")
    results_csv = os.environ.get("SWEEP_RESULTS_CSV", "sweep_results.csv")
    append_results = os.environ.get("SWEEP_APPEND_RESULTS", "0") == "1"
    save_all_results = os.environ.get("SWEEP_SAVE_ALL_RESULTS", "0") == "1"
    metadata = {
        "Mesh_X": os.environ.get("SWEEP_MESH_X"),
        "Mesh_Y": os.environ.get("SWEEP_MESH_Y"),
        "Mesh_X_Index": os.environ.get("SWEEP_MESH_X_INDEX"),
        "Mesh_Y_Index": os.environ.get("SWEEP_MESH_Y_INDEX"),
        "Pair_Index": os.environ.get("SWEEP_PAIR_INDEX"),
        "Run_Index": os.environ.get("SWEEP_RUN_INDEX"),
        "Mesh_Generator": os.environ.get("SWEEP_MESH_GENERATOR"),
        "Mesh_Generator_Entry_XML": os.environ.get("SWEEP_MESH_GENERATOR_ENTRY_XML"),
        "Mesh_Generator_SCAD": os.environ.get("SWEEP_MESH_GENERATOR_SCAD"),
    }

    parameter_rows = generate_lhs_samples(num_trials)
    results = run_parameter_chunk(
        model_xml_path=model_xml_path,
        parameter_rows=parameter_rows,
        save_all_results=save_all_results,
        metadata=metadata,
        verbose=VERBOSE,
    )
    write_results(results, results_csv, append=append_results, verbose=VERBOSE)


if __name__ == "__main__":
    main()
