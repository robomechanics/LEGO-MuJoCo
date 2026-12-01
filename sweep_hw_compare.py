#!/usr/bin/env python3
"""Sim sweeps scored with the hardware-paper metric definitions.

Sweeps (all at fixed foot geometry, default nominal = zero offsets):
  1  hardware conditions   0.53 Hz at commanded 40, 43, 45, 47 deg
  2  realized amplitudes   0.53 Hz at 31.3, 34.7, 35.0 deg (hardware realized)
  3  amp x freq grid       around 0.53 Hz

Metric definitions (match hardware methods):
  - Heading: horizontal direction perpendicular to the hip motor axis, signed
    toward the robot's walking direction (-body y).
  - Velocity: CoM displacement projected onto the heading at the starting pose,
    divided by total walking time. Walking = WALK_TIME_S (hardware: 20 s) from
    gait onset (T_WAIT); after a fall, from gait onset to the fall.
  - Roll / pitch / yaw: body rotation relative to the starting pose (gait onset),
    ZYX Euler in the starting heading frame (roll about heading, pitch about the
    hip axis, yaw about vertical); per-stride half peak-to-peak, averaged over
    the whole strides in the walking period. Sim has no missing frames.
  - Realized hip amplitude: per-stride half peak-to-peak of measured hip angle.
  - Stride frequency: from upward zero crossings of the measured hip angle.
  - Signed net yaw: mean relative yaw over the last stride (deg, +CCW).
  - Hip torque: RMS / peak |tau| of applied torque in the window.
  - Mechanical power: mean of max(tau * qdot, 0) over the window.
  - Success: no fall through the end of the walking window, >= SUCCESS_MIN_STEPS alternating
    steps, forward displacement on heading over the walking window
    >= SUCCESS_MIN_FORWARD_M.
  - Time to fall: seconds from gait start (T_WAIT) to fall; NaN if survived.

Sim is deterministic: one trial per condition, no trial spread. Per-stride SD
is reported as within-trial variability only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))

import mujoco
import numpy as np

import test_sim_sweep as sweep

# ── Match test_sim_closedloop.py ──────────────────────────────────────────────
KP = 29.1
KD = 8.2
TORQUE_LIMIT = 32.0  # hip, N m = robot.xml saturation (4) x gear (8); for the saturation metric
T_WAIT = 3.0
START_FREQ_MULT = 1.93
START_AMP_MULT = 1.7
CMD_DELAY_STEPS = 1
STARTUP_SETTLE_S = 8.0
STARTUP_SETTLE_AVG_S = 2.0
STARTUP_SETTLE_KP = 45.0
STARTUP_SETTLE_KD = 7.0

NOMINAL_FOOT_X = 0.0
NOMINAL_FOOT_Y = 0.0

MODEL_XML = Path("Bigfoot/scene.xml")
OUT_DIR = Path("data/sweeps/hw_compare")

WALK_TIME_S = 20.0  # hardware walking period (mocap)
SUCCESS_MIN_STEPS = 4
SUCCESS_MIN_FORWARD_M = 0.10

HW_FREQ_HZ = 0.53
SWEEP1_AMPS = (40.0, 43.0, 45.0, 47.0)
SWEEP2_AMPS = (31.3, 34.7, 35.0)
HARDWARE_VELOCITY = {  # commanded amp -> (mean, sd) m/s, or None if 0 of N walked
    40.0: (0.064, 0.020),
    43.0: (0.090, 0.010),
    45.0: (0.197, 0.014),
    47.0: None,
}

CSV_FIELDS = (
    "Sweep", "Foot_X", "Foot_Y", "Cmd_Amp_Deg", "Cmd_Freq_Hz",
    "Success", "Fell", "Time_To_Fall_s", "Alternating_Steps", "N_Strides",
    "Walk_Time_s", "Velocity_mps", "Stride_Vel_Mean_mps", "Stride_Vel_SD_mps",
    "Heading_Alignment", "Lateral_Velocity_mps",
    "Realized_Amp_Deg", "Realized_Amp_SD_Deg", "Stride_Freq_Hz",
    "Roll_HalfPP_Deg", "Pitch_HalfPP_Deg", "Yaw_HalfPP_Deg",
    "Net_Yaw_Deg", "Yaw_Rate_Dps",
    "Hip_Torque_RMS_Nm", "Hip_Torque_Peak_Nm", "Torque_Sat_Frac",
    "Mech_Power_Pos_W",
)

_CTX: sweep.SimulationContext | None = None
_SPAWN: tuple[np.ndarray, np.ndarray] | None = None


def heading_axes(hip_axis: np.ndarray, body_xmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N,3) hip axis, (N,9) body xmat -> (N,3) heading, (N,3) lateral; both horizontal."""
    axis = np.asarray(hip_axis, dtype=float).reshape(-1, 3)
    body_y = np.asarray(body_xmat, dtype=float).reshape(-1, 3, 3)[:, :, 1]
    fwd = np.cross(axis, [0.0, 0.0, 1.0])
    fwd[:, 2] = 0.0
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    fwd *= np.where(np.sum(fwd * -body_y, axis=1) < 0.0, -1.0, 1.0)[:, None]
    lat = np.cross([0.0, 0.0, 1.0], fwd)
    return fwd, lat


def relative_rpy(body_xmat: np.ndarray, r0: np.ndarray, h0: np.ndarray) -> np.ndarray:
    """(N,9) body xmat -> (N,3) roll, pitch, yaw (rad) relative to r0, in frame h0."""
    r = np.asarray(body_xmat, dtype=float).reshape(-1, 3, 3)
    m = h0.T @ (r @ r0.T) @ h0
    yaw = np.arctan2(m[:, 1, 0], m[:, 0, 0])
    pitch = np.arcsin(np.clip(-m[:, 2, 0], -1.0, 1.0))
    roll = np.arctan2(m[:, 2, 1], m[:, 2, 2])
    return np.column_stack([roll, pitch, np.unwrap(yaw)])


def _init_worker(
    foot_x: float, foot_y: float, start_amp_mult: float, start_freq_mult: float, kp: float, kd: float
) -> None:
    global _CTX, _SPAWN, START_AMP_MULT, START_FREQ_MULT, KP, KD
    START_AMP_MULT, START_FREQ_MULT, KP, KD = start_amp_mult, start_freq_mult, kp, kd
    sweep.T_WAIT = T_WAIT
    ctx = sweep.load_simulation(MODEL_XML)
    sweep.apply_foot_offsets(ctx, foot_x, foot_y)
    sweep.settle_spawn_orientation(
        ctx,
        settle_s=STARTUP_SETTLE_S,
        avg_window_s=STARTUP_SETTLE_AVG_S,
        kp=STARTUP_SETTLE_KP,
        kd=STARTUP_SETTLE_KD,
    )
    _CTX = ctx
    _SPAWN = (ctx.data.qpos.copy(), ctx.data.qvel.copy())


def run_trial(amp_deg: float, freq_hz: float, walk_time_s: float = WALK_TIME_S) -> dict:
    ctx = _CTX
    m, d = ctx.model, ctx.data
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = _SPAWN
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)

    dt = float(m.opt.timestep)
    omega = 2.0 * np.pi * freq_hz
    amp_rad = np.deg2rad(amp_deg)
    period = 1.0 / freq_hz
    t_steady = T_WAIT + np.pi / (omega * START_FREQ_MULT)
    t_walk0 = T_WAIT
    t_walk1 = T_WAIT + walk_time_s
    n_steps = int(np.ceil(t_walk1 / dt)) + 1
    cmd_buffer = [0.0] * CMD_DELAY_STEPS
    fall_state = {"tilt_hold_s": 0.0}
    fell = False
    root = 1  # freejoint body; subtree_com[root] = whole-robot CoM

    t_log = np.empty(n_steps)
    q_log = np.empty(n_steps)
    qd_log = np.empty(n_steps)
    tau_log = np.empty(n_steps)
    com_log = np.empty((n_steps, 3))
    mat_log = np.empty((n_steps, 9))
    axis_log = np.empty((n_steps, 3))
    hip_jnt = int(m.dof_jntid[ctx.qvel_idx])

    right_ids = ctx.foot_collision_geom_ids["right"]
    left_ids = ctx.foot_collision_geom_ids["left"]
    r0, l0 = sweep.collect_foot_contact_flags(d, right_ids, left_ids)
    feet = {
        side: {
            "ids": ids,
            "z0": float(sweep.get_mean_geom_position(d, ids)[2]),
            "prev": c,
            "clear": 0.0,
        }
        for side, ids, c in (("right", right_ids, r0), ("left", left_ids, l0))
    }
    landings: list[str] = []

    def update_steps() -> None:
        rn, ln = sweep.collect_foot_contact_flags(d, right_ids, left_ids)
        for side, now in (("right", rn), ("left", ln)):
            f = feet[side]
            clear = float(sweep.get_mean_geom_position(d, f["ids"])[2] - f["z0"])
            if not now:
                f["clear"] = max(f["clear"], clear)
            elif not f["prev"]:
                if f["clear"] >= sweep.MIN_SWING_CLEARANCE:
                    landings.append(side)
                f["clear"] = 0.0
            f["prev"] = now

    n = 0
    for i in range(n_steps):
        tp, tv = sweep.calculate_sine_reference(d.time, omega, amp_rad, START_AMP_MULT, START_FREQ_MULT)
        q, qd = d.qpos[ctx.qpos_idx], d.qvel[ctx.qvel_idx]
        cmd_buffer.append(KP * (tp - q) + KD * (tv - qd))
        d.ctrl[0] = sweep.hip_ctrl(m, cmd_buffer.pop(0), qd)
        mujoco.mj_step(m, d)

        t_log[i] = d.time
        q_log[i] = d.qpos[ctx.qpos_idx]
        qd_log[i] = d.qvel[ctx.qvel_idx]
        tau_log[i] = d.qfrc_actuator[ctx.qvel_idx]  # hip torque
        com_log[i] = d.subtree_com[root]
        mat_log[i] = d.xmat[ctx.torso_body_id]
        axis_log[i] = d.xaxis[hip_jnt]
        n = i + 1

        if i % sweep.ANALYSIS_STRIDE == 0:
            update_steps()
        if sweep.check_has_fallen(ctx, fall_state=fall_state, dt=dt):
            fell = True
            break

    t, q, qd, tau = t_log[:n], q_log[:n], qd_log[:n], tau_log[:n]
    com = com_log[:n]
    fwd, lat = heading_axes(axis_log[:n], mat_log[:n])
    i0 = int(min(np.searchsorted(t, t_walk0), n - 1))  # starting pose = gait onset
    h0 = np.column_stack([fwd[i0], lat[i0], [0.0, 0.0, 1.0]])
    rpy = np.rad2deg(relative_rpy(mat_log[:n], mat_log[i0].reshape(3, 3), h0))
    alt_steps = sum(1 for a, b in zip(landings, landings[1:]) if a != b)

    # Steady strides, phased on the commanded steady sine.
    t_end = float(t[-1])
    n_full = int(np.floor((min(t_end, t_walk1) - t_steady) / period + 1e-9))
    bounds = [t_steady + k * period for k in range(n_full + 1)]
    strides = list(zip(bounds[:-1], bounds[1:]))

    row = {
        "Cmd_Amp_Deg": float(amp_deg),
        "Cmd_Freq_Hz": float(freq_hz),
        "Fell": fell,
        "Time_To_Fall_s": float(t_end - T_WAIT) if fell else float("nan"),
        "Alternating_Steps": int(alt_steps),
        "N_Strides": len(strides),
    }
    nan_keys = [k for k in CSV_FIELDS if k not in row and k not in ("Sweep", "Foot_X", "Foot_Y", "Success")]
    if not strides:
        row.update({k: float("nan") for k in nan_keys})
        row["Walk_Time_s"] = 0.0
        row["Success"] = False
        return row

    idx = [np.where((t >= a) & (t < b))[0] for a, b in strides]
    win = np.where((t >= strides[0][0]) & (t < strides[-1][1]))[0]

    def at(time_s: float) -> int:
        return int(min(np.searchsorted(t, time_s), n - 1))

    # Velocity: CoM displacement on starting heading / total walking time.
    w0, w1 = t_walk0, min(t_end, t_walk1)
    walk_time = w1 - w0
    heading0, lateral0 = fwd[i0, :2], lat[i0, :2]
    disp = com[at(w1), :2] - com[at(w0), :2]
    velocity = float(disp @ heading0) / walk_time
    lateral = float(disp @ lateral0) / walk_time
    dist = float(np.linalg.norm(disp))
    stride_vel = [
        float((com[at(b), :2] - com[at(a), :2]) @ fwd[at(a), :2]) / (b - a)
        for a, b in strides
    ]

    def half_pp(sig: np.ndarray) -> tuple[float, float]:
        vals = [0.5 * (sig[ix].max() - sig[ix].min()) for ix in idx]
        return float(np.mean(vals)), float(np.std(vals))

    roll_hpp, _ = half_pp(rpy[:, 0])
    pitch_hpp, _ = half_pp(rpy[:, 1])
    yaw_hpp, _ = half_pp(rpy[:, 2])
    amp_mean, amp_sd = half_pp(np.rad2deg(q))

    qw = q[win] - np.mean(q[win])
    up = np.where((qw[:-1] < 0) & (qw[1:] >= 0))[0]
    if len(up) >= 2:
        tc = t[win][up] - qw[up] * (t[win][up + 1] - t[win][up]) / (qw[up + 1] - qw[up])
        stride_freq = float(1.0 / np.mean(np.diff(tc)))
    else:
        stride_freq = float("nan")

    net_yaw = float(np.mean(rpy[idx[-1], 2]))
    yaw_rate = net_yaw / walk_time

    tau_w, qd_w = tau[win], qd[win]
    power = np.clip(tau_w * qd_w, 0.0, None)

    row.update({
        "Walk_Time_s": float(walk_time),
        "Velocity_mps": velocity,
        "Stride_Vel_Mean_mps": float(np.mean(stride_vel)),
        "Stride_Vel_SD_mps": float(np.std(stride_vel)),
        "Heading_Alignment": float(disp @ heading0 / dist) if dist > 1e-9 else float("nan"),
        "Lateral_Velocity_mps": lateral,
        "Realized_Amp_Deg": amp_mean,
        "Realized_Amp_SD_Deg": amp_sd,
        "Stride_Freq_Hz": stride_freq,
        "Roll_HalfPP_Deg": roll_hpp,
        "Pitch_HalfPP_Deg": pitch_hpp,
        "Yaw_HalfPP_Deg": yaw_hpp,
        "Net_Yaw_Deg": net_yaw,
        "Yaw_Rate_Dps": yaw_rate,
        "Hip_Torque_RMS_Nm": float(np.sqrt(np.mean(tau_w ** 2))),
        "Hip_Torque_Peak_Nm": float(np.max(np.abs(tau_w))),
        "Torque_Sat_Frac": float(np.mean(np.abs(tau_w) >= TORQUE_LIMIT - 1e-6)),
        "Mech_Power_Pos_W": float(np.mean(power)),
    })
    row["Success"] = bool(
        (not fell) and alt_steps >= SUCCESS_MIN_STEPS and float(disp @ heading0) >= SUCCESS_MIN_FORWARD_M
    )
    return row


def _eval(job: tuple[float, float]) -> dict:
    return run_trial(*job)


def run_jobs(
    jobs: list[tuple[float, float]], foot_x: float, foot_y: float, workers: int,
    start_amp_mult: float, start_freq_mult: float, kp: float = KP, kd: float = KD,
) -> list[dict]:
    with ProcessPoolExecutor(
        max_workers=max(1, min(workers, len(jobs))),
        initializer=_init_worker,
        initargs=(foot_x, foot_y, start_amp_mult, start_freq_mult, kp, kd),
    ) as pool:
        rows = list(pool.map(_eval, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    for r in rows:
        r["Foot_X"], r["Foot_Y"] = foot_x, foot_y
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.5g}" if isinstance(r[k], float) else r[k]) for k in CSV_FIELDS})


def fmt(x: float, nd: int = 3) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def bring_back_table(rows: list[dict]) -> str:
    lines = [
        "| Commanded amp (°) | Realized amp sim (°) | Freq (Hz) | Sim velocity (m/s) | Hardware velocity (m/s) | Sim success |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        hw = HARDWARE_VELOCITY.get(r["Cmd_Amp_Deg"], "n/a")
        hw_s = "0 of 6 walked" if hw is None else (hw if isinstance(hw, str) else f"{hw[0]:.3f} ± {hw[1]:.3f}")
        succ = "yes" if r["Success"] else (f"fell at {r['Time_To_Fall_s']:.1f} s" if r["Fell"] else "no")
        lines.append(
            f"| {r['Cmd_Amp_Deg']:g} | {fmt(r['Realized_Amp_Deg'], 1)} | {r['Cmd_Freq_Hz']:.2f} | "
            f"{fmt(r['Velocity_mps']) if r['Success'] else '(' + fmt(r['Velocity_mps']) + ')'} | {hw_s} | {succ} |"
        )
    return "\n".join(lines)


def plot_grid(rows: list[dict], amps: np.ndarray, freqs: np.ndarray, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    vel = np.full((len(freqs), len(amps)), np.nan)
    status = np.zeros((len(freqs), len(amps)))  # 0 fell, 1 survived not walking, 2 success
    lookup = {(round(r["Cmd_Amp_Deg"], 3), round(r["Cmd_Freq_Hz"], 3)): r for r in rows}
    for iy, f in enumerate(freqs):
        for ix, a in enumerate(amps):
            r = lookup[(round(a, 3), round(f, 3))]
            status[iy, ix] = 2 if r["Success"] else (0 if r["Fell"] else 1)
            if r["Success"]:
                vel[iy, ix] = r["Velocity_mps"]

    da, df = amps[1] - amps[0], freqs[1] - freqs[0]
    ext = (amps[0] - da / 2, amps[-1] + da / 2, freqs[0] - df / 2, freqs[-1] + df / 2)
    fig, ax = plt.subplots(figsize=(10, 7))
    bg = np.ones((*status.shape, 3))
    bg[status == 0] = 0.25
    bg[status == 1] = 0.85
    ax.imshow(bg, origin="lower", extent=ext, aspect="auto", interpolation="nearest")
    im = ax.imshow(vel, origin="lower", extent=ext, aspect="auto", interpolation="nearest", cmap="viridis")
    fig.colorbar(im, ax=ax, label="Velocity on heading (m/s), successful trials")
    for a, hw in HARDWARE_VELOCITY.items():
        ax.plot(a, HW_FREQ_HZ, "o", mfc="none", mec="red", ms=10)
    ax.axhline(HW_FREQ_HZ, color="red", lw=0.8, ls=":")
    ax.set_xlabel("Commanded hip amplitude (°)")
    ax.set_ylabel("Commanded frequency (Hz)")
    ax.set_title(f"{title}\ndark = fell, light gray = survived but did not walk, red = hardware conditions")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweeps", default="1,2,3", help="Comma list of sweeps to run")
    p.add_argument("--foot-x", type=float, default=NOMINAL_FOOT_X)
    p.add_argument("--foot-y", type=float, default=NOMINAL_FOOT_Y)
    p.add_argument("--start-amp-mult", type=float, default=START_AMP_MULT)
    p.add_argument("--start-freq-mult", type=float, default=START_FREQ_MULT)
    p.add_argument("--kp", type=float, default=KP)
    p.add_argument("--kd", type=float, default=KD)
    p.add_argument("--tag", default="nominal", help="Output filename tag")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--amp-range", type=float, nargs=3, default=(20.0, 60.0, 1.0), metavar=("LO", "HI", "STEP"))
    p.add_argument("--freq-range", type=float, nargs=3, default=(0.30, 0.90, 0.02), metavar=("LO", "HI", "STEP"))
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    sweeps = {s.strip() for s in args.sweeps.split(",")}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"foot_x": args.foot_x, "foot_y": args.foot_y, "params": {
        "KP": args.kp, "KD": args.kd, "TORQUE_LIMIT": TORQUE_LIMIT, "T_WAIT": T_WAIT,
        "START_AMP_MULT": args.start_amp_mult, "START_FREQ_MULT": args.start_freq_mult,
        "WALK_TIME_S": WALK_TIME_S,
    }}

    for name, amps in (("1", SWEEP1_AMPS), ("2", SWEEP2_AMPS)):
        if name not in sweeps:
            continue
        rows = run_jobs([(a, HW_FREQ_HZ) for a in amps], args.foot_x, args.foot_y, args.workers,
                        args.start_amp_mult, args.start_freq_mult, args.kp, args.kd)
        for r in rows:
            r["Sweep"] = name
        write_csv(rows, out / f"sweep{name}_{args.tag}.csv")
        table = bring_back_table(rows)
        print(f"\n## Sweep {name} ({args.tag}, foot_x={args.foot_x}, foot_y={args.foot_y}, "
              f"sam={args.start_amp_mult}, sfm={args.start_freq_mult}, kp={args.kp}, kd={args.kd})\n{table}")
        summary[f"sweep{name}"] = rows

    if "3" in sweeps:
        lo, hi, st = args.amp_range
        amps = np.round(np.arange(lo, hi + st / 2, st), 3)
        lo, hi, st = args.freq_range
        freqs = np.round(np.arange(lo, hi + st / 2, st), 3)
        jobs = [(float(a), float(f)) for f in freqs for a in amps]
        rows = run_jobs(jobs, args.foot_x, args.foot_y, args.workers,
                        args.start_amp_mult, args.start_freq_mult, args.kp, args.kd)
        for r in rows:
            r["Sweep"] = "3"
        write_csv(rows, out / f"sweep3_{args.tag}.csv")
        plot_grid(rows, amps, freqs, out / f"sweep3_{args.tag}.png",
                  f"Sweep 3 ({args.tag}: foot_x={args.foot_x}, foot_y={args.foot_y})")
        n_succ = sum(r["Success"] for r in rows)
        print(f"\n## Sweep 3 ({args.tag}): {n_succ}/{len(rows)} successful")
        summary["sweep3_success_count"] = n_succ

    (out / f"summary_{args.tag}.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
