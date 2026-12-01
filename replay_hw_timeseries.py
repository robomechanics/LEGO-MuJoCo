#!/usr/bin/env python3
"""COM trial: commanded sine vs. a hardware motor log replayed as the hip target.

1. Reads a hardware motor log (TimeSeries Data/TestNNtimeseries.csv, 100 Hz) and
   identifies the gait: frequency from steady-state zero crossings, realized
   leg amplitude (per-stride half peak-to-peak), rest offset and gait onset.
2. Runs the current model (Bigfoot/scene.xml, test_sim_closedloop.py controller)
   with the commanded sine (calculate_sine_reference) at the session's commanded
   leg_amp_rad and the measured frequency.
3. Runs the same model with the logged hip position as the PD position target
   (rest offset removed, onset aligned to T_WAIT, velocity target = d(position)/dt).
4. Plots both COM trajectories (onset heading frame) and both hip trajectories,
   with the mocap COM of the same take as a reference when available.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import mujoco
import numpy as np

import test_sim_sweep as sweep
from sweep_hw_compare import heading_axes

# ── Match test_sim_closedloop.py ──────────────────────────────────────────────
KP = 29.1
KD = 8.2
TORQUE_LIMIT = 32.0  # hip, N m: only the "mit" branch needs it (robot.xml caps the dcmotor)
T_WAIT = 3.0
START_FREQ_MULT = 1.93
START_AMP_MULT = 1.7
CMD_DELAY_STEPS = 1
FOOT_X = 0.004
FOOT_Y = -0.023
STARTUP_SETTLE_S = 8.0
STARTUP_SETTLE_AVG_S = 2.0
STARTUP_SETTLE_KP = 45.0
STARTUP_SETTLE_KD = 7.0
# "dcmotor": the PD output goes to robot.xml's dcmotor actuator, whose input is a voltage
#   (1 unit -> Kt/R * gear = 3.6 N m at the hip, plus ~5.6 N m s/rad back-EMF damping), so
#   KP/KD are not joint gains. This is how test_sim_closedloop.py drives the robot.
# "mit": the hardware's MIT mode (torque control on the output shaft): the PD torque is
#   applied at the hip joint, clipped at TORQUE_LIMIT, and the dcmotor is disconnected
#   after the settle (gear 0), so KP/KD are the joint gains the motor driver uses.
ACTUATOR = "dcmotor"

WALK_TIME_S = 20.0
MODEL_XML = Path("Bigfoot/scene.xml")
ANALYSIS = Path("../BigFoot-ICRA2027sub-analysis")
TS_DIR = ANALYSIS / "TimeSeries Data/TimeSeries Data"
MOCAP_DIR = ANALYSIS / "results/45amp/trajectories"
OUT_DIR = Path("data/sweeps/hw_replay")
SESSION_CMD_AMP_DEG = 45.0  # TimeSeries Data/ is the 45amp session (results/45amp/summary.txt)
ONSET_THRESH_DEG = 1.0
HW_GAIT_HZ = 0.523  # results/45amp/summary.txt


def load_log(path: Path) -> dict:
    """Read a motor log and identify rest offset, gait onset, frequency and amplitude."""
    raw = np.genfromtxt(path, delimiter=",", names=True)
    t, q = raw["time_s"] - raw["time_s"][0], raw["position_rad"]  # some logs use epoch time
    gap = np.where(np.diff(t) > 0.1)[0]  # motorwave logs pause ~1 s after the gait ends
    if len(gap):
        t, q = t[: gap[0] + 1], q[: gap[0] + 1]
    still = (t > 0.5) & (np.abs(np.gradient(q, t)) < 0.02)
    rest = float(np.median(q[still][: np.searchsorted(t[still], 3.5)]))
    moving = np.abs(q - rest) > np.deg2rad(ONSET_THRESH_DEG)
    i_on = int(np.argmax(moving & (t > 0.5)))
    # walk back to the last sample still at rest
    while i_on > 0 and abs(q[i_on - 1] - rest) > np.deg2rad(0.1):
        i_on -= 1
    t_on = float(t[i_on])

    # steady state: skip the startup half-cycle and first stride
    ss = t > t_on + 3.0
    qs = q[ss] - np.mean(q[ss])
    up = np.where((qs[:-1] < 0) & (qs[1:] >= 0))[0]
    ts = t[ss]
    tc = ts[up] - qs[up] * (ts[up + 1] - ts[up]) / (qs[up + 1] - qs[up])
    freq = float(1.0 / np.mean(np.diff(tc)))
    half_pp = [0.5 * np.ptp(qs[a:b]) for a, b in zip(up[:-1], up[1:])]
    return {
        "t": t, "q": q, "rest_rad": rest, "t_onset_s": t_on,
        "freq_hz": freq, "realized_amp_rad": float(np.mean(half_pp)),
        "realized_amp_sd_rad": float(np.std(half_pp)),
        "center_rad": float(np.mean(q[ss]) - rest),
        "startup_peak_rad": float(np.max(q[(t > t_on) & (t < t_on + 1.5)]) - rest),
    }


def log_reference(log: dict):
    """Hip target from the log: rest -> 0, gait onset -> T_WAIT, hold ends."""
    t_sim = log["t"] - log["t_onset_s"] + T_WAIT
    q_ref = log["q"] - log["rest_rad"]
    qd_ref = np.gradient(q_ref, t_sim)

    def ref(t: float) -> tuple[float, float]:
        if t <= t_sim[0] or t <= T_WAIT:
            return 0.0, 0.0
        if t >= t_sim[-1]:
            return float(q_ref[-1]), 0.0
        return float(np.interp(t, t_sim, q_ref)), float(np.interp(t, t_sim, qd_ref))

    return ref


def make_ctx(tweak=None, settle_damping: float = 0.0) -> tuple[sweep.SimulationContext, tuple[np.ndarray, np.ndarray]]:
    """Load, offset feet, optionally tweak(model), then settle the spawn pose.

    tweak runs after apply_foot_offsets, which rewrites body_ipos and geom_pos.
    settle_damping (N m s/rad) damps the freejoint's rotation during the settle only, so
    the robot comes to rest like one set down by hand instead of rocking off its toes.
    """
    sweep.T_WAIT = T_WAIT
    ctx = sweep.load_simulation(MODEL_XML)
    sweep.apply_foot_offsets(ctx, FOOT_X, FOOT_Y)
    if tweak is not None:
        tweak(ctx.model)
        mujoco.mj_setConst(ctx.model, ctx.data)
        mujoco.mj_forward(ctx.model, ctx.data)
    rot_damping = ctx.model.dof_damping[3:6].copy()
    ctx.model.dof_damping[3:6] += settle_damping
    sweep.settle_spawn_orientation(
        ctx, settle_s=STARTUP_SETTLE_S, avg_window_s=STARTUP_SETTLE_AVG_S,
        kp=STARTUP_SETTLE_KP, kd=STARTUP_SETTLE_KD,
    )
    ctx.model.dof_damping[3:6] = rot_damping
    if ACTUATOR == "mit":
        ctx.model.actuator_gear[0, 0] = 0.0  # no dcmotor force or back-EMF; torque via qfrc_applied
    return ctx, (ctx.data.qpos.copy(), ctx.data.qvel.copy())


def run_trial(ctx, spawn, ref, on_step=None, torque=None) -> dict:
    """PD-track ref(t) -> (q, qd) for T_WAIT + WALK_TIME_S; log COM and hip.

    on_step(model, data), if given, is called after every physics step (e.g. contacts, video).
    torque(t), if given, returns a hip torque (N m) to apply instead of the PD output, or None
    to keep the PD at that time (e.g. PD hold before onset, a replayed torque after).
    """
    m, d = ctx.model, ctx.data
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = spawn
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)

    dt = float(m.opt.timestep)
    n_steps = int(np.ceil((T_WAIT + WALK_TIME_S) / dt)) + 1
    cmd_buffer = [0.0] * CMD_DELAY_STEPS
    fall_state = {"tilt_hold_s": 0.0}
    hip_jnt = int(m.dof_jntid[ctx.qvel_idx])
    root = 1  # freejoint body; subtree_com[root] = whole-robot CoM
    rotor = int(m.jnt_bodyid[hip_jnt])  # the other half, across the hip
    log = {k: [] for k in ("t", "q_ref", "q", "tau", "com", "mat", "mat_rotor", "axis")}
    fell = False

    for _ in range(n_steps):
        tp, tv = ref(d.time)
        q, qd = d.qpos[ctx.qpos_idx], d.qvel[ctx.qvel_idx]
        tau_in = torque(d.time) if torque is not None else None
        cmd_buffer.append(KP * (tp - q) + KD * (tv - qd) if tau_in is None else tau_in)
        if ACTUATOR == "mit":
            d.qfrc_applied[ctx.qvel_idx] = float(np.clip(cmd_buffer.pop(0), -TORQUE_LIMIT, TORQUE_LIMIT))
        else:
            d.ctrl[0] = sweep.hip_ctrl(m, cmd_buffer.pop(0), qd)
        mujoco.mj_step(m, d)
        if on_step is not None:
            on_step(m, d)

        log["t"].append(d.time)
        log["q_ref"].append(tp)
        log["q"].append(float(d.qpos[ctx.qpos_idx]))
        log["tau"].append(float(d.qfrc_actuator[ctx.qvel_idx] + d.qfrc_applied[ctx.qvel_idx]))  # at the hip
        log["com"].append(d.subtree_com[root].copy())
        log["mat"].append(d.xmat[ctx.torso_body_id].copy())
        log["mat_rotor"].append(d.xmat[rotor].copy())
        log["axis"].append(d.xaxis[hip_jnt].copy())
        if sweep.check_has_fallen(ctx, fall_state=fall_state, dt=dt):
            fell = True
            break

    out = {k: np.asarray(v) for k, v in log.items()}
    t, com = out["t"], out["com"]
    fwd, lat = heading_axes(out["axis"], out["mat"])
    i0 = int(np.searchsorted(t, T_WAIT))
    rel = com[:, :2] - com[i0, :2]
    out["com_fwd"] = rel @ fwd[i0, :2]  # onset heading frame
    out["com_lat"] = rel @ lat[i0, :2]
    walk_time = float(min(t[-1], T_WAIT + WALK_TIME_S) - T_WAIT)
    out["fell"] = fell
    out["time_to_fall_s"] = float(t[-1] - T_WAIT) if fell else float("nan")
    out["walk_time_s"] = walk_time
    out["velocity_mps"] = float(out["com_fwd"][-1]) / walk_time
    out["lateral_mps"] = float(out["com_lat"][-1]) / walk_time
    ss = t > T_WAIT + 3.0
    q_ss = out["q"][ss]
    out["sim_realized_amp_deg"] = float(np.rad2deg(0.5 * np.ptp(q_ss))) if q_ss.size else float("nan")
    return out


def load_mocap(take: str) -> dict | None:
    """Mocap COM of the same take, walking frames, in its onset heading frame."""
    path = MOCAP_DIR / f"{take}.csv"
    if not path.exists():
        return None
    with path.open() as fh:
        rows = [r for r in csv.DictReader(fh)]
    walk = [r for r in rows if r["label"] == "walk" and r["com_x"] and r["heading_x"]]
    if not walk:
        return None
    t = np.array([float(r["t_s"]) for r in walk])
    xy = np.array([[float(r["com_x"]), float(r["com_y"])] for r in walk])
    hs = np.array([[float(r["heading_x"]), float(r["heading_y"])] for r in walk])
    h = hs[t - t[0] <= 1.0 / HW_GAIT_HZ].mean(axis=0)  # mean heading over the first stride
    h /= np.linalg.norm(h)
    lat = np.array([-h[1], h[0]])
    rel = xy - xy[0]
    keep = t - t[0] <= WALK_TIME_S
    return {"t": (t - t[0])[keep], "fwd": (rel @ h)[keep], "lat": (rel @ lat)[keep]}


def plot(log: dict, sine: dict, replay: dict, mocap: dict | None, amp_rad: float, test: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    blue, orange, gray, ink, muted = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1), width_ratios=(1.2, 1))
    ax_xy = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_q = fig.add_subplot(gs[1, :])

    sine_lbl = f"Sim, sine input ({np.rad2deg(amp_rad):.0f}°, {log['freq_hz']:.3f} Hz)"
    replay_lbl = f"Sim, {test} log input"
    for res, color, lbl in ((sine, blue, sine_lbl), (replay, orange, replay_lbl)):
        i0 = int(np.searchsorted(res["t"], T_WAIT))
        x, y = res["com_fwd"][i0:], res["com_lat"][i0:]
        ax_xy.plot(x, y, color=color, lw=2, label=lbl)
        ax_xy.plot(x[-1], y[-1], "X" if res["fell"] else "o", color=color, ms=9, mec="white", mew=1.5)
        ax_t.plot(res["t"][i0:] - T_WAIT, res["com_fwd"][i0:], color=color, lw=2, label=lbl)
    if mocap is not None:
        ax_xy.plot(mocap["fwd"], mocap["lat"], color=gray, lw=1.5, ls="--", label=f"Hardware mocap ({test.lower()})")
        ax_t.plot(mocap["t"], mocap["fwd"], color=gray, lw=1.5, ls="--", label="Hardware mocap")
    ax_xy.plot(0, 0, "s", color=ink, ms=6)
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set_xlabel("Forward on onset heading (m)")
    ax_xy.set_ylabel("Lateral (m, + left)")
    ax_xy.set_title("COM path from gait onset  (■ start, ● end, ✕ fell)", color=ink, loc="left")
    ax_xy.grid(True)
    ax_xy.legend(frameon=False, loc="best")
    ax_t.set_xlabel("Time since gait onset (s)")
    ax_t.set_ylabel("Forward COM displacement (m)")
    ax_t.set_title("Forward progress", color=ink, loc="left")
    ax_t.grid(True)

    for res, color, name in ((sine, blue, "sine"), (replay, orange, "log")):
        tt = res["t"] - T_WAIT
        ax_q.plot(tt, np.rad2deg(res["q_ref"]), color=color, lw=1.2, ls=":", label=f"{name} target")
        ax_q.plot(tt, np.rad2deg(res["q"]), color=color, lw=2, label=f"{name}: sim hip angle")
    ax_q.set_xlim(-1.0, WALK_TIME_S)
    ax_q.set_xlabel("Time since gait onset (s)")
    ax_q.set_ylabel("Hip angle (°)")
    ax_q.set_title("Hip input (dotted) and tracked sim hip angle (solid)", color=ink, loc="left")
    ax_q.grid(True)
    ax_q.legend(frameon=False, ncol=4, loc="upper right", fontsize=9)

    fig.suptitle(f"Bigfoot sim: commanded sine vs. {test} motor-log replay  "
                 f"(Kp {KP}, Kd {KD}, foot {FOOT_X:+.3f}/{FOOT_Y:+.3f} m)", color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", default="Test10", help="Log name, e.g. Test10 -> Test10timeseries.csv")
    p.add_argument("--amp-deg", type=float, default=SESSION_CMD_AMP_DEG, help="Commanded leg amp for the sine trial")
    p.add_argument("--freq-hz", type=float, default=None, help="Sine frequency (default: measured from log)")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    log = load_log(TS_DIR / f"{args.test}timeseries.csv")
    freq = args.freq_hz or log["freq_hz"]
    amp_rad = float(np.deg2rad(args.amp_deg))
    omega = 2.0 * np.pi * freq
    print(f"{args.test}: onset {log['t_onset_s']:.2f} s, rest {np.rad2deg(log['rest_rad']):.2f} deg, "
          f"freq {log['freq_hz']:.4f} Hz, realized amp {log['realized_amp_rad']:.4f} rad "
          f"({np.rad2deg(log['realized_amp_rad']):.2f} deg), center {np.rad2deg(log['center_rad']):+.2f} deg")
    print(f"sine trial: leg_amp_rad {amp_rad:.4f} ({args.amp_deg:g} deg), freq {freq:.4f} Hz")

    ctx, spawn = make_ctx()
    sine = run_trial(ctx, spawn, lambda t: sweep.calculate_sine_reference(
        t, omega, amp_rad, START_AMP_MULT, START_FREQ_MULT))
    replay = run_trial(ctx, spawn, log_reference(log))
    take = args.test.lower()
    mocap = load_mocap(take)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    png = args.out_dir / f"{take}_sine_vs_log.png"
    plot(log, sine, replay, mocap, amp_rad, args.test, png)

    summary = {
        "test": args.test,
        "log": {k: v for k, v in log.items() if k not in ("t", "q")},
        "sine_input": {"leg_amp_rad": amp_rad, "freq_hz": freq,
                       "start_amp_mult": START_AMP_MULT, "start_freq_mult": START_FREQ_MULT},
    }
    for name, res in (("sim_sine", sine), ("sim_log", replay)):
        summary[name] = {k: res[k] for k in ("fell", "time_to_fall_s", "walk_time_s", "velocity_mps",
                                              "lateral_mps", "sim_realized_amp_deg")}
        print(f"{name:9s} fell={res['fell']} v_fwd={res['velocity_mps']:.3f} m/s "
              f"lat={res['lateral_mps']:+.3f} m/s realized amp={res['sim_realized_amp_deg']:.1f} deg")
        with (args.out_dir / f"{take}_{name}_com.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "hip_ref_rad", "hip_rad", "tau_Nm", "com_x", "com_y", "com_z", "com_fwd", "com_lat"])
            for i in range(0, len(res["t"]), 10):
                w.writerow([f"{res['t'][i]:.4f}", f"{res['q_ref'][i]:.5f}", f"{res['q'][i]:.5f}",
                            f"{res['tau'][i]:.4f}", *(f"{c:.5f}" for c in res["com"][i]),
                            f"{res['com_fwd'][i]:.5f}", f"{res['com_lat'][i]:.5f}"])
    (args.out_dir / f"{take}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("wrote", png)


if __name__ == "__main__":
    main()
