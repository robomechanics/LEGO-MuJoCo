#!/usr/bin/env python3
"""Fixed-leg swing test (FixedLegSweep, 2026-11-18): stator half clamped with the motor raised,
rotor leg swinging freely in the air. Hardware (motor log + mocap) vs. a rigid sim of the rig.

Takes (mocap <-> log; confirmed by cross-correlation, r 0.95-0.996):
  11-18-26Test_001  30degmotorwave_log.csv        30 deg  (log has a -671 deg glitch and a 2.6 s gap)
  11-18-26Test_002  35motorwave_log.csv           35 deg
  11-18-26Test_003  0.425.30degmotorwave_log.csv  30 deg, 0.425 Hz

Hardware angles, both from the rest pose before onset:
  encoder  motor log position (motor side)
  leg      mocap: rotation of the rotor-leg marker set (BigfootRFoot) relative to the stator-leg
           set (BigfootLFoot), Kabsch per frame, signed about the fitted hinge axis; time- and
           sign-aligned to the encoder by cross-correlation (the clocks are not synced)
Torque: logged / 1.592 (true output torque, as for the walking logs).

Hardware command (no startup multipliers in these runs): leg_amp * sin(2 pi f (t - onset)), with
its derivative as velocity feedforward; f from a sine fit to the encoder. Only the usable part of
each log is analysed: from onset to its first dropout or torque flatline (30deg log: 2.6 s dropout
at 10.8 s; the others: a 1 s gap at 19.0 s).

Sim rig: Bigfoot/robot.xml without its freejoint, the stator ("motor" body) welded in the air,
tilted so the hinge is horizontal and the rotor half's COM hangs straight below it at q = 0 (the
logs show ~0 torque at rest, so the rest pose is the hanging pose). Foot offsets as in
test_sim_closedloop. Hip: the same plain sine, held 10 ms, MIT PD
Kp 29.2 / Kd 5 -> torque -> dcmotor voltage (sweep.hip_ctrl; 32 N m cap in robot.xml). The sim
is rigid: its hip angle is both its "encoder" and its "leg".

    python fixed_leg_compare.py -> data/fixed_leg/{fixed_leg_<take>.png, summary.csv}
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import mujoco
import numpy as np

import mit_hip_test as mt
import test_sim_sweep as sweep

DATA = Path("../BigFoot-ICRA2027sub-analysis/FixedLegSweep")
# mocap, motor log, commanded amplitude (deg), startup boost (none in these runs: plain sine from
# onset; the steady phase and first peak, a quarter period after onset, agree)
TAKES = (
    ("11-18-26Test_001", "30degmotorwave_log.csv", 30.0, False),
    ("11-18-26Test_002", "35motorwave_log.csv", 35.0, False),
    ("11-18-26Test_003", "0.425.30degmotorwave_log.csv", 30.0, False),
)
FLAT_S = 0.15  # torque repeating the same value this long = logging stalled; cut there
KP, KD, CMD_PERIOD = 29.2, 5.0, 0.010
FOOT_X, FOOT_Y = 0.004, -0.023
LOGGED_TORQUE_SCALE = mt.LOGGED_TORQUE_SCALE
ROBOT_XML = Path("Bigfoot/robot.xml")
OUT_DIR = Path("data/fixed_leg")
PRE_S = 1.0  # sim hold before onset


# ── hardware ───────────────────────────────────────────────────────────────────
def load_log(name: str) -> dict:
    r = np.genfromtxt(DATA / name, delimiter=",", names=True)
    q = np.degrees(r["position_rad"])
    ok = np.abs(q) < 200  # drop encoder glitches (30deg log: one -671 deg sample)
    t, q, tau = r["time_s"][ok], q[ok], r["torque_Nm"][ok] / LOGGED_TORQUE_SCALE
    rest = float(np.median(q[(t > 1.0) & (t < 3.5)]))
    i = int(np.where((np.abs(q - rest) > 3.0) & (t > 1.0))[0][0])
    while i > 1 and (q[i - 1] - q[i - 2]) * np.sign(q[i] - rest) > 0.05:  # back to the first moving sample
        i -= 1
    t_on = float(t[i])
    # usable until the first dropout (time gap) or torque flatline after onset
    stops = [float(t[k]) for k in np.where(np.diff(t) > 0.05)[0] if k > i]
    raw = r["torque_Nm"][ok]
    k = i
    while k < len(t) - 1:
        j = k
        while j + 1 < len(t) and raw[j + 1] == raw[k]:
            j += 1
        if t[j] - t[k] >= FLAT_S:
            stops.append(float(t[k]))
            break
        k = j + 1
    t_stop = min(stops) if stops else float(t[-1])
    return {"t": t, "enc": q - rest, "tau": tau, "rest": rest, "t_on": t_on, "t_stop": t_stop}


def fit_sine(t, x, f_lo=0.15, f_hi=0.8):
    """Best single sine + offset: (freq Hz, amplitude, phase rad, offset, R2)."""
    best = None
    for f in np.arange(f_lo, f_hi, 0.0005):
        A = np.c_[np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones(len(t))]
        c, *_ = np.linalg.lstsq(A, x, rcond=None)
        r = float(np.sum((A @ c - x) ** 2))
        if best is None or r < best[0]:
            best = (r, f, c)
    r, f, c = best
    return f, float(np.hypot(c[0], c[1])), float(np.arctan2(c[1], c[0])), float(c[2]), 1 - r / float(np.sum((x - x.mean()) ** 2))


def fit_at(t, x, f):
    """Amplitude and phase of the component at a known frequency."""
    A = np.c_[np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones(len(t))]
    c, *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(np.hypot(c[0], c[1])), float(np.arctan2(c[1], c[0]))


def load_mocap(take: str) -> tuple[np.ndarray, dict]:
    rows = list(csv.reader((DATA / f"{take}.csv").open()))
    hi = next(i for i, r in enumerate(rows) if r and r[0] == "Frame")
    names = next(r for r in rows[:hi] if len(r) > 1 and r[1] == "Name")
    data = [r for r in rows[hi + 1:] if len(r) > 1 and r[1]]
    t = np.array([float(r[1]) for r in data])
    sets = {}
    for s in ("LFoot", "RFoot"):
        cols = [names.index(f"Bigfoot{s}:Marker 00{k}") for k in (1, 2, 3)]
        sets[s] = np.stack([np.array([[float(r[j]) if j < len(r) and r[j] else np.nan for j in (c, c + 1, c + 2)]
                                      for r in data]) for c in cols], axis=1)  # (N, 3 markers, xyz)
    return t, sets


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    ac, bc = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ac).T @ (B - bc))
    return (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T


def leg_angle(t, sets, t_rest_end) -> dict:
    """Rotor set relative to stator set, from their mean rest pose (frames before t_rest_end)."""
    PL, PR = sets["LFoot"], sets["RFoot"]
    ok = np.isfinite(PL[:, :, 0]).all(1) & np.isfinite(PR[:, :, 0]).all(1)
    rest = ok & (t < t_rest_end)
    rL, rR = PL[rest].mean(0), PR[rest].mean(0)
    ang, ax, stator = (np.full(len(t), np.nan) for _ in range(3))
    ax = np.full((len(t), 3), np.nan)
    for i in np.where(ok)[0]:
        RL, RR = kabsch(rL, PL[i]), kabsch(rR, PR[i])
        R = RL.T @ RR
        ang[i] = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        ax[i] = w / max(np.linalg.norm(w), 1e-12)
        stator[i] = np.degrees(np.arccos(np.clip((np.trace(RL) - 1) / 2, -1, 1)))
    big = ang > np.radians(8)
    a0 = np.nanmedian(ax[big], 0)
    a0 /= np.linalg.norm(a0)
    spread = float(np.nanmedian(np.degrees(np.arccos(np.clip(np.abs(ax[big] @ a0), 0, 1)))))
    # stator set's own rotation about the hinge axis (world; the stator barely moves, so L's rest frame ~ world)
    st_signed = np.full(len(t), np.nan)
    for i in np.where(ok)[0]:
        RL = kabsch(rL, PL[i])
        w = np.array([RL[2, 1] - RL[1, 2], RL[0, 2] - RL[2, 0], RL[1, 0] - RL[0, 1]]) / 2  # sin(angle) * axis
        st_signed[i] = np.degrees(np.arcsin(np.clip(w @ a0, -1, 1)))
    return {"leg": np.degrees(ang) * np.sign(ax @ a0), "stator_rot": stator, "stator_hinge": st_signed, "axis_spread": spread,
            "rest_frames": int(rest.sum()), "visible": float(ok.mean())}


def align(t_m, x_m, t_l, x_l, t_rest_end_l):
    """Mocap clock offset and sign that best match x_m to the log signal x_l."""
    ok = np.isfinite(x_m)
    best = (-2.0, 0.0, 1.0)
    for sg in (1.0, -1.0):
        for lag in np.arange(-15.0, 15.0, 0.01):
            y = np.interp(t_l + lag, t_m[ok], x_m[ok], left=np.nan, right=np.nan)
            k = np.isfinite(y) & (t_l > t_rest_end_l)
            if k.sum() > 300:
                c = np.corrcoef(sg * y[k], x_l[k])[0, 1]
                if c > best[0]:
                    best = (c, lag, sg)
    return best


def reference(t: float, amp_rad: float, t0: float, freq_hz: float, startup: bool) -> tuple[float, float]:
    """Hip command relative to rest: hw_reference (with the startup boost) or a plain sine from t0."""
    if startup:
        mt.HW_FREQ_HZ = freq_hz
        return mt.hw_reference(t, amp_rad, t0)
    if t <= t0:
        return 0.0, 0.0
    w = 2 * np.pi * freq_hz
    return float(amp_rad * np.sin(w * (t - t0))), float(amp_rad * w * np.cos(w * (t - t0)))


# ── sim rig ────────────────────────────────────────────────────────────────────
def rig_model() -> mujoco.MjModel:
    """robot.xml without its freejoint; the stator welded 2 m up, oriented so the hinge is horizontal
    and the rotor half's COM (after the foot offsets) hangs straight below it at q = 0."""
    xml = ROBOT_XML.read_text().replace('<freejoint name="motor_freejoint"/>', "")
    xml = re.sub(r'(<body name="motor" pos=")[^"]*(" quat=")[^"]*(")', r"\g<1>0 0 2.0\g<2>1 0 0 0\g<3>", xml)
    tmp = ROBOT_XML.parent / "_fixed_leg_rig.xml"  # beside robot.xml so meshdir resolves
    tmp.write_text(xml)
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    _apply_feet(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)  # identity orientation: world axes = stator body axes
    hip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, sweep.JOINT_NAME)
    a = d.xaxis[hip] / np.linalg.norm(d.xaxis[hip])
    v = d.xipos[int(m.jnt_bodyid[hip])] - d.xanchor[hip]
    v -= (v @ a) * a
    e1, e3 = a, -v / np.linalg.norm(v)
    R = np.vstack([e1, np.cross(e3, e1), e3])  # world <- body: maps e1 -> x, e3 -> z (COM direction -> down)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    m.body_quat[1] = quat
    mujoco.mj_forward(m, d)
    assert abs(d.xaxis[hip][2]) < 1e-6 and abs(d.qfrc_bias[m.jnt_dofadr[hip]]) < 1e-6, "rig not hanging"
    return m


def _apply_feet(m: mujoco.MjModel) -> None:
    geoms = {n: m.geom_pos[g].copy() for n in sweep.FOOT_GEOM_NAMES
             if (g := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)) != -1}
    bodies = {int(m.geom_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)]) for n in geoms}
    orig = {b: (m.body_ipos[b].copy(), m.body_inertia[b].copy(), m.body_iquat[b].copy()) for b in bodies}
    sweep.offset_feet(m, FOOT_X, FOOT_Y, original_geom_pos=geoms, original_body=orig)


def simulate(m: mujoco.MjModel, amp_deg: float, freq_hz: float, t_end: float, startup: bool) -> dict:
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, sweep.JOINT_NAME)
    qa, va = m.jnt_qposadr[hip], m.jnt_dofadr[hip]
    amp = np.radians(amp_deg)
    dt = m.opt.timestep
    n = int((PRE_S + t_end) / dt)
    out = {k: np.zeros(n) for k in ("t", "q", "q_cmd", "tau")}
    next_cmd, held = 0.0, (0.0, 0.0)
    for i in range(n):
        if d.time >= next_cmd:
            held = reference(d.time, amp, PRE_S, freq_hz, startup)
            next_cmd += CMD_PERIOD
        q, qd = d.qpos[qa], d.qvel[va]
        tau = KP * (held[0] - q) + KD * (held[1] - qd)
        d.ctrl[0] = sweep.hip_ctrl(m, tau, qd)
        mujoco.mj_step(m, d)
        out["t"][i], out["q"][i], out["q_cmd"][i] = d.time - PRE_S, np.degrees(d.qpos[qa]), np.degrees(held[0])
        out["tau"][i] = d.qfrc_actuator[va]
    return out


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rig = rig_model()
    ink, muted, surf = "#0b0b0b", "#52514e", "#fcfcfb"
    C = {"cmd": "#8a8984", "enc": "#2a78d6", "leg": "#0b0b0b", "sim": "#eb6834"}
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    rows = []
    for take, logname, amp, startup in TAKES:
        L = load_log(logname)
        tl = L["t"] - L["t_on"]  # time from onset
        steady = (tl > 1.5) & (L["t"] < L["t_stop"] - 0.05)
        f, *_ = fit_sine(tl[steady], L["enc"][steady])
        tm, sets = load_mocap(take)
        # mocap rest: first ~2 s with markers (the log's rest lasts ~4 s; clocks unsynced)
        first = tm[np.isfinite(sets["LFoot"][:, :, 0]).all(1) & np.isfinite(sets["RFoot"][:, :, 0]).all(1)]
        M = leg_angle(tm, sets, first[0] + 2.0)
        c, lag, sg = align(tm, M["leg"], L["t"], L["enc"], L["t_on"])
        leg = sg * np.interp(L["t"] + lag, tm, M["leg"], left=np.nan, right=np.nan)
        S = simulate(rig, amp, f, float(L["t_stop"] - L["t_on"]), startup)
        ss_sim = S["t"] > 1.5
        cmd = np.array([np.degrees(reference(x, np.radians(amp), 0.0, f, startup)[0]) for x in tl])

        def stat(t, x, mask):
            k = mask & np.isfinite(x)
            a, ph = fit_at(t[k], x[k], f)
            return a, ph, float(np.nanmax(x[k])), float(np.nanmin(x[k]))

        st = {"cmd": stat(tl, cmd, steady), "enc": stat(tl, L["enc"], steady), "leg": stat(tl, leg, steady),
              "sim": stat(S["t"], S["q"], ss_sim), "tau_hw": stat(tl, L["tau"], steady),
              "tau_sim": stat(S["t"], S["tau"], ss_sim)}
        lag_deg = {k: np.degrees((st["cmd"][1] - st[k][1] + np.pi) % (2 * np.pi) - np.pi) for k in ("enc", "leg", "sim")}
        dif = L["enc"] - leg
        k = steady & np.isfinite(dif)
        kc, b0 = np.linalg.lstsq(np.c_[L["tau"][k], np.ones(k.sum())], dif[k], rcond=None)[0]
        r2 = 1 - np.sum((kc * L["tau"][k] + b0 - dif[k]) ** 2) / np.sum((dif[k] - dif[k].mean()) ** 2)
        stl = sg * np.interp(L["t"] + lag, tm, M["stator_hinge"], left=np.nan, right=np.nan)
        k2 = steady & np.isfinite(stl)
        ks, bs = np.linalg.lstsq(np.c_[L["tau"][k2], np.ones(k2.sum())], stl[k2], rcond=None)[0]
        r2s = 1 - np.sum((ks * L["tau"][k2] + bs - stl[k2]) ** 2) / np.sum((stl[k2] - stl[k2].mean()) ** 2)
        start = {"enc": (float(np.max(L["enc"][(tl > 0) & (tl < 1.2)])), float(tl[(tl > 0) & (tl < 1.2)][np.argmax(L["enc"][(tl > 0) & (tl < 1.2)])])),
                 "sim": (float(np.max(S["q"][(S["t"] > 0) & (S["t"] < 1.2)])), float(S["t"][(S["t"] > 0) & (S["t"] < 1.2)][np.argmax(S["q"][(S["t"] > 0) & (S["t"] < 1.2)])])),
                 "cmd": (float(np.max(cmd[(tl > 0) & (tl < 1.2)])), float(tl[(tl > 0) & (tl < 1.2)][np.argmax(cmd[(tl > 0) & (tl < 1.2)])]))}
        rows.append({
            "take": take, "log": logname, "amp_cmd_deg": amp, "freq_hz": f, "steady_s": float(tl[steady][-1] - tl[steady][0]),
            "mocap_r": c, "mocap_visible": M["visible"], "hinge_axis_spread_deg": M["axis_spread"],
            "stator_rot_max_deg": float(np.nanmax(M["stator_rot"])),
            **{f"amp_{k}": st[k][0] for k in ("cmd", "enc", "leg", "sim")},
            **{f"lag_{k}_deg": lag_deg[k] for k in ("enc", "leg", "sim")},
            **{f"max_{k}": st[k][2] for k in ("enc", "leg", "sim")}, **{f"min_{k}": st[k][3] for k in ("enc", "leg", "sim")},
            "tau_amp_hw": st["tau_hw"][0], "tau_amp_sim": st["tau_sim"][0],
            "tau_max_hw": st["tau_hw"][2], "tau_min_hw": st["tau_hw"][3], "tau_max_sim": st["tau_sim"][2], "tau_min_sim": st["tau_sim"][3],
            "enc_minus_leg_deg_per_Nm": kc, "enc_minus_leg_r2": r2,
            "stator_hinge_deg_per_Nm": ks, "stator_hinge_r2": r2s, "stator_hinge_pp_deg": float(np.nanmax(stl[k2]) - np.nanmin(stl[k2])),
            "startup_peak_cmd": start["cmd"][0], "startup_peak_enc": start["enc"][0], "startup_peak_sim": start["sim"][0],
            "startup_t_cmd": start["cmd"][1], "startup_t_enc": start["enc"][1], "startup_t_sim": start["sim"][1],
        })

        fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": (1.3, 1, 1)})
        ax = axs[0]
        ax.plot(tl, cmd, color=C["cmd"], lw=1.2, ls=":", label=f"command ({'hw_reference' if startup else 'plain sine'})")
        ax.plot(tl, L["enc"], color=C["enc"], lw=1.6, label="hardware encoder (motor side)")
        ax.plot(tl, leg, color=C["leg"], lw=1.4, label="hardware leg (mocap, rotor vs stator set)")
        ax.plot(S["t"], S["q"], color=C["sim"], lw=1.8, label="sim (rigid)")
        ax.set_ylabel("Hip angle from rest (°)")
        ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
        ax.set_title(f"{take} ↔ {logname}: {amp:g}° at {f:.3f} Hz, stator clamped, rotor leg swinging in air",
                     loc="left", color=ink)
        ax = axs[1]
        ax.plot(tl, L["tau"], color=C["enc"], lw=1.4, label="hardware torque (logged ÷ 1.592)")
        ax.plot(S["t"], S["tau"], color=C["sim"], lw=1.4, label="sim torque")
        ax.set_ylabel("Hip torque (N m)")
        ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
        ax = axs[2]
        ax.plot(tl, dif, color=C["leg"], lw=1.2, label="encoder − leg (hardware)")
        ax.plot(tl, kc * L["tau"] + b0, color=C["enc"], lw=1.0, ls="--",
                label=f"{kc:.2f}°/N m × torque {b0:+.1f}° (R² {r2:.2f})")
        ax.set_ylabel("Encoder − leg (°)")
        ax.set_xlabel("Time from gait onset (s)")
        ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
        for ax in axs:
            ax.grid(True)
            ax.axvline(0, color=muted, lw=0.8, ls=":")
        axs[0].set_xlim(-1.0, float(L["t_stop"] - L["t_on"]))
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"fixed_leg_{take}.png", dpi=130, facecolor=surf)
        plt.close(fig)

    with (OUT_DIR / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    for r in rows:
        print(f"\n{r['take']} ({r['log']}): {r['amp_cmd_deg']:g} deg @ {r['freq_hz']:.3f} Hz, {r['steady_s']:.1f} s steady; "
              f"mocap r {r['mocap_r']:.3f}, visible {r['mocap_visible']:.0%}, stator set moves <= {r['stator_rot_max_deg']:.1f} deg")
        print(f"  steady amplitude (deg): cmd {r['amp_cmd']:.1f} | encoder {r['amp_enc']:.1f} | leg {r['amp_leg']:.1f} | sim {r['amp_sim']:.1f}")
        print(f"  lag behind cmd (deg):   encoder {r['lag_enc_deg']:.0f} | leg {r['lag_leg_deg']:.0f} | sim {r['lag_sim_deg']:.0f}")
        print(f"  range (deg): encoder [{r['min_enc']:+.1f},{r['max_enc']:+.1f}] leg [{r['min_leg']:+.1f},{r['max_leg']:+.1f}] "
              f"sim [{r['min_sim']:+.1f},{r['max_sim']:+.1f}]")
        print(f"  torque amp (N m): hw {r['tau_amp_hw']:.1f} [{r['tau_min_hw']:+.1f},{r['tau_max_hw']:+.1f}] | "
              f"sim {r['tau_amp_sim']:.1f} [{r['tau_min_sim']:+.1f},{r['tau_max_sim']:+.1f}]")
        print(f"  encoder - leg = {r['enc_minus_leg_deg_per_Nm']:.2f} deg/N m x torque (R2 {r['enc_minus_leg_r2']:.2f}); "
              f"stator set about the hinge: {r['stator_hinge_deg_per_Nm']:+.2f} deg/N m (R2 {r['stator_hinge_r2']:.2f}), "
              f"{r['stator_hinge_pp_deg']:.1f} deg peak-to-peak")
        print(f"  startup peak: cmd {r['startup_peak_cmd']:.1f}@{r['startup_t_cmd']:.2f}s enc {r['startup_peak_enc']:.1f}@{r['startup_t_enc']:.2f}s "
              f"sim {r['startup_peak_sim']:.1f}@{r['startup_t_sim']:.2f}s")
    print("\nwrote", OUT_DIR)


if __name__ == "__main__":
    main()
