#!/usr/bin/env python3
"""Startup transient: hardware vs. sim (MIT drive, Kp 28 / Kd 5) from gait onset to WINDOW_S.

The full run is kept (no warm start); only the first WINDOW_S after gait onset is scored,
since the startup decides whether the robot walks at all.

Hardware, per take, on the sim clock (onset at T_WAIT):
  hip angle and torque   motor log (true torque = logged / 1.592, mit_hip_test.hardware_series)
  hip, legs              mocap hip angle (the legs' relative angle; motor sign, from its
                         pre-onset value). The motor angle runs ~10 deg ahead of it during
                         the startup (compliance between motor and legs); the sim hip is rigid.
  roll, pitch, yaw       mocap (attitude.py definitions; yaw relative to onset)
  foot lift              mocap foot height minus its median in the second before onset
                         (L = stator foot, R = rotor foot)
The mocap is aligned to the motor log by cross-correlating its hip angle with -motor angle.
Sim: hw_calibrated_model + MIT drive, commanded sine (mit_hip_test.commanded); the same
quantities, foot lift from each foot geom's height.

Errors are RMS over 0..WINDOW_S per take (up to a fall), against that take's own hardware.

    python transient_compare.py -> data/transient/{sweep.csv, transient_<session>.png, sweep.png}
"""

from __future__ import annotations

import csv
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import mujoco
import numpy as np

import gait_compare as gc
import hw_calibrated_model as cal
import mit_hip_test as mt
import replay_hw_timeseries as rh
import test_sim_sweep as sweep

WINDOW_S = 1.5
GRID = np.round(np.arange(-0.3, WINDOW_S + 1e-9, 0.01), 3)  # time from onset
SIGNALS = ("hip", "hip_legs", "tau", "roll", "pitch", "yaw", "lift_stator", "lift_rotor")
UNITS = {"hip": "deg", "hip_legs": "deg", "tau": "N m", "roll": "deg", "pitch": "deg", "yaw": "deg",
         "lift_stator": "mm", "lift_rotor": "mm"}
MUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CONTACTS = {"condim3": (3, 0.005), "condim4 t0.02": (4, 0.02), "condim4 t0.08": (4, 0.08)}
HIP_FLS = (0.1, 1.0, 2.5)
STOPS = (None, -30.0)
OUT_DIR = Path("data/transient")


@lru_cache(maxsize=None)
def mocap_lag(session: str, take: str) -> float:
    """mocap t = sim-clock t + lag, by cross-correlating mocap hip angle with -motor angle."""
    rows = list(csv.DictReader((gc.RESULTS / session / "trajectories" / f"{take}.csv").open()))
    tm = np.array([float(r["t_s"]) for r in rows])
    hm = np.array([float(r["hip_angle_deg"]) if r["hip_angle_deg"] else np.nan for r in rows])
    ok = np.isfinite(hm)
    hw = mt.hardware_series(session, take)
    ql = -np.degrees(hw["q"])
    best = (-2.0, 0.0)
    for lag in np.arange(-40.0, 90.0, 0.01):
        hi = np.interp(hw["t"] + lag, tm[ok], hm[ok], left=np.nan, right=np.nan)
        m = np.isfinite(hi)
        if m.sum() > 500:
            c = np.corrcoef(hi[m], ql[m])[0, 1]
            if c > best[0]:
                best = (c, lag)
    return float(best[1])


@lru_cache(maxsize=None)
def hardware_transient(session: str, take: str) -> dict:
    hw = mt.hardware_series(session, take)
    t_rel = hw["t"] - rh.T_WAIT
    out = {"hip": np.interp(GRID, t_rel, np.degrees(hw["q"])),
           "tau": np.interp(GRID, t_rel, hw["tau"])}
    rows = list(csv.DictReader((gc.RESULTS / session / "trajectories" / f"{take}.csv").open()))
    lag = mocap_lag(session, take)
    t = np.array([float(r["t_s"]) for r in rows]) - lag - rh.T_WAIT  # time from onset
    num = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])  # noqa: E731
    pre = (t > -1.0) & (t < 0.0)
    yaw = num("yaw_deg")
    yaw0 = np.nanmedian(yaw[(t > -0.3) & (t < 0.0)])
    hip_m = num("hip_angle_deg")
    series = {"hip_legs": -(hip_m - np.nanmedian(hip_m[pre])), "roll": num("roll_deg"), "pitch": num("pitch_deg"), "yaw": yaw - yaw0,
              "lift_stator": 1e3 * (num("Lfoot_z") - np.nanmedian(num("Lfoot_z")[pre])),
              "lift_rotor": 1e3 * (num("Rfoot_z") - np.nanmedian(num("Rfoot_z")[pre]))}
    for k, v in series.items():
        ok = np.isfinite(v)
        gi = np.interp(GRID, t[ok], v[ok], left=np.nan, right=np.nan)
        # leave gaps (dropped frames) as NaN rather than interpolating across them
        dt_near = np.min(np.abs(t[ok][None, :] - GRID[:, None]), axis=1)
        gi[dt_near > 0.05] = np.nan
        out[k] = gi
    return out


def simulate(session: str, take: str, ctx, spawn) -> dict:
    m = ctx.model
    gid = {h: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, cal.FOOT_GEOMS[h][1]) for h in ("stator", "rotor")}
    feet = {h: [] for h in gid}

    def on_step(_m, d):
        for h, g in gid.items():
            feet[h].append(d.geom_xpos[g][2])

    res = rh.run_trial(ctx, spawn, mt.commanded(gc._LOGS[session, take], session), on_step)
    t_rel = res["t"] - rh.T_WAIT
    ang = gc.sim_angles(res, gc.AXLE_SIGN)
    i0 = int(np.searchsorted(res["t"], rh.T_WAIT))
    pre = (t_rel > -1.0) & (t_rel < 0.0)
    sig = {"hip": np.degrees(res["q"]), "hip_legs": np.degrees(res["q"]), "tau": res["tau"], "roll": ang["roll"], "pitch": ang["pitch"],
           "yaw": ang["yaw"] - ang["yaw"][i0]}
    for h in gid:
        z = np.array(feet[h])
        sig[f"lift_{h}"] = 1e3 * (z - np.median(z[pre]))
    end = t_rel[-1]
    out = {k: np.where(GRID <= end, np.interp(GRID, t_rel, v), np.nan) for k, v in sig.items()}
    out["fell_at"] = float(res["time_to_fall_s"]) if res["fell"] else float("nan")
    return out


def errors(sim: dict, hw: dict) -> dict:
    win = GRID >= 0.0
    e = {}
    for k in SIGNALS:
        d = (sim[k] - hw[k])[win]
        e[f"{k}_rms"] = float(np.sqrt(np.nanmean(d ** 2))) if np.isfinite(d).any() else float("nan")
    h, s = hw["hip"][win], sim["hip"][win]
    early = GRID[win] < 0.8
    e["hip_peak"] = float(np.nanmax(s[early]))
    e["hip_peak_t"] = float(GRID[win][early][np.nanargmax(s[early])])
    late = (GRID[win] > 0.5) & (GRID[win] < 1.4)
    e["hip_min"] = float(np.nanmin(s[late])) if np.isfinite(s[late]).any() else float("nan")
    e["fell_in_window"] = bool(np.isfinite(sim["fell_at"]) and sim["fell_at"] <= WINDOW_S)
    e["fell_at"] = sim["fell_at"]
    return e


def condition_name(c: dict) -> str:
    return (f"mu {c['mu']:g}, {c['contact']}, hip fl {c['hip_fl']:g}, "
            + ("free" if c["stop"] is None else f"stop {c['stop']:g}"))


def ctx_for(c: dict, session: str):
    condim, tors = CONTACTS[c["contact"]]
    mt.configure_drive("mit")
    hip_range = None if c["stop"] is None else (c["stop"], 120.0)
    return cal.make_ctx(cal.load_calibration()["sessions"][session]["com_fwd"], hip_range,
                        mu=c["mu"], condim=condim, tors=tors, roll=1e-4, hip_fl=c["hip_fl"])


def run(c: dict, keep: bool = False) -> list[dict]:
    rh.WALK_TIME_S = WINDOW_S + 0.3
    gc._init()
    rows, traces = [], {}
    for se in mt.SESSION_AMP_DEG:
        ctx, spawn = ctx_for(c, se)
        for s, tk, _ in gc.RUNS:
            if s != se:
                continue
            sim = simulate(s, tk, ctx, spawn)
            rows.append({**c, "stop": c["stop"] if c["stop"] is not None else float("nan"),
                         "session": s, "take": tk, **errors(sim, hardware_transient(s, tk))})
            if keep:
                traces[s, tk] = sim
    return (rows, traces) if keep else rows


def hw_peak_stats() -> dict:
    out = {}
    for se in mt.SESSION_AMP_DEG:
        hs = [hardware_transient(s, t) for s, t, _ in gc.RUNS if s == se]
        win = GRID >= 0
        early = GRID[win] < 0.8
        late = (GRID[win] > 0.5) & (GRID[win] < 1.4)
        out[se] = {"hip_peak": np.mean([np.nanmax(h["hip"][win][early]) for h in hs]),
                   "hip_peak_t": np.mean([GRID[win][early][np.nanargmax(h["hip"][win][early])] for h in hs]),
                   "hip_min": np.mean([np.nanmin(h["hip"][win][late]) for h in hs]),
                   "lift_stator": np.nanmean([np.nanmax(h["lift_stator"][win]) for h in hs]),
                   "lift_rotor": np.nanmean([np.nanmax(h["lift_rotor"][win]) for h in hs])}
    return out


def plot_traces(session: str, sims: dict, title: str) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    mt.style(plt)
    takes = [t for s, t, _ in gc.RUNS if s == session]
    fig, axes = plt.subplots(len(SIGNALS), 1, figsize=(12, 15), sharex=True)
    colors = ("#eb6834", "#1baf7a", "#2a78d6", "#e87ba4")
    ref = mt.commanded(gc._LOGS[session, takes[0]], session)
    for ax in axes[:2]:
        ax.plot(GRID, [np.degrees(ref(t + rh.T_WAIT)[0]) for t in GRID], ":", color="#8a8984", label="Command")
    for ax, k in zip(axes, SIGNALS):
        hw = np.array([hardware_transient(session, t)[k] for t in takes])
        mu, sd = np.nanmean(hw, axis=0), np.nanstd(hw, axis=0)
        ax.fill_between(GRID, mu - sd, mu + sd, color="#0b0b0b", alpha=0.12, lw=0)
        ax.plot(GRID, mu, color="#0b0b0b", lw=2.2, label=f"Hardware (mean ± sd, {len(takes)} takes)")
        for (name, traces), col in zip(sims.items(), colors):
            arr = np.array([traces[session, t][k] for t in takes])
            ax.plot(GRID, np.nanmean(arr, axis=0), color=col, lw=1.8, label=name)
        ax.set_ylabel(f"{k.replace('_', ' ')} ({UNITS[k]})")
        ax.grid(True)
        ax.axvline(0, color="#52514e", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Time since gait onset (s)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"transient_{session}.png", dpi=120, facecolor="#fcfcfb")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gc._init()
    conds = [dict(mu=mu, contact=ct, hip_fl=fl, stop=st)
             for mu, ct, fl, st in itertools.product(MUS, CONTACTS, HIP_FLS, STOPS)]
    with ProcessPoolExecutor(18) as pool:
        rows = [r for rs in pool.map(run, conds) for r in rs]
    with (OUT_DIR / "sweep.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    def agg(c):
        r = [x for x in rows if all(
            (x[k] == c[k]) or (k == "stop" and c[k] is None and np.isnan(x[k])) for k in ("mu", "contact", "hip_fl", "stop"))]
        a = {k: float(np.nanmean([x[k] for x in r])) for k in
             ("hip_rms", "hip_legs_rms", "tau_rms", "roll_rms", "pitch_rms", "yaw_rms", "lift_stator_rms", "lift_rotor_rms",
              "hip_peak", "hip_peak_t", "hip_min")}
        a["fell_in_window"] = int(sum(x["fell_in_window"] for x in r))
        a["score"] = a["hip_legs_rms"] + 0.5 * (a["roll_rms"] + a["pitch_rms"])  # rigid sim hip vs the legs
        return a

    ranked = sorted(((c, agg(c)) for c in conds), key=lambda ca: ca[1]["score"])
    hwp = hw_peak_stats()
    for se, h in hwp.items():
        print(f"HARDWARE {se}: startup peak {h['hip_peak']:.1f} deg at {h['hip_peak_t']:.2f} s, return min "
              f"{h['hip_min']:.1f}, foot lift stator {h['lift_stator']:.0f} mm rotor {h['lift_rotor']:.0f} mm")
    print("best 12 by transient score (legs hip RMS + 0.5 (roll RMS + pitch RMS)), all 19 takes:")
    for c, a in ranked[:12]:
        print(f"  {condition_name(c):45s} score {a['score']:5.1f} | hip motor {a['hip_rms']:4.1f} legs {a['hip_legs_rms']:4.1f} tau {a['tau_rms']:4.1f} "
              f"roll {a['roll_rms']:4.1f} pitch {a['pitch_rms']:4.1f} yaw {a['yaw_rms']:4.1f} lift {a['lift_stator_rms']:3.0f}/"
              f"{a['lift_rotor_rms']:3.0f}mm | peak {a['hip_peak']:4.1f}@{a['hip_peak_t']:.2f}s min {a['hip_min']:5.1f} "
              f"| fell<{WINDOW_S}s {a['fell_in_window']}")
    print("worst 3:")
    for c, a in ranked[-3:]:
        print(f"  {condition_name(c):45s} score {a['score']:5.1f} | hip {a['hip_rms']:4.1f} peak {a['hip_peak']:4.1f}")

    picks = {"Best match: " + condition_name(ranked[0][0]): ranked[0][0],
             "μ 0.5 (overshoot)": dict(mu=0.5, contact="condim3", hip_fl=0.1, stop=-30.0),
             "μ 1.0 (stall)": dict(mu=1.0, contact="condim3", hip_fl=0.1, stop=-30.0)}
    traces = {}
    with ProcessPoolExecutor(len(picks)) as pool:
        for name, (_, tr) in zip(picks, pool.map(run, picks.values(), [True] * len(picks))):
            traces[name] = tr
    for se in mt.SESSION_AMP_DEG:
        plot_traces(se, traces, f"{se}: startup transient, hardware vs. sim (MIT Kp {mt.KP:g} Kd {mt.KD:g}, "
                                f"calibrated model)")
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
