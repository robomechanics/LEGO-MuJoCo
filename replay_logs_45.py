#!/usr/bin/env python3
"""Replay every logged 45 deg take's motor log in the sim and compare with that take's mocap.

Sim settings = test_sim_closedloop.py now (set on replay_hw_timeseries, whose own defaults are
older): Kp 29.2 / Kd 5, no command delay, hip torque -> dcmotor voltage (sweep.hip_ctrl, 32 N m
cap in robot.xml), floor mu 1.5, condim 4, torsion 0.02, foot offsets 0.004/-0.023.

Input per take: the logged hip position (rest removed, onset at T_WAIT) as the PD target, its
derivative as the velocity target (replay_hw_timeseries.log_reference). Also one run with the
hardware script's commanded sine (mit_hip_test.hw_reference, held for 10 ms), the same for all.

Forward = away from the Pi housing in both (the hardware's walking direction; the replay's
heading_axes). Bigfoot/robot.xml is the mirror image of the robot, so the sim's lateral is negated.

    python replay_logs_45.py -> data/hw_replay_45/{replay_45.png, summary.csv}
"""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import numpy as np

import friction_sweep as fsw
import gait_compare as gc
import mit_hip_test as mt
import replay_hw_timeseries as rh
import test_sim_sweep as sweep

KP, KD, CMD_PERIOD, LEG_AMP_DEG = 29.2, 5.0, 0.010, 45.0
FLOOR_MU, CONTACT_CONDIM, TORSIONAL_FRICTION = 1.5, 4, 0.02
FOOT_X, FOOT_Y = 0.004, -0.023
WALK_S = 20.0
TAKES = [tk for se, tk, _ in gc.RUNS if se == "45amp"]
OUT_DIR = Path("data/hw_replay_45")


def setup():
    rh.ACTUATOR, rh.KP, rh.KD, rh.CMD_DELAY_STEPS = "dcmotor", KP, KD, 0
    rh.FOOT_X, rh.FOOT_Y, rh.WALK_TIME_S = FOOT_X, FOOT_Y, WALK_S
    sweep.T_WAIT = rh.T_WAIT
    return rh.make_ctx(lambda m: fsw.apply_friction(m, mu=FLOOR_MU, condim=CONTACT_CONDIM,
                                                     tors=TORSIONAL_FRICTION, roll=1e-4, hip_fl=0.1))


def summarize(res) -> dict:
    i0 = int(np.searchsorted(res["t"], rh.T_WAIT))
    return {"t": res["t"][i0:] - rh.T_WAIT, "fwd": res["com_fwd"][i0:], "lat": -res["com_lat"][i0:],
            "q": np.degrees(res["q"][i0:]), "q_ref": np.degrees(res["q_ref"][i0:]),
            "fell": bool(res["fell"]), "v": float(res["velocity_mps"]), "v_lat": -float(res["lateral_mps"])}


def run(job: str) -> tuple[str, dict]:
    ctx, spawn = setup()
    if job == "sine":
        amp = np.radians(LEG_AMP_DEG)
        ref = lambda t: mt.hw_reference(np.floor(t / CMD_PERIOD + 1e-9) * CMD_PERIOD, amp, rh.T_WAIT)  # noqa: E731
    else:
        ref = rh.log_reference(rh.load_log(rh.TS_DIR / f"{job.capitalize()}timeseries.csv"))
    return job, summarize(rh.run_trial(ctx, spawn, ref))


def main() -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    with ProcessPoolExecutor() as ex:
        sim = dict(ex.map(run, TAKES + ["sine"]))
    hw = {tk: rh.load_mocap(tk) for tk in TAKES}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for tk in TAKES:
        s, h = sim[tk], hw[tk]
        hv = h["fwd"][-1] / h["t"][-1] if h else float("nan")
        hl = h["lat"][-1] / h["t"][-1] if h else float("nan")
        rows.append({"take": tk, "hw_v": hv, "hw_v_lat": hl, "sim_v": s["v"], "sim_v_lat": s["v_lat"],
                     "sim_fell": s["fell"], "ratio": s["v"] / hv})
    with (OUT_DIR / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"{'take':7s} {'hw v':>7s} {'sim v':>7s} {'x':>5s} {'hw lat':>7s} {'sim lat':>7s} fell")
    for r in rows:
        print(f"{r['take']:7s} {r['hw_v']:+7.3f} {r['sim_v']:+7.3f} {r['ratio']:5.1f} "
              f"{r['hw_v_lat']:+7.3f} {r['sim_v_lat']:+7.3f} {r['sim_fell']}")
    print(f"sine input: v {sim['sine']['v']:+.3f} lat {sim['sine']['v_lat']:+.3f} fell {sim['sine']['fell']}")

    ink, muted, surf, hw_col, sim_col, sine_col = "#0b0b0b", "#52514e", "#fcfcfb", "#8a8984", "#eb6834", "#2a78d6"
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    fig = plt.figure(figsize=(15, 9))
    g = fig.add_gridspec(2, 2, height_ratios=(1.3, 1))
    ax_xy, ax_t, ax_q = fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1]), fig.add_subplot(g[1, :])
    for k, tk in enumerate(TAKES):
        h, s = hw[tk], sim[tk]
        lab = (lambda x: x if k == 0 else None)
        if h:
            ax_xy.plot(h["fwd"], h["lat"], color=hw_col, lw=1.2, label=lab(f"Hardware mocap, {len(TAKES)} takes"))
            ax_t.plot(h["t"], h["fwd"], color=hw_col, lw=1.2, label=lab("Hardware mocap"))
        ax_xy.plot(s["fwd"], s["lat"], color=sim_col, lw=1.4, alpha=0.85, label=lab("Sim, each take's motor log (mirrored)"))
        ax_xy.plot(s["fwd"][-1], s["lat"][-1], "X" if s["fell"] else "o", color=sim_col, ms=7, mec=surf)
        ax_t.plot(s["t"], s["fwd"], color=sim_col, lw=1.4, alpha=0.85, label=lab("Sim, motor log"))
    sn = sim["sine"]
    ax_xy.plot(sn["fwd"], sn["lat"], color=sine_col, lw=2, label="Sim, commanded sine (mirrored)")
    ax_t.plot(sn["t"], sn["fwd"], color=sine_col, lw=2, label="Sim, commanded sine")
    ax_xy.plot(0, 0, "s", color=ink, ms=7)
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set(xlabel="Forward from onset (m)", ylabel="Left (m)")
    ax_xy.set_title("COM path from gait onset (● end, ✕ fell)", loc="left", color=ink)
    ax_xy.legend(frameon=False, fontsize=9)
    ax_t.set(xlabel="Time from onset (s)", ylabel="Forward (m)")
    ax_t.set_title("Forward progress", loc="left", color=ink)
    for ax in (ax_xy, ax_t):
        ax.grid(True)

    tk = TAKES[1]
    ax_q.plot(sim[tk]["t"], sim[tk]["q_ref"], color=muted, lw=1.2, ls=":", label=f"{tk} logged hip (target)")
    ax_q.plot(sim[tk]["t"], sim[tk]["q"], color=sim_col, lw=1.8, label=f"sim hip, {tk} log input")
    ax_q.plot(sn["t"], sn["q"], color=sine_col, lw=1.4, alpha=0.8, label="sim hip, sine input")
    ax_q.set_xlim(-0.5, 8)
    ax_q.set(xlabel="Time from onset (s)", ylabel="Hip angle (°)")
    ax_q.set_title("Hip tracking (first 8 s)", loc="left", color=ink)
    ax_q.grid(True)
    ax_q.legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle(f"45° motor-log replay vs. mocap (Kp {KP:g}, Kd {KD:g}, μ {FLOOR_MU:g}, condim {CONTACT_CONDIM}, "
                 f"torsion {TORSIONAL_FRICTION:g}, 32 N m cap)", x=0.01, ha="left", color=ink)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "replay_45.png", dpi=140, facecolor=surf)
    print("wrote", OUT_DIR / "replay_45.png")


if __name__ == "__main__":
    main()
