#!/usr/bin/env python3
"""Open-loop torque replay: each logged 45 deg take's measured hip torque applied to the sim hip.

No controller after onset: from gait onset to the end of the log, the hip gets the motor's
measured torque (logged / 1.592 = true output torque, mit_hip_test.hardware_series), linearly
interpolated between the 100 Hz samples, through the dcmotor (sweep.hip_ctrl; robot.xml caps it
at 32 N m). Before onset the hip holds its rest angle with the hardware's hold gains (Kp 29.2 /
Kd 5), as the hardware does.

Same torque in -> does the sim body move like the robot? Compared per take: the sim hip angle
vs. the logged hip angle, and the sim COM vs. the take's mocap COM.

Other settings = test_sim_closedloop.py (via replay_logs_45.setup). Forward = away from the Pi
housing; the sim's lateral is negated (robot.xml is the robot's mirror image).

    python replay_torque_45.py -> data/hw_replay_45/{torque_replay_45.png, torque_summary.csv}
"""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import numpy as np

import gait_compare as gc
import mit_hip_test as mt
import replay_hw_timeseries as rh
from replay_logs_45 import OUT_DIR, TAKES, setup, summarize

SESSION = "45amp"
SHOW = "test10"


def run(take: str) -> tuple[str, dict]:
    gc._init()
    hw = mt.hardware_series(SESSION, take)
    t_end = float(hw["t"][-1])
    ctx, spawn = setup()
    rh.WALK_TIME_S = t_end - rh.T_WAIT  # stop when the log does

    def torque(t):
        return None if t < rh.T_WAIT else float(np.interp(t, hw["t"], hw["tau"]))

    res = rh.run_trial(ctx, spawn, lambda t: (0.0, 0.0), torque=torque)
    out = summarize(res)
    out["tau"] = res["tau"][int(np.searchsorted(res["t"], rh.T_WAIT)):]
    on = hw["t"] >= rh.T_WAIT
    out["hw_t"], out["hw_q"], out["hw_tau"] = hw["t"][on] - rh.T_WAIT, np.degrees(hw["q"][on]), hw["tau"][on]
    # hip swing per stride after the startup: half peak-to-peak, sim vs log
    ss_s, ss_h = out["t"] > 3.0, out["hw_t"] > 3.0
    out["amp_sim"] = 0.5 * np.ptp(out["q"][ss_s]) if ss_s.any() else float("nan")
    out["amp_hw"] = 0.5 * np.ptp(out["hw_q"][ss_h])
    return take, out


def main() -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    with ProcessPoolExecutor() as ex:
        sim = dict(ex.map(run, TAKES))
    hw = {tk: rh.load_mocap(tk) for tk in TAKES}

    rows = []
    for tk in TAKES:
        s, h = sim[tk], hw[tk]
        n = min(len(h["t"]) - 1, int(np.searchsorted(h["t"], s["t"][-1])))  # same duration as the sim
        rows.append({"take": tk, "walk_s": s["t"][-1], "hw_v": h["fwd"][n] / h["t"][n], "sim_v": s["fwd"][-1] / s["t"][-1],
                     "hw_v_lat": h["lat"][n] / h["t"][n], "sim_v_lat": s["lat"][-1] / s["t"][-1], "sim_fell": s["fell"],
                     "hip_range_hw": (s["hw_q"].min(), s["hw_q"].max()), "hip_range_sim": (s["q"].min(), s["q"].max())})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "torque_summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["take", "walk_s", "hw_v", "sim_v", "hw_v_lat", "sim_v_lat", "sim_fell",
                    "hw_hip_min", "hw_hip_max", "sim_hip_min", "sim_hip_max"])
        for r in rows:
            w.writerow([r["take"], f"{r['walk_s']:.2f}", f"{r['hw_v']:.4f}", f"{r['sim_v']:.4f}", f"{r['hw_v_lat']:.4f}",
                        f"{r['sim_v_lat']:.4f}", r["sim_fell"], *(f"{v:.1f}" for v in (*r["hip_range_hw"], *r["hip_range_sim"]))])
    print(f"{'take':7s} {'s':>5s} {'hw v':>7s} {'sim v':>7s} {'hw lat':>7s} {'sim lat':>7s} {'fell':5s} hip hw / sim (deg)")
    for r in rows:
        print(f"{r['take']:7s} {r['walk_s']:5.1f} {r['hw_v']:+7.3f} {r['sim_v']:+7.3f} {r['hw_v_lat']:+7.3f} {r['sim_v_lat']:+7.3f} "
              f"{str(r['sim_fell']):5s} [{r['hip_range_hw'][0]:+4.0f},{r['hip_range_hw'][1]:+4.0f}] / "
              f"[{r['hip_range_sim'][0]:+4.0f},{r['hip_range_sim'][1]:+4.0f}]")

    ink, muted, surf, hw_col, sim_col = "#0b0b0b", "#52514e", "#fcfcfb", "#8a8984", "#eb6834"
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    fig = plt.figure(figsize=(15, 11))
    g = fig.add_gridspec(3, 2, height_ratios=(1.3, 0.8, 0.8))
    ax_xy, ax_t = fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1])
    ax_q, ax_tau = fig.add_subplot(g[1, :]), fig.add_subplot(g[2, :])
    for k, tk in enumerate(TAKES):
        h, s = hw[tk], sim[tk]
        lab = (lambda x: x if k == 0 else None)
        ax_xy.plot(h["fwd"], h["lat"], color=hw_col, lw=1.2, label=lab(f"Hardware mocap, {len(TAKES)} takes"))
        ax_t.plot(h["t"], h["fwd"], color=hw_col, lw=1.2, label=lab("Hardware mocap"))
        ax_xy.plot(s["fwd"], s["lat"], color=sim_col, lw=1.4, alpha=0.85, label=lab("Sim, each take's logged torque (mirrored)"))
        ax_xy.plot(s["fwd"][-1], s["lat"][-1], "X" if s["fell"] else "o", color=sim_col, ms=7, mec=surf)
        ax_t.plot(s["t"], s["fwd"], color=sim_col, lw=1.4, alpha=0.85, label=lab("Sim, logged torque"))
    ax_xy.plot(0, 0, "s", color=ink, ms=7)
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set(xlabel="Forward from onset (m)", ylabel="Left (m)")
    ax_xy.set_title("COM path from gait onset (● end, ✕ fell)", loc="left", color=ink)
    ax_xy.legend(frameon=False, fontsize=9)
    ax_t.set(xlabel="Time from onset (s)", ylabel="Forward (m)")
    ax_t.set_title("Forward progress", loc="left", color=ink)
    ax_t.legend(frameon=False, fontsize=9)

    s = sim[SHOW]
    ax_q.plot(s["hw_t"], s["hw_q"], color=hw_col, lw=1.6, label=f"{SHOW} hardware hip (motor encoder)")
    ax_q.plot(s["t"], s["q"], color=sim_col, lw=1.8, label="sim hip, same torque")
    ax_q.set(ylabel="Hip angle (°)")
    ax_q.set_title(f"{SHOW}: same torque in, hip angle out (first 10 s)", loc="left", color=ink)
    ax_tau.plot(s["hw_t"], s["hw_tau"], color=hw_col, lw=1.4, label="logged torque ÷ 1.592 (input)")
    ax_tau.plot(s["t"], s["tau"], color=sim_col, lw=1.0, ls="--", label="torque the sim hip received")
    ax_tau.set(xlabel="Time from onset (s)", ylabel="Hip torque (N m)")
    for ax in (ax_q, ax_tau):
        ax.set_xlim(-0.2, 10)
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    for ax in (ax_xy, ax_t, ax_q, ax_tau):
        ax.grid(True)
    fig.suptitle("45° open-loop torque replay: the motor's measured torque applied to the sim hip "
                 "(μ 1.5, condim 4, torsion 0.02)", x=0.01, ha="left", color=ink)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "torque_replay_45.png", dpi=140, facecolor=surf)
    print("wrote", OUT_DIR / "torque_replay_45.png")


if __name__ == "__main__":
    main()
