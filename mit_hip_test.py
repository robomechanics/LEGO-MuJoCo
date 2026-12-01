#!/usr/bin/env python3
"""MIT-mode test: drive the calibrated sim like the hardware and compare the hip.

The hardware ran the motor in MIT mode (copy_motorwave.py / motorwave.py): torque =
KP (q_cmd - q) + KD (qd_cmd - qd) on the output shaft, KP = 29.2, KD requested 8.1 and
clamped to 5 by the protocol, with the script's own command (hw_reference: 0.524 Hz,
start multipliers 1.96 / 1.28, and its piecewise velocity feedforward).
Each take is simulated twice on the mocap-calibrated model (hw_calibrated_model), with
that commanded sine:
  MIT       the PD torque applied at the hip joint (replay_hw_timeseries.ACTUATOR = "mit")
  dcmotor   the same PD numbers written to robot.xml's dcmotor (a voltage input), as
            test_sim_closedloop.py does: ~3.7x the joint gains plus back-EMF damping
and compared with the take's motor log (measured hip angle and logged torque).

The script logs torque = kt * gr * st.current = 1.592 * st.current, and st.current is already
the output torque: fitting the logged torque against the commanded PD gives Kp 46.4 =
1.592 x 29.2. So the true torque is logged / LOGGED_TORQUE_SCALE (hardware_series "tau"),
which fit_logged_gains checks (Kp ~29, Kd ~5). The true torque peaks at ~32 N m, so the
sim's limit is HW_TORQUE_LIMIT, not the 25 N m used elsewhere.

    python mit_hip_test.py   -> data/mit_test/{summary.csv, summary.png, <take>.png, <take>.mp4}
"""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")
os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np

import gait_compare as gc
import hw_calibrated_model as cal
import replay_hw_timeseries as rh
import test_sim_sweep as sweep

KP, KD = 29.2, 5.0  # hardware MIT gains (KD requested 8.1, clamped to 5 by the MIT protocol)
LOGGED_TORQUE_SCALE = 0.199 * 8.0  # the script's kt * gr applied to st.current
HW_TORQUE_LIMIT = 32.0  # highest true torque in the 19 logs
HW_FREQ_HZ = 0.524  # hip_omega in the script
HW_START_FREQ_MULT, HW_START_AMP_MULT = 1.96, 1.28  # calculate_sine_reference defaults
SESSION_AMP_DEG = {"40amp": 40.0, "43amp": 43.0, "45amp": 45.0}
DRIVES = ("mit", "dcmotor")
DETAIL_TAKES = (("45amp", "test10"), ("40amp", "test06"))
VIDEO_TAKE = ("45amp", "test10")
VIDEO_FPS = 30
OUT_DIR = Path("data/mit_test")


def hw_reference(t: float, leg_amp_rad: float, t0: float) -> tuple[float, float]:
    """MotorController.calculate_sine_reference from the hardware script, verbatim in effect:
    (position, velocity feedforward) relative to the start position. The velocity is the
    script's piecewise profile, which is not the position's derivative during the startup."""
    w2 = HW_FREQ_HZ * 2.0 * np.pi
    w1 = w2 * HW_START_FREQ_MULT
    A = HW_START_AMP_MULT
    trans = np.sin(w1 * (t - t0)) if abs(w1 * (t0 - t) + np.pi / 2) < np.pi / 2 and t > t0 else 0.0
    t1 = t0 + np.pi / w1
    steady = np.sin(w2 * (t - t1)) if t > t1 else 0.0
    pos = leg_amp_rad * (A * trans - steady)
    At, As = A * leg_amp_rad, leg_amp_rad
    if t <= t0:
        vel = 0.0
    elif t < t0 + np.pi / (2 * w1):
        vel = At * w1 * np.sin(2 * w1 * (t - t0))
    elif t < t1:
        vel = As * w2 * np.cos(w1 * (t - t0))
    else:
        vel = -As * w2 * np.cos(w2 * (t - t1))
    return float(pos), float(vel)


def commanded(log: dict, session: str):
    """The hardware command for this session, gait onset at the sim's T_WAIT."""
    a = np.radians(SESSION_AMP_DEG[session])
    return lambda t: hw_reference(t, a, rh.T_WAIT)


def configure_drive(drive: str = "mit") -> None:
    """Set replay_hw_timeseries to drive the hip like the hardware."""
    rh.ACTUATOR, rh.KP, rh.KD, rh.TORQUE_LIMIT = drive, KP, KD, HW_TORQUE_LIMIT
    sweep.T_WAIT = rh.T_WAIT


def log_path(session: str, take: str) -> Path:
    return next(p for s, t, p in gc.RUNS if (s, t) == (session, take))


def hardware_series(session: str, take: str) -> dict:
    """Motor log on the sim clock (gait onset at T_WAIT): hip angle from rest, true torque
    (logged / LOGGED_TORQUE_SCALE) and the logged value."""
    L = gc._LOGS[session, take]
    raw = np.genfromtxt(log_path(session, take), delimiter=",", names=True)
    n = len(L["t"])
    return {"t": L["t"] - L["t_onset_s"] + rh.T_WAIT, "q": L["q"] - L["rest_rad"],
            "qd": raw["velocity_rad_s"][:n], "tau": raw["torque_Nm"][:n] / LOGGED_TORQUE_SCALE,
            "tau_logged": raw["torque_Nm"][:n]}


def fit_logged_gains(session: str, take: str) -> tuple[float, float, float]:
    """True torque ~ Kp (q_cmd - q) + Kd (qd_cmd - qd) + c over the steady gait -> (Kp, Kd, R2).

    The command's start relative to the observed motion onset is searched over +/-0.15 s.
    """
    hw = hardware_series(session, take)
    ref = commanded(gc._LOGS[session, take], session)
    m = (hw["t"] > rh.T_WAIT + 3.0) & (hw["t"] < hw["t"][-1] - 0.5) & (np.abs(hw["tau"]) < HW_TORQUE_LIMIT - 1)
    best = None
    for lead in np.arange(-0.15, 0.151, 0.01):
        r = np.array([ref(t + lead) for t in hw["t"][m]])
        A = np.c_[r[:, 0] - hw["q"][m], r[:, 1] - hw["qd"][m], np.ones(m.sum())]
        c, *_ = np.linalg.lstsq(A, hw["tau"][m], rcond=None)
        r2 = 1.0 - np.sum((A @ c - hw["tau"][m]) ** 2) / np.sum((hw["tau"][m] - hw["tau"][m].mean()) ** 2)
        if best is None or r2 > best[2]:
            best = (float(c[0]), float(c[1]), float(r2))
    return best


def hip_stop_stats(session: str) -> dict:
    """Per-stride hip extremes in the session's motor logs (deg from rest, motor sign).

    plateau_s = time within 1 deg of the stride's minimum; tau_at_min = mean logged torque
    there (true torque). A long plateau with the motor still pushing suggests
    a mechanical stop.
    """
    mins, maxs, plateau, tau_min = [], [], [], []
    for s, tk, _ in gc.RUNS:
        if s != session:
            continue
        hw = hardware_series(s, tk)
        k = hw["t"] > rh.T_WAIT + 3.0
        t, q, tau = hw["t"][k], np.degrees(hw["q"][k]), hw["tau"][k]
        period = 1.0 / gc._LOGS[s, tk]["freq_hz"]
        for a in np.arange(t[0], t[-1] - period, period):
            m = (t >= a) & (t < a + period)
            qq, near = q[m], q[m] < q[m].min() + 1.0
            mins.append(qq.min())
            maxs.append(qq.max())
            plateau.append(near.sum() * float(np.median(np.diff(t))))
            tau_min.append(tau[m][near].mean())
    return {"min_deg": float(np.mean(mins)), "min_sd": float(np.std(mins)), "max_deg": float(np.mean(maxs)),
            "plateau_s": float(np.mean(plateau)), "tau_at_min": float(np.mean(tau_min))}


def simulate(session: str, take: str, drive: str, video: bool = False) -> dict:
    configure_drive(drive)
    ctx, spawn = cal.make_ctx(cal.load_calibration()["sessions"][session]["com_fwd"])
    right, left = ctx.foot_collision_geom_ids["right"], ctx.foot_collision_geom_ids["left"]
    feet, frames = [], []
    renderer = cam = None
    if video:
        renderer = mujoco.Renderer(ctx.model, 360, 480)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 3.2, -12.0, 90.0
    every = max(1, round(1.0 / (VIDEO_FPS * ctx.model.opt.timestep)))

    def on_step(m, d):
        r_on, l_on = sweep.collect_foot_contact_flags(d, right, left)
        feet.append(int(r_on) + int(l_on))
        if renderer is not None and len(feet) % every == 0:
            cam.lookat[:] = d.subtree_com[1]
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())

    res = rh.run_trial(ctx, spawn, commanded(gc._LOGS[session, take], session), on_step)
    g = gc.sim_gait(res, gc.AXLE_SIGN)
    res.update(feet=np.array(feet), frames=frames, gait=g)
    return res


def steady(t: np.ndarray, x: np.ndarray, t_end: float | None = None) -> np.ndarray:
    k = (t > rh.T_WAIT + 3.0) & (t < (t_end if t_end is not None else np.inf))
    return x[k]


def summarize(job: tuple[str, str]) -> list[dict]:
    session, take = job
    gc._init()
    kp_fit, kd_fit, r2 = fit_logged_gains(session, take)
    hw = hardware_series(session, take)
    st = (hw["t"] > rh.T_WAIT) & (hw["t"] < rh.T_WAIT + 0.8)
    rows = [{"session": session, "take": take, "source": "hardware", "upright": True, "fell_at_s": float("nan"),
             "startup_peak_deg": float(np.degrees(hw["q"][st].max())),
             "swing_deg": float(np.degrees(0.5 * np.ptp(steady(hw["t"], hw["q"])))),
             "torque_rms_Nm": float(np.sqrt(np.mean(steady(hw["t"], hw["tau"]) ** 2))),
             "torque_rms_logged_Nm": float(np.sqrt(np.mean(steady(hw["t"], hw["tau_logged"]) ** 2))),
             "both_feet_frac": float("nan"), "v_fwd": gc._HW[session, take]["v_fwd"],
             "kp_fit": kp_fit, "kd_fit": kd_fit, "fit_r2": r2}]
    for drive in DRIVES:
        res = simulate(session, take, drive)
        t, q = res["t"], res["q"]
        st = (t > rh.T_WAIT) & (t < rh.T_WAIT + 0.8)
        ss = steady(t, q)
        g = res["gait"]
        rows.append({"session": session, "take": take, "source": drive,
                     "upright": bool(not res["fell"] and g["n"] >= 3),
                     "fell_at_s": res["time_to_fall_s"],
                     "startup_peak_deg": float(np.degrees(q[st].max())) if st.any() else float("nan"),
                     "swing_deg": float(np.degrees(0.5 * np.ptp(ss))) if len(ss) > 500 else float("nan"),
                     "torque_rms_Nm": float(np.sqrt(np.mean(steady(t, res["tau"]) ** 2))) if len(ss) > 500 else float("nan"),
                     "torque_rms_logged_Nm": float("nan"),
                     "both_feet_frac": float(np.mean(steady(t, res["feet"] == 2))) if len(ss) > 500 else float("nan"),
                     "v_fwd": g["v_fwd"], "kp_fit": float("nan"), "kd_fit": float("nan"), "fit_r2": float("nan")})
    return rows


def style(plt):
    plt.rcParams.update({
        "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
        "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#e4e3df", "font.size": 10,
    })


COLORS = {"hardware": "#0b0b0b", "mit": "#eb6834", "dcmotor": "#2a78d6"}
LABELS = {"hardware": "Hardware (motor log)", "mit": f"Sim, MIT torque Kp {KP:g} Kd {KD:g}",
          "dcmotor": f"Sim, dcmotor drive (PD {KP:g}/{KD:g} as voltage)"}


def detail_figure(job: tuple[str, str]) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    session, take = job
    gc._init()
    hw = hardware_series(session, take)
    sims = {d: simulate(session, take, d, video=(job == VIDEO_TAKE)) for d in DRIVES}
    style(plt)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": (1.3, 1.1, 0.6)})
    x0 = rh.T_WAIT
    ref = commanded(gc._LOGS[session, take], session)
    tt = np.linspace(x0 - 0.5, x0 + rh.WALK_TIME_S, 4000)
    axes[0].plot(tt - x0, [np.degrees(ref(t)[0]) for t in tt], color="#8a8984", lw=1.2, ls=":", label="Command")
    axes[0].plot(hw["t"] - x0, np.degrees(hw["q"]), color=COLORS["hardware"], lw=2, label=LABELS["hardware"])
    axes[1].plot(hw["t"] - x0, hw["tau"], color=COLORS["hardware"], lw=1.6,
                 label=f"Hardware (logged / {LOGGED_TORQUE_SCALE:.3f})")
    for d, res in sims.items():
        t = res["t"] - x0
        lab = LABELS[d] + (f"  — fell at {res['time_to_fall_s']:.1f} s" if res["fell"] else "")
        axes[0].plot(t, np.degrees(res["q"]), color=COLORS[d], lw=1.8, label=lab)
        axes[1].plot(t, res["tau"], color=COLORS[d], lw=1.2, label=LABELS[d])
        axes[2].plot(t, res["feet"] + (0.06 if d == "mit" else -0.06), color=COLORS[d], lw=1.2, label=LABELS[d])
        if res["fell"]:
            for ax in axes[:2]:
                ax.axvline(t[-1], color=COLORS[d], lw=0.8, ls="--")
    axes[0].set_ylabel("Hip angle (deg, from rest)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left", ncol=2)
    axes[1].set_ylabel("Hip torque (N m)")
    axes[1].axhline(rh.TORQUE_LIMIT, color="#8a8984", lw=0.6, ls=":")
    axes[1].axhline(-rh.TORQUE_LIMIT, color="#8a8984", lw=0.6, ls=":")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
    axes[2].set_yticks([0, 1, 2])
    axes[2].set_ylabel("Feet on ground")
    axes[2].set_xlabel("Time since gait onset (s)")
    for ax in axes:
        ax.grid(True)
    axes[2].set_xlim(-0.5, rh.WALK_TIME_S)
    fig.suptitle(f"{session} {take}: hardware vs. sim driven like the hardware (calibrated model, commanded "
                 f"{SESSION_AMP_DEG[session]:g}° sine)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{session}_{take}.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)

    if job == VIDEO_TAKE:
        write_video(sims, OUT_DIR / f"{session}_{take}_mit_vs_dcmotor.mp4")


def write_video(sims: dict, path: Path) -> None:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    n = max(len(s["frames"]) for s in sims.values())
    with imageio.get_writer(path, fps=VIDEO_FPS, codec="libx264", quality=7) as w:
        for i in range(n):
            tiles = []
            for d, s in sims.items():
                fr = s["frames"][min(i, len(s["frames"]) - 1)]
                img = Image.fromarray(fr)
                dr = ImageDraw.Draw(img)
                t = i / VIDEO_FPS - rh.T_WAIT
                status = " (fell)" if s["fell"] and i >= len(s["frames"]) - 1 else ""
                dr.text((8, 8), f"{LABELS[d]}{status}", fill=(255, 255, 255))
                dr.text((8, 24), f"t = {t:+.1f} s from gait onset", fill=(255, 255, 255))
                tiles.append(np.asarray(img))
            w.append_data(np.hstack(tiles))
    print("wrote", path)


def summary_figure(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    style(plt)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8))
    metrics = (("startup_peak_deg", "Startup peak (deg)"), ("swing_deg", "Steady hip swing (deg)"),
               ("torque_rms_Nm", "Hip torque RMS (N m)"), ("v_fwd", "Forward speed (m/s)"))
    sessions = tuple(SESSION_AMP_DEG)
    for ax, (key, title) in zip(axes, metrics):
        for j, src in enumerate(("hardware", "mit", "dcmotor")):
            for i, se in enumerate(sessions):
                r = [x for x in rows if x["session"] == se and x["source"] == src]
                ok = r if key == "startup_peak_deg" or src == "hardware" else [x for x in r if x["upright"]]
                vals = [x[key] for x in ok if np.isfinite(x[key])]
                xpos = i + (j - 1) * 0.27
                if vals:
                    ax.plot(xpos + np.linspace(-0.06, 0.06, len(vals)), vals, "o", color=COLORS[src], ms=5, alpha=0.8,
                            mec="#fcfcfb")
                    ax.plot([xpos - 0.1, xpos + 0.1], [np.mean(vals)] * 2, color=COLORS[src], lw=2.5)
                if src != "hardware":
                    ax.text(xpos, ax.get_ylim()[0], f"{sum(x['upright'] for x in r)}/{len(r)}", ha="center",
                            va="bottom", fontsize=7.5, color=COLORS[src])
        ax.set_xticks(range(len(sessions)), [f"{SESSION_AMP_DEG[s]:g}°" for s in sessions])
        ax.set_title(title, loc="left")
        ax.grid(True, axis="y")
        ax.axhline(0, color="#52514e", lw=0.6)
    handles = [plt.Line2D([], [], color=COLORS[s], marker="o", lw=2.5, label=LABELS[s]) for s in COLORS]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("All 19 takes (dots), mean (bar). Sim swing/torque/speed over takes it stayed upright; n/N = takes upright. "
                 "Hardware torque = logged / 1.592 (the script's kt x gr).", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "summary.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gc._init()
    jobs = [(se, tk) for se, tk, _ in gc.RUNS]
    with ProcessPoolExecutor(18) as pool:
        details = [pool.submit(detail_figure, j) for j in DETAIL_TAKES]
        rows = [r for rs in pool.map(summarize, jobs) for r in rs]
        for f in details:
            f.result()
    with (OUT_DIR / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    summary_figure(rows)
    for se in SESSION_AMP_DEG:
        for src in ("hardware", "mit", "dcmotor"):
            r = [x for x in rows if x["session"] == se and x["source"] == src]
            ok = [x for x in r if x["upright"]]
            m = lambda k, s: np.nanmean([x[k] for x in s]) if s else float("nan")  # noqa: E731
            print(f"{se} {src:8s} upright {len(ok)}/{len(r)}  startup peak {m('startup_peak_deg', r):5.1f}  "
                  f"swing {m('swing_deg', ok):5.1f}  torque RMS {m('torque_rms_Nm', ok):5.1f}  "
                  f"both feet down {m('both_feet_frac', ok):.2f}  v {m('v_fwd', ok):+.3f}"
                  + (f"  (fit Kp {m('kp_fit', r):.1f} Kd {m('kd_fit', r):.2f})" if src == "hardware" else ""))
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
