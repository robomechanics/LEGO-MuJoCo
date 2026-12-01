#!/usr/bin/env python3
"""MIT drive (hardware Kp 28, Kd 5) on the calibrated model: floor friction x hip stop.

Each condition runs every take's commanded sine (mit_hip_test.commanded) with true joint
torque (replay_hw_timeseries.ACTUATOR = "mit") on hw_calibrated_model, with the hip either
free or limited below at HIP_STOPS_DEG (sim q, motor sign, 0 = CAD zero; the hardware
holds near -30 deg from rest, about -28 deg from CAD zero, in the 45 deg session).
Scored against the take's motor log (startup peak, swing) and mocap (speed, roll/pitch/yaw).

    python mit_limit_sweep.py -> data/mit_test/limit_sweep.csv, limit_sweep.png
"""

from __future__ import annotations

import csv
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import numpy as np

import gait_compare as gc
import hw_calibrated_model as cal
import mit_hip_test as mt
import replay_hw_timeseries as rh
import test_sim_sweep as sweep

MUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
HIP_STOPS_DEG = (None, -28.0, -30.0, -32.0)
HIP_FRICTIONLOSS = 0.1
OUT = mt.OUT_DIR


def condition(mu: float, stop: float | None) -> dict:
    return {"mu": mu, "stop": stop}


def run(job: dict) -> list[dict]:
    mt.configure_drive("mit")
    gc._init()
    calib = cal.load_calibration()["sessions"]
    friction = dict(mu=job["mu"], condim=3, tors=0.005, roll=1e-4, hip_fl=HIP_FRICTIONLOSS)
    hip_range = None if job["stop"] is None else (job["stop"], 120.0)
    rows = []
    for se in mt.SESSION_AMP_DEG:
        ctx, spawn = cal.make_ctx(calib[se]["com_fwd"], hip_range, **friction)
        for s, tk, _ in gc.RUNS:
            if s != se:
                continue
            res = rh.run_trial(ctx, spawn, mt.commanded(gc._LOGS[s, tk], s))
            g = gc.sim_gait(res, gc.AXLE_SIGN)
            t, q = res["t"], np.degrees(res["q"])
            st, ss = (t > rh.T_WAIT) & (t < rh.T_WAIT + 0.8), t > rh.T_WAIT + 3.0
            walked = bool(not res["fell"] and g["n"] >= 3)
            rows.append({
                "mu": job["mu"], "stop": job["stop"] if job["stop"] is not None else float("nan"),
                "session": s, "take": tk, "upright": walked, "fell_at_s": res["time_to_fall_s"],
                "startup_peak_deg": float(q[st].max()), "startup_min_deg": float(q[st].min()),
                "swing_deg": float(0.5 * np.ptp(q[ss])) if ss.sum() > 500 else float("nan"),
                "v_fwd": g["v_fwd"] if walked else float("nan"),
                **{f"{k}_amp": (g[f"{k}_amp"] if walked else float("nan")) for k in gc.ANGLES},
            })
    return rows


def hardware_rows() -> dict:
    gc._init()
    out = {}
    for se in mt.SESSION_AMP_DEG:
        hw = [gc._HW[s, t] for s, t, _ in gc.RUNS if s == se]
        series = [mt.hardware_series(s, t) for s, t, _ in gc.RUNS if s == se]
        peaks = [np.degrees(h["q"][(h["t"] > rh.T_WAIT) & (h["t"] < rh.T_WAIT + 0.8)].max()) for h in series]
        swings = [np.degrees(0.5 * np.ptp(h["q"][h["t"] > rh.T_WAIT + 3.0])) for h in series]
        out[se] = {"startup_peak_deg": float(np.mean(peaks)), "swing_deg": float(np.mean(swings)),
                   "v_fwd": float(np.mean([h["v_fwd"] for h in hw])),
                   **{f"{k}_amp": float(np.mean([h[f"{k}_amp"] for h in hw])) for k in gc.ANGLES}}
    return out


def plot(rows: list[dict], hw: dict) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    mt.style(plt)
    stops = [s if s is not None else float("nan") for s in HIP_STOPS_DEG]
    labels = ["free" if s is None else f"{s:g}°" for s in HIP_STOPS_DEG]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (key, title, fmt) in zip(axes, (
        ("upright", "Takes upright through 20 s (of 19)", "{:.0f}"),
        ("startup_peak_deg", "Startup peak (deg); hardware 26-30", "{:.0f}"),
        ("swing_deg", "Steady hip swing (deg) where upright; hardware 32-36", "{:.0f}"),
    )):
        grid = np.full((len(HIP_STOPS_DEG), len(MUS)), np.nan)
        for i, s in enumerate(stops):
            for j, mu in enumerate(MUS):
                r = [x for x in rows if x["mu"] == mu and (np.isnan(s) and np.isnan(x["stop"]) or x["stop"] == s)]
                if key == "upright":
                    grid[i, j] = sum(x["upright"] for x in r)
                else:
                    src = r if key == "startup_peak_deg" else [x for x in r if x["upright"]]
                    vals = [x[key] for x in src if np.isfinite(x[key])]
                    grid[i, j] = np.mean(vals) if vals else np.nan
        im = ax.imshow(grid, cmap="Blues" if key == "upright" else "viridis", aspect="auto",
                       vmin=0 if key == "upright" else None, vmax=19 if key == "upright" else None)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, fmt.format(grid[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if (key == "upright" and grid[i, j] > 9) else "#0b0b0b")
        ax.set_xticks(range(len(MUS)), [f"{m:g}" for m in MUS])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Floor friction μ")
        ax.set_ylabel("Hip stop (sim q)")
        ax.set_title(title, loc="left", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"MIT drive Kp {mt.KP:g} Kd {mt.KD:g}, commanded sine, calibrated model, 19 takes",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "limit_sweep.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [condition(mu, stop) for stop, mu in itertools.product(HIP_STOPS_DEG, MUS)]
    with ProcessPoolExecutor(18) as pool:
        rows = [r for rs in pool.map(run, jobs) for r in rs]
    with (OUT / "limit_sweep.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    hw = hardware_rows()
    plot(rows, hw)
    for se, h in hw.items():
        print(f"HARDWARE {se}: peak {h['startup_peak_deg']:.1f} swing {h['swing_deg']:.1f} v {h['v_fwd']:.3f} "
              f"R {h['roll_amp']:.1f} P {h['pitch_amp']:.1f} Y {h['yaw_amp']:.1f}")
    for job in jobs:
        r = [x for x in rows if x["mu"] == job["mu"] and
             ((job["stop"] is None and np.isnan(x["stop"])) or x["stop"] == job["stop"])]
        s = f"mu {job['mu']:<3} stop {'free' if job['stop'] is None else job['stop']:>5} | up {sum(x['upright'] for x in r):>2}/19 |"
        for se in mt.SESSION_AMP_DEG:
            rr = [x for x in r if x["session"] == se]
            ok = [x for x in rr if x["upright"]]
            m = lambda k, src: np.nanmean([x[k] for x in src]) if src else float("nan")  # noqa: E731
            s += (f" {se[:2]} {len(ok)}/{len(rr)} pk {m('startup_peak_deg', rr):4.0f} sw {m('swing_deg', ok):4.0f} "
                  f"v {m('v_fwd', ok):+.3f} R {m('roll_amp', ok):4.1f} P {m('pitch_amp', ok):4.1f} Y {m('yaw_amp', ok):4.1f} |")
        print(s)


if __name__ == "__main__":
    main()
