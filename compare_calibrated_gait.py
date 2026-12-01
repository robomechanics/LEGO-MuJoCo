#!/usr/bin/env python3
"""Gait vs. hardware: current sim vs. the mocap-calibrated model (hw_calibrated_model).

Every model replays each take's own motor log (gait_compare.RUNS, 19 takes) and is scored
with gait_compare's definitions; speed is along the hardware's walking direction, so a
mirrored gait shows as negative speed.

  Current sim        robot.xml, controller foot offsets (test_sim_closedloop FOOT_X/FOOT_Y),
                     undamped settle, as the controllers run it
  Calibrated, CAD COM  hardware mass model + feet at the hardware foot COMs, no foot offsets,
                     damped settle, com_fwd = 0
  Calibrated         the same plus the per-session com_fwd fitted to the mocap rest lean
All use hw_calibrated_model.FRICTION.

    python compare_calibrated_gait.py   -> data/hw_calibrated/{amplitude_trend,gait_cycles}.png,
                                           summary.csv
"""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import numpy as np

import friction_sweep as fsw
import gait_compare as gc
import hw_calibrated_model as cal
import plot_gait_friction as pgf
import replay_hw_timeseries as rh

MODELS = ("Current sim", "Calibrated, CAD COM", "Calibrated")


def ctx_for(name: str, session: str):
    if name == "Current sim":
        return rh.make_ctx(lambda m: fsw.apply_friction(m, **cal.FRICTION))
    com_fwd = 0.0 if name == "Calibrated, CAD COM" else cal.load_calibration()["sessions"][session]["com_fwd"]
    return cal.make_ctx(com_fwd)


def run(name: str) -> dict:
    gc._init()
    out, ctxs = {}, {}
    for se, tk, _ in gc.RUNS:
        key = se if name != "Current sim" else None
        if key not in ctxs:
            ctxs[key] = ctx_for(name, se)
        ctx, spawn = ctxs[key]
        out[se, tk] = gc.sim_gait(rh.run_trial(ctx, spawn, rh.log_reference(gc._LOGS[se, tk])), gc.AXLE_SIGN)
    return out


def main() -> None:
    with ProcessPoolExecutor(len(MODELS)) as pool:
        sims = dict(zip(MODELS, pool.map(run, MODELS)))
    calib = cal.load_calibration()["sessions"]
    note = (f"Current sim: robot.xml, foot offsets {rh.FOOT_X:+.3f}/{rh.FOOT_Y:+.3f}   ·   "
            "Calibrated: hardware mass model + feet, COM shifted "
            + ", ".join(f"{se[:2]}° {100 * c['com_fwd']:.2f} cm" for se, c in calib.items())
            + f" to the mocap rest lean   ·   friction {pgf.fmt(cal.FRICTION)}")
    pgf.make_figures(sims, note, cal.OUT_DIR)

    rows = []
    for name, sim in sims.items():
        for se in pgf.SESSION_AMP:
            per = [gc.compare(sim[s, t], gc._HW[s, t]) for s, t, _ in gc.RUNS if s == se]
            agg = gc.aggregate(per)
            ok = pgf.walked(sim, se)
            row = {"model": name, "session": se, "walked": len(ok), "takes": len(per)}
            for k in ("v_fwd", "roll_amp", "pitch_amp", "yaw_amp"):
                row[k] = float(np.mean([g[k] for g in ok])) if ok else float("nan")
                row[f"hw_{k}"] = float(np.mean([gc._HW[s, t][k] for s, t, _ in gc.RUNS if s == se]))
            for k in ("roll_shape", "pitch_shape", "yaw_shape"):
                row[k] = agg[k]
            rows.append(row)
    with (cal.OUT_DIR / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    for r in rows:
        print(f"{r['model']:20s} {r['session']} walked {r['walked']}/{r['takes']}  "
              f"v {r['v_fwd']:+.3f} (hw {r['hw_v_fwd']:.3f})  roll {r['roll_amp']:.1f} (hw {r['hw_roll_amp']:.1f})  "
              f"pitch {r['pitch_amp']:.1f} (hw {r['hw_pitch_amp']:.1f})  yaw {r['yaw_amp']:.1f} (hw {r['hw_yaw_amp']:.1f})  "
              f"shape R/P/Y {r['roll_shape']:.2f}/{r['pitch_shape']:.2f}/{r['yaw_shape']:.2f}")


if __name__ == "__main__":
    main()
