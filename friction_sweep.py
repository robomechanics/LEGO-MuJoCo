#!/usr/bin/env python3
"""Friction sweep: which contact/joint friction brings the sim closest to hardware?

Knobs (applied to every collision geom; MuJoCo combines a pair by max, so the
floor alone cannot lower friction below the feet's value):
  mu       sliding friction
  condim   3 (sliding only), 4 (+ torsional), 6 (+ torsional + rolling)
  tors     torsional friction (condim >= 4)
  roll     rolling friction (condim 6)
  hip_fl   hip joint frictionloss (Nm)

Each condition re-settles the spawn, then runs the replay_hw_timeseries trials
(commanded sine and TestNN log replay) and scores them against the hardware
take with the hardware definitions (results/45amp/summary.txt):
  v_fwd   sum of COM displacement on the instantaneous heading / walking time
  v_side  same, on the lateral axis
  roll    axle tilt out of horizontal; pitch: mean of the two hips' tilt about
          the axle; yaw: heading angle. Each: per-stride (hip up-crossing to
          up-crossing) half peak-to-peak after removing the stride's linear trend.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import numpy as np

import replay_hw_timeseries as rh
import test_sim_sweep as sweep
from sweep_hw_compare import heading_axes, relative_rpy

OUT_DIR = Path("data/sweeps/friction")
HW_TAKE = "test10"
HW = {"v_fwd": 0.197, "v_side": -0.020, "roll": 9.58, "pitch": 10.87, "yaw": 28.50}  # 45amp by_take

MUS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3, 1.6, 2.0, 3.0)
CONTACTS = (
    [(3, 0.005, 1e-4)]
    + [(4, tr, 1e-4) for tr in (0.001, 0.005, 0.01, 0.02, 0.04, 0.08)]
    + [(6, tr, rl) for tr in (0.005, 0.02, 0.08) for rl in (1e-4, 1e-3, 1e-2)]
)
HIP_FLS = (0.1, 0.5, 1.5)
BASELINE = {"mu": 3.0, "condim": 3, "tors": 0.005, "roll": 1e-4, "hip_fl": 0.1}

_LOG: dict | None = None


def apply_friction(model, mu: float, condim: int, tors: float, roll: float, hip_fl: float) -> None:
    for g in range(model.ngeom):
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            model.geom_friction[g] = (mu, tors, roll)
            model.geom_condim[g] = condim
    model.dof_frictionloss[-1] = hip_fl  # hip; freejoint dofs are 0


def stride_amp(t: np.ndarray, sig: np.ndarray, bounds: list[tuple[int, int]]) -> float:
    vals = []
    for a, b in bounds:
        tt, ss = t[a:b], sig[a:b]
        resid = ss - np.polyval(np.polyfit(tt, ss, 1), tt)
        vals.append(0.5 * np.ptp(resid))
    return float(np.mean(vals)) if vals else float("nan")


def score(res: dict) -> dict:
    t, q = res["t"], res["q"]
    i0 = int(np.searchsorted(t, rh.T_WAIT))
    fwd, lat = heading_axes(res["axis"], res["mat"])
    k = np.arange(i0, len(t), 25)  # 50 ms samples
    dxy = np.diff(res["com"][k, :2], axis=0)
    walk = res["walk_time_s"]
    v_fwd = float(np.sum(np.einsum("ij,ij->i", dxy, fwd[k[:-1], :2]))) / walk
    v_side = float(np.sum(np.einsum("ij,ij->i", dxy, lat[k[:-1], :2]))) / walk

    roll = np.rad2deg(np.arcsin(np.clip(np.abs(res["axis"][:, 2]), 0, 1)))
    yaw = np.rad2deg(np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0])))
    h0 = np.column_stack([fwd[i0], lat[i0], [0.0, 0.0, 1.0]])
    torso_pitch = np.rad2deg(relative_rpy(res["mat"], res["mat"][i0].reshape(3, 3), h0)[:, 1])

    ss = t > rh.T_WAIT + 3.0
    qs = q - np.mean(q[ss]) if ss.any() else q
    up = np.where(ss[:-1] & (qs[:-1] < 0) & (qs[1:] >= 0))[0]
    bounds = list(zip(up[:-1], up[1:]))
    # the two hips swing in antiphase about the axle: mean hip pitch = torso +/- q/2
    pitch = min((stride_amp(t, torso_pitch + s * np.rad2deg(q) / 2, bounds) for s in (1, -1)),
                default=float("nan"))
    m = {
        "fell": bool(res["fell"]),
        "time_to_fall_s": res["time_to_fall_s"],
        "v_fwd": v_fwd,
        "v_side": v_side,
        "v_onset": res["velocity_mps"],
        "roll": stride_amp(t, roll, bounds),
        "pitch": pitch,
        "yaw": stride_amp(t, yaw, bounds),
        "hip_amp": res["sim_realized_amp_deg"],
        "n_strides": len(bounds),
    }
    att = [abs(m[k] - HW[k]) / HW[k] for k in ("roll", "pitch", "yaw")]
    m["err"] = (abs(v_fwd - HW["v_fwd"]) / HW["v_fwd"] + 0.5 * float(np.mean(att))
                + (2.0 if m["fell"] else 0.0))
    if not np.isfinite(m["err"]):
        m["err"] = 10.0
    return m


def _init(test: str) -> None:
    global _LOG
    _LOG = rh.load_log(rh.TS_DIR / f"{test}timeseries.csv")


def run_job(job: dict) -> dict:
    ctx, spawn = rh.make_ctx(lambda model: apply_friction(model, **job))
    omega = 2.0 * np.pi * _LOG["freq_hz"]
    amp = float(np.deg2rad(rh.SESSION_CMD_AMP_DEG))
    row = dict(job)
    for name, ref in (
        ("log", rh.log_reference(_LOG)),
        ("sine", lambda t: sweep.calculate_sine_reference(t, omega, amp, rh.START_AMP_MULT, rh.START_FREQ_MULT)),
    ):
        res = rh.run_trial(ctx, spawn, ref)
        row.update({f"{name}_{k}": v for k, v in score(res).items()})
    return row


def jobs_grid() -> list[dict]:
    return [
        {"mu": mu, "condim": c, "tors": tr, "roll": rl, "hip_fl": fl}
        for mu, (c, tr, rl), fl in itertools.product(MUS, CONTACTS, HIP_FLS)
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", default="Test10")
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    jobs = [BASELINE] + jobs_grid()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.test,)) as pool:
        rows = list(pool.map(run_job, jobs, chunksize=4))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.test.lower()}_friction_grid.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
