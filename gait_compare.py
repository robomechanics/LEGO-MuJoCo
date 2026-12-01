#!/usr/bin/env python3
"""Gait comparison: hardware roll/pitch/yaw stride cycles vs. sim log replays, over friction.

Hardware (results/<session>/trajectories/<take>.csv, walk frames, attitude.py definitions):
  roll   axle tilt out of horizontal; pitch: mean of both hips' tilt about the axle;
  yaw    heading angle. Strides are mocap hip-angle up-crossing to up-crossing.
Sim (each take's own motor log replayed as the hip target, replay_hw_timeseries):
  the same three angles from the hip joint axis and both halves' orientations. The
  mocap hip angle is the motor encoder with the sign flipped (power_by_take align_sign
  = -1), so sim strides are phased on -q. Both use the axle pointing toward the stator
  half's foot (mocap: CAD x; sim: +hip joint axis, AXLE_SIGN, from the foot geometry).
Speed is progress along the hardware's walking direction: HW_FORWARD_SIGN * (Z x axle),
which is what all 19 mocap takes do (heading . (Z x axle) = -0.99). A sim that walks the
other way relative to its own body (a mirrored gait) gets a negative speed.

Per stride, every angle has its least-squares line removed (as attitude.amplitude) and
is resampled on 0..100 % of the stride; amplitude = half peak-to-peak of that residual.

Runs: every take with a usable motor log in the 40, 43 and 45 deg sessions (RUNS).

Score per friction condition, over all runs (and per session, prefixed 40amp_ etc.):
  err = |v_sim / v_hw - 1| + mean relative amplitude error (roll, pitch, yaw)
        + 0.5 * mean cycle-shape RMS / hw amplitude + 2 * fall fraction
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import numpy as np

import friction_sweep as fsw
import replay_hw_timeseries as rh
from sweep_hw_compare import heading_axes

RESULTS = rh.ANALYSIS / "results"
_V = rh.ANALYSIS / "validatedata"
# (session, take, motor log): takes with a usable log (results/<session>/power/power_by_take.csv)
RUNS = (
    [("45amp", f"test{n}", rh.TS_DIR / f"Test{n}timeseries.csv") for n in ("09", "10", "11", "12", "13", "15", "16", "17")]
    + [("40amp", tk, _V / "40 leg amp/40 leg amp" / f) for tk, f in (
        ("test06", "40test06timeseries.csv"), ("test07", "40test07timeseries.csv"),
        ("take1811", "40test611timeseries.csv"), ("test15", "CONVERT40test15motorwave_log.csv"),
        ("test17", "40test17motorwave_log.csv"))]
    + [("43amp", f"test{n}", _V / "43 leg amp/43 Test" / f"43test{n}motorwave_log.csv") for n in (18, 19, 20, 21, 25, 27)]
)
SESSIONS = ("40amp", "43amp", "45amp")
ANGLES = ("roll", "pitch", "yaw")
PHASE = np.linspace(0.0, 1.0, 101)
STEADY_AFTER_S = 3.0  # skip the startup half-cycle and first stride
OUT_DIR = Path("data/sweeps/gait_friction")
Z = np.array([0.0, 0.0, 1.0])

_LOGS: dict | None = None
AXLE_SIGN = 1.0  # sim hip joint axis points toward the stator ("motor" body) foot
HW_FORWARD_SIGN = -1.0  # hardware walks along -(Z x axle-toward-stator)
_AXLE_SIGN = AXLE_SIGN


def stride_cycles(t: np.ndarray, hip: np.ndarray, sig: dict[str, np.ndarray]) -> dict:
    """Per stride (hip up-crossings): detrended, phase-resampled cycles and amplitudes."""
    h = hip - np.nanmean(hip)
    # up-crossings with hysteresis: re-armed only after the hip swings below -thr
    thr = 0.3 * np.nanstd(h)
    up, armed = [], False
    for i in range(len(h) - 1):
        if h[i] < -thr:
            armed = True
        elif armed and h[i] < 0 <= h[i + 1]:
            up.append(i)
            armed = False
    up = np.asarray(up, dtype=int)
    if len(up) < 2:
        return {"n": 0}
    dur = np.diff(t[up])
    med = np.median(dur)
    out = {k: [] for k in (*ANGLES, "hip")}
    amps = {k: [] for k in ANGLES}
    for (a, b), d in zip(zip(up[:-1], up[1:]), dur):
        if not 0.7 * med <= d <= 1.3 * med:
            continue
        tt = t[a:b + 1]
        seg = {k: sig[k][a:b + 1] for k in ANGLES}
        if not all(np.isfinite(v).all() for v in seg.values()):
            continue
        ph = (tt - tt[0]) / (tt[-1] - tt[0])
        for k, v in seg.items():
            r = v - np.polyval(np.polyfit(tt, v, 1), tt)
            out[k].append(np.interp(PHASE, ph, r - r.mean()))
            amps[k].append(0.5 * np.ptp(r))
        out["hip"].append(np.interp(PHASE, ph, h[a:b + 1]))
    res = {"n": len(out["hip"]), "stride_s": float(med)}
    if res["n"]:
        for k, v in out.items():
            res[f"{k}_cycle"] = np.mean(v, axis=0)
        for k, v in amps.items():
            res[f"{k}_amp"] = float(np.mean(v))
    return res


def hw_gait(session: str, take: str) -> dict:
    with (RESULTS / session / "trajectories" / f"{take}.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["label"] == "walk"]
    num = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])  # noqa: E731
    t = num("t_s")
    g = stride_cycles(t, num("hip_angle_deg"), {k: num(f"{k}_deg") for k in ANGLES})
    with (RESULTS / session / "speed/by_take.csv").open() as fh:
        sp = next(r for r in csv.DictReader(fh) if r["take"] == take)
    g["v_fwd"] = float(sp["v_fwd_pooled"])
    return g


def tilt_about(R: np.ndarray, u: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Angle (deg) the body vector u (body frame) has turned about axis a, from world up."""
    v = np.einsum("nij,j->ni", R, u)
    p = v - np.sum(v * a, axis=1, keepdims=True) * a
    p0 = Z[None, :] - a[:, 2:3] * a
    return np.degrees(np.arctan2(np.sum(np.cross(p0, p) * a, axis=1), np.sum(p0 * p, axis=1)))


def sim_angles(res: dict, axle_sign: float) -> dict:
    t = res["t"]
    a = axle_sign * res["axis"] / np.linalg.norm(res["axis"], axis=1, keepdims=True)
    stand = t < rh.T_WAIT
    roll = np.degrees(np.arcsin(np.clip(a[:, 2], -1.0, 1.0)))
    pitches = []
    for key in ("mat", "mat_rotor"):
        R = res[key].reshape(-1, 3, 3)
        u = np.einsum("nji,j->ni", R[stand], Z).mean(0)  # standing up-vector, body frame
        pitches.append(tilt_about(R, u / np.linalg.norm(u), a))
    pitch = 0.5 * (pitches[0] + pitches[1])
    hd = np.cross(Z, a)
    yaw = np.degrees(np.unwrap(np.arctan2(hd[:, 1], hd[:, 0])))
    return {"roll": roll - np.median(roll[stand]), "pitch": pitch - np.median(pitch[stand]), "yaw": yaw}


def forward_speed(res: dict, axle_sign: float = AXLE_SIGN) -> float:
    """COM progress along the hardware's walking direction / walking time (50 ms steps)."""
    t = res["t"]
    a = axle_sign * res["axis"]
    f = np.cross(Z, a)
    f[:, 2] = 0.0
    fwd = HW_FORWARD_SIGN * f / np.linalg.norm(f, axis=1, keepdims=True)
    k = np.arange(int(np.searchsorted(t, rh.T_WAIT)), len(t), 25)
    if len(k) < 2:
        return float("nan")
    dxy = np.diff(res["com"][k, :2], axis=0)
    return float(np.sum(np.einsum("ij,ij->i", dxy, fwd[k[:-1], :2]))) / res["walk_time_s"]


def sim_gait(res: dict, axle_sign: float) -> dict:
    t = res["t"]
    ss = t > rh.T_WAIT + STEADY_AFTER_S
    ang = sim_angles(res, axle_sign)
    g = stride_cycles(t[ss], -np.degrees(res["q"][ss]), {k: v[ss] for k, v in ang.items()})
    g["v_fwd"] = forward_speed(res, axle_sign)
    g["fell"] = bool(res["fell"])
    g["time_to_fall_s"] = res["time_to_fall_s"]
    return g


def compare(sim: dict, hw: dict) -> dict:
    out = {"fell": sim["fell"], "v_ratio": sim["v_fwd"] / hw["v_fwd"], "n": sim["n"]}
    for k in ANGLES:
        if sim["n"]:
            out[f"{k}_amp"] = sim[f"{k}_amp"]
            out[f"{k}_amp_rel"] = sim[f"{k}_amp"] / hw[f"{k}_amp"]
            out[f"{k}_shape"] = float(np.sqrt(np.mean((sim[f"{k}_cycle"] - hw[f"{k}_cycle"]) ** 2))) / hw[f"{k}_amp"]
        else:
            out[f"{k}_amp"] = out[f"{k}_amp_rel"] = out[f"{k}_shape"] = float("nan")
    return out


def aggregate(per_take: list[dict]) -> dict:
    ok = [c for c in per_take if not c["fell"] and c["n"] >= 3]
    agg = {"fall_frac": float(np.mean([c["fell"] for c in per_take])), "n_ok": len(ok)}
    keys = ["v_ratio"] + [f"{k}_{s}" for k in ANGLES for s in ("amp", "amp_rel", "shape")]
    for k in keys:
        agg[k] = float(np.mean([c[k] for c in ok])) if ok else float("nan")
    if ok:
        agg["err"] = (abs(agg["v_ratio"] - 1.0)
                      + float(np.mean([abs(agg[f"{k}_amp_rel"] - 1.0) for k in ANGLES]))
                      + 0.5 * float(np.mean([agg[f"{k}_shape"] for k in ANGLES]))
                      + 2.0 * agg["fall_frac"])
    else:
        agg["err"] = 10.0
    return agg


def _init(axle_sign: float = AXLE_SIGN) -> None:
    global _LOGS, _AXLE_SIGN
    _AXLE_SIGN = axle_sign
    _LOGS = {(se, tk): rh.load_log(path) for se, tk, path in RUNS}


def run_condition(job: dict, keep_cycles: bool = False, apply=fsw.apply_friction, ctx_factory=None) -> dict:
    """Settle with apply(model, **job), replay every run's log, compare to its own take.

    ctx_factory(job, session) -> (ctx, spawn), if given, builds a separate settled model
    per session (e.g. hw_calibrated_model's per-session COM).
    """
    ctxs = {}

    def ctx_for(se):
        key = se if ctx_factory else None
        if key not in ctxs:
            ctxs[key] = ctx_factory(job, se) if ctx_factory else rh.make_ctx(lambda model: apply(model, **job))
        return ctxs[key]

    per_take, cycles = [], {}
    for se, tk, _ in RUNS:
        ctx, spawn = ctx_for(se)
        sim = sim_gait(rh.run_trial(ctx, spawn, rh.log_reference(_LOGS[se, tk])), _AXLE_SIGN)
        per_take.append(compare(sim, _HW[se, tk]))
        if keep_cycles:
            cycles[se, tk] = sim
    row = dict(job, **aggregate(per_take))
    for se in SESSIONS:
        sub = [c for (s, _, _), c in zip(RUNS, per_take) if s == se]
        row.update({f"{se}_{k}": v for k, v in aggregate(sub).items()})
    if keep_cycles:
        row["_cycles"] = cycles
        row["_per_take"] = per_take
    return row


_HW = {(se, tk): hw_gait(se, tk) for se, tk, _ in RUNS}


def grid() -> list[dict]:
    jobs = [dict(fsw.BASELINE)] + fsw.jobs_grid()
    return jobs


def write_rows(rows: list[dict], path: Path) -> None:
    keys = [k for k in rows[0] if not k.startswith("_")]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.5g}" if isinstance(r[k], float) else r[k]) for k in keys})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sign = AXLE_SIGN
    jobs = grid()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(sign,)) as pool:
        rows = list(pool.map(run_condition, jobs, chunksize=2))
    write_rows(rows, args.out_dir / "grid.csv")
    hw_summary = {f"{se}/{tk}": {k: v for k, v in g.items() if not k.endswith("_cycle")}
                  for (se, tk), g in _HW.items()}
    (args.out_dir / "hardware.json").write_text(json.dumps({"axle_sign": sign, "takes": hw_summary}, indent=2))
    print("wrote", args.out_dir / "grid.csv", len(rows))


if __name__ == "__main__":
    main()
