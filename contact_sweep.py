#!/usr/bin/env python3
"""Contact softness sweep, scored like gait_compare over all 19 hardware logs.

Knobs (set on every collision geom; with equal solmix MuJoCo averages a pair's values):
  tc, dr        solref = (timeconst s, dampratio): contact spring/damper. timeconst is
                clamped by MuJoCo at 2 * timestep = 0.004 s.
  dmin, dmax,   solimp impedance: dmin at zero penetration rising to dmax over width (m);
  width         lower impedance = softer, more compliant constraint.
Friction is held at a few levels (FRICTIONS) because softness can change which
friction survives.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import friction_sweep as fsw
import gait_compare as gc

AXLE_SIGN = gc.AXLE_SIGN
OUT_DIR = Path("data/sweeps/contact_softness")
FRICTIONS = (
    dict(mu=2.0, condim=4, tors=0.04, roll=1e-4, hip_fl=1.5),  # recommended from gait_compare
    dict(mu=1.0, condim=4, tors=0.04, roll=1e-4, hip_fl=1.5),
    dict(mu=0.6, condim=4, tors=0.04, roll=1e-4, hip_fl=1.5),
)
TCS = (0.004, 0.008, 0.012, 0.02, 0.03, 0.05, 0.08)
DRS = (0.5, 1.0, 2.0, 4.0)
IMPS = (  # (dmin, dmax, width); first = MuJoCo default
    (0.9, 0.95, 0.001),
    (0.5, 0.95, 0.001),
    (0.9, 0.99, 0.001),
    (0.9, 0.95, 0.01),
    (0.7, 0.9, 0.005),
)
BASELINE = dict(fsw.BASELINE, tc=0.02, dr=1.0, dmin=0.9, dmax=0.95, width=0.001)


def apply_contact(model, mu, condim, tors, roll, hip_fl, tc, dr, dmin, dmax, width) -> None:
    fsw.apply_friction(model, mu, condim, tors, roll, hip_fl)
    for g in range(model.ngeom):
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            model.geom_solref[g] = (tc, dr)
            model.geom_solimp[g] = (dmin, dmax, width, 0.5, 2.0)


def jobs_grid() -> list[dict]:
    return [
        dict(fr, tc=tc, dr=dr, dmin=imp[0], dmax=imp[1], width=imp[2])
        for fr, tc, dr, imp in itertools.product(FRICTIONS, TCS, DRS, IMPS)
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [BASELINE] + jobs_grid()
    run = functools.partial(gc.run_condition, apply=apply_contact)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=gc._init, initargs=(AXLE_SIGN,)) as pool:
        rows = list(pool.map(run, jobs, chunksize=2))
    gc.write_rows(rows, args.out_dir / "grid.csv")
    print("wrote", args.out_dir / "grid.csv", len(rows))


if __name__ == "__main__":
    main()
