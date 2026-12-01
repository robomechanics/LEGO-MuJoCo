#!/usr/bin/env python3
"""Figure: contact softness sweep (contact_sweep.py) vs. hardware, per session.

One dot per contact condition that walked >= MIN_WALK of the 19 logs, at its solref
timeconst (x, jittered by dampratio). Speed is the per-take sim/hardware ratio times the
session's hardware mean. Dashed lines = hardware session means. Hollow markers = the
very soft corner (timeconst >= 0.05 with dmin <= 0.7), where feet sink 1-10 cm.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))

import numpy as np

GRID = Path("data/sweeps/contact_softness/grid.csv")
OUT = Path("data/sweeps/contact_softness/softness_vs_hardware.png")
MIN_WALK = 15
HW = {  # session means from gait_compare._HW (19 takes)
    "40amp": {"v_fwd": 0.0678, "roll_amp": 14.6, "pitch_amp": 8.84, "yaw_amp": 22.4},
    "43amp": {"v_fwd": 0.0905, "roll_amp": 13.6, "pitch_amp": 10.1, "yaw_amp": 25.1},
    "45amp": {"v_fwd": 0.200, "roll_amp": 11.5, "pitch_amp": 10.9, "yaw_amp": 27.4},
}
METRICS = (("v_fwd", "Forward speed", "m/s"), ("roll_amp", "Roll amplitude", "deg"),
           ("pitch_amp", "Pitch amplitude", "deg"), ("yaw_amp", "Yaw amplitude", "deg"))
COLORS = {"40amp": "#2a78d6", "43amp": "#eb6834", "45amp": "#1baf7a"}
DR_JITTER = {0.5: 0.90, 1.0: 0.96, 2.0: 1.04, 4.0: 1.10}


def main() -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(GRID.open())]
    base, grid = rows[0], rows[1:]
    walk = [r for r in grid if 19 - round(19 * r["fall_frac"]) >= MIN_WALK]

    ink, muted, surf = "#0b0b0b", "#52514e", "#fcfcfb"
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df", "font.size": 10,
    })
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2))
    for ax, (key, title, unit) in zip(axes, METRICS):
        for se, col in COLORS.items():
            for r in walk:
                val = r[f"{se}_v_ratio"] * HW[se]["v_fwd"] if key == "v_fwd" else r[f"{se}_{key}"]
                if not np.isfinite(val):
                    continue
                sink = r["tc"] >= 0.05 and r["dmin"] <= 0.7
                ax.plot(r["tc"] * DR_JITTER[r["dr"]], val, "o", ms=5, alpha=0.55,
                        mfc="none" if sink else col, mec=col, mew=1.2)
            ax.axhline(HW[se][key], color=col, lw=2, ls="--", label=f"{se[:2]}° hardware")
            bval = base[f"{se}_v_ratio"] * HW[se]["v_fwd"] if key == "v_fwd" else base[f"{se}_{key}"]
            ax.plot(0.02, bval, "*", color=col, ms=14, mec=ink, mew=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.004, 0.008, 0.012, 0.02, 0.03, 0.05, 0.08], ["4", "8", "12", "20", "30", "50", "80"])
        ax.minorticks_off()
        ax.set_xlabel("Contact timeconst (ms)  ← stiffer · softer →")
        ax.set_ylabel(unit)
        ax.set_ylim(0, None)
        ax.set_title(title, loc="left", color=ink)
        ax.grid(True, axis="y")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(
        f"Contact softness sweep: {len(walk)} of {len(grid)} conditions walked ≥{MIN_WALK}/19 logs "
        "(dots, colored by session; filled = sim, dashed = hardware mean, ★ = current model)\n"
        "Sweep: timeconst 4-80 ms × dampratio 0.5-4 × 5 solimp profiles × μ 0.6/1/2. "
        "Hollow = very soft corner, feet sink 1-10 cm.",
        x=0.01, ha="left", color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT, dpi=140, facecolor=surf)
    print("wrote", OUT, len(walk), "conditions")


if __name__ == "__main__":
    main()
