#!/usr/bin/env python3
"""Figures: hardware gait vs. sim friction conditions over the 40, 43 and 45 deg sessions.

Every condition replays each take's own motor log (gait_compare.RUNS, 19 takes) and is
compared with that take's mocap, using gait_compare's definitions.

  amplitude_trend.png   speed and roll/pitch/yaw amplitude per session: hardware takes
                        (dots) vs. each condition's mean over the takes it walked
  gait_cycles.png       mean stride cycles per session (rows) for hip/roll/pitch/yaw
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))
os.environ.setdefault("TEST_SIM_SWEEP_VERBOSE", "0")

import numpy as np

import friction_sweep as fsw
import gait_compare as gc
import replay_hw_timeseries as rh

AXLE_SIGN = gc.AXLE_SIGN
CONDITIONS = {
    "Baseline": fsw.BASELINE,
    "Recommended": dict(mu=2.0, condim=4, tors=0.04, roll=1e-4, hip_fl=1.5),
    "Low-μ (skating)": dict(mu=0.2, condim=6, tors=0.08, roll=0.01, hip_fl=1.5),
}
SESSION_AMP = {"40amp": 40, "43amp": 43, "45amp": 45}
METRICS = (("v_fwd", "Forward speed", "m/s"), ("roll_amp", "Roll amplitude", "deg"),
           ("pitch_amp", "Pitch amplitude", "deg"), ("yaw_amp", "Yaw amplitude", "deg"))


def run(name: str) -> dict:
    gc._init(AXLE_SIGN)
    ctx, spawn = rh.make_ctx(lambda m: fsw.apply_friction(m, **CONDITIONS[name]))
    return {(se, tk): gc.sim_gait(rh.run_trial(ctx, spawn, rh.log_reference(gc._LOGS[se, tk])), AXLE_SIGN)
            for se, tk, _ in gc.RUNS}


def walked(sim: dict, se: str) -> list[dict]:
    return [g for (s, _), g in sim.items() if s == se and not g["fell"] and g["n"] >= 3]


def fmt(c: dict) -> str:
    return f"μ {c['mu']:g}, condim {c['condim']}" + (f", torsion {c['tors']:g}" if c["condim"] >= 4 else "") + \
        (f", rolling {c['roll']:g}" if c["condim"] == 6 else "") + f", hip frictionloss {c['hip_fl']:g}"


def main() -> None:
    names = tuple(CONDITIONS)
    with ProcessPoolExecutor(len(names)) as pool:
        sims = dict(zip(names, pool.map(run, names)))
    make_figures(sims, "   ·   ".join(f"{n}: {fmt(c)}" for n, c in CONDITIONS.items()), gc.OUT_DIR)


def make_figures(sims: dict, legend_note: str, out_dir) -> None:
    """amplitude_trend.png and gait_cycles.png for {condition name: {(session, take): sim_gait}}."""
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    names = tuple(sims)
    hw = gc._HW
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    colors = dict(zip(names, ("#2a78d6", "#eb6834", "#1baf7a")))
    plt.rcParams.update({
        "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": grid, "font.size": 10,
    })

    # ── Figure 1: trend across sessions ──
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2))
    offs = dict(zip(names, (-0.45, 0.0, 0.45)))
    for ax, (key, title, unit) in zip(axes, METRICS):
        hx, hm = [], []
        for se, amp in SESSION_AMP.items():
            vals = [g[key] for (s, _), g in hw.items() if s == se]
            ax.plot(amp - 0.9 + np.linspace(-0.15, 0.15, len(vals)), vals, "o", color=ink, ms=6, mec=surf, mew=1)
            hx.append(amp - 0.9)
            hm.append(np.mean(vals))
        ax.plot(hx, hm, color=ink, lw=2, label="Hardware (dots = takes)")
        for n in names:
            xs, ms, labels = [], [], []
            for se, amp in SESSION_AMP.items():
                ok = walked(sims[n], se)
                total = sum(1 for s, _, _ in gc.RUNS if s == se)
                if ok:
                    xs.append(amp + offs[n])
                    ms.append(np.mean([g[key] for g in ok]))
                    labels.append(f"{len(ok)}/{total}")
            ax.plot(xs, ms, "s-", color=colors[n], lw=2, ms=8, mec=surf, mew=1.5, label=n)
            if key == "v_fwd":
                for x, m, lb in zip(xs, ms, labels):
                    ax.annotate(lb, (x, m), textcoords="offset points", xytext=(0, 8), ha="center",
                                fontsize=8, color=muted)
        ax.set_xticks(list(SESSION_AMP.values()), [f"{a}°" for a in SESSION_AMP.values()])
        ax.set_xlabel("Commanded hip amplitude (session)")
        ax.set_ylabel(unit)
        if key == "v_fwd":
            ax.axhline(0, color=muted, lw=0.8)  # below 0 = walks opposite to the hardware
        else:
            ax.set_ylim(0, None)
        ax.set_title(title, loc="left", color=ink)
        ax.grid(True, axis="y")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Bigfoot sim vs. hardware across sessions: each take's motor log replayed "
                 "(n/N above speed = takes the sim walked)\n" + legend_note,
                 x=0.01, ha="left", color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "amplitude_trend.png", dpi=140, facecolor=surf)
    plt.close(fig)

    # ── Figure 2: stride cycles per session ──
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), sharex=True)
    pct = gc.PHASE * 100
    for row, se in zip(axes, SESSION_AMP):
        for ax, key, title in zip(row, ("hip", "roll", "pitch", "yaw"), ("Hip angle", "Roll", "Pitch", "Yaw")):
            takes = [g for (s, _), g in hw.items() if s == se]
            for g in takes:
                ax.plot(pct, g[f"{key}_cycle"], color="#b8b7b0", lw=0.8)
            ax.plot(pct, np.mean([g[f"{key}_cycle"] for g in takes], axis=0), color=ink, lw=2.4,
                    label=f"Hardware ({len(takes)} takes)")
            for n in names:
                ok = walked(sims[n], se)
                if ok:
                    ax.plot(pct, np.mean([g[f"{key}_cycle"] for g in ok], axis=0), color=colors[n], lw=2,
                            label=f"{n} ({len(ok)}/{len(takes)} walked)")
            ax.set_title(f"{SESSION_AMP[se]}° · {title}", loc="left", color=ink)
            ax.grid(True)
            if key == "hip":
                ax.set_ylabel("deg" if row is axes[0] else "deg")
                ax.legend(frameon=False, fontsize=8, loc="lower left")
    for ax in axes[-1]:
        ax.set_xlabel("Stride (%), hip up-crossing to up-crossing")
    fig.suptitle("Mean stride cycles (roll/pitch/yaw detrended per stride)\n" + legend_note,
                 x=0.01, ha="left", color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "gait_cycles.png", dpi=130, facecolor=surf)
    plt.close(fig)

    for se in SESSION_AMP:
        h = [g for (s, _), g in hw.items() if s == se]
        print(f"{se} hardware    " + " ".join(f"{k}={np.mean([g[k] for g in h]):.3g}" for k, _, _ in METRICS))
        for n in names:
            ok = walked(sims[n], se)
            print(f"{se} {n:15s} walked {len(ok)}/{len(h)} " +
                  (" ".join(f"{k}={np.mean([g[k] for g in ok]):.3g}" for k, _, _ in METRICS) if ok else ""))
    print("wrote", out_dir / "amplitude_trend.png", out_dir / "gait_cycles.png")


if __name__ == "__main__":
    main()
