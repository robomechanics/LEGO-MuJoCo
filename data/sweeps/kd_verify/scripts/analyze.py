#!/usr/bin/env python3
"""Summary table + outcome figure for kd_verify results.csv.  Usage: analyze.py <run_dir> [title_suffix]"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "mpl"))
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import minidf as pd

run = Path(sys.argv[1])
suffix = sys.argv[2] if len(sys.argv) > 2 else ""
df = pd.read_csv(run / "results.csv")
AMPS = [40.0, 43.0, 45.0, 47.0]
KDS = [8.2, 5.0, 3.2]

# ---- summary table -----------------------------------------------------------
lines = ["| Amp (°) | " + " | ".join(f"Kd = {k:g}" for k in KDS) + " |",
         "|---|" + "---|" * len(KDS)]
for a in AMPS:
    cells = []
    for k in KDS:
        g = df[(df.amp_deg == a) & (df.Kd == k)]
        n = len(g)
        parts = []
        for o in ("WALK", "STAND", "FALL", "NAN", "CRASH"):
            c = int((g.outcome == o).sum())
            if c:
                parts.append(f"{c}/{n} {o}")
        w = g[g.outcome == "WALK"]
        if len(w):
            parts[0] += f", {w.mean_fwd_vel_steady_mps.mean():.2f} m/s"
        f = g[g.outcome == "FALL"]
        if len(f):
            parts[-1 if parts[-1].endswith("FALL") else 0] += (
                f" (t_fall {f.time_to_fall_s.min():.1f}–{f.time_to_fall_s.max():.1f} s)")
        nom = g[g.perturb_id == 0].outcome.iloc[0]
        cells.append("; ".join(parts) + f" · nominal={nom}")
    lines.append(f"| {a:g} | " + " | ".join(cells) + " |")
table = "\n".join(lines)
(run / "summary_table.md").write_text(table + "\n")
print(table)

# ---- figure ------------------------------------------------------------------
STYLE = {  # colorblind-safe: color AND shape both carry the outcome
    "WALK": dict(marker="o", color="#2a78d6", label="WALK"),
    "STAND": dict(marker="s", color="#8a8a86", label="STAND (no fall, < 0.2 m)"),
    "FALL": dict(marker="X", color="#eb6834", label="FALL"),
    "NAN": dict(marker="D", color="#6250d6", label="NaN / crash"),
    "CRASH": dict(marker="D", color="#6250d6", label="NaN / crash"),
}
rows = [f"Sim  Kd = {k:g}" for k in KDS] + ["Hardware"]
fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
ink, muted = "#2b2b2a", "#6b6b68"
dx = 0.13  # spacing of the 6 run markers within a cell
X = {a: i for i, a in enumerate(AMPS)}  # categorical (evenly spaced) amplitude positions
for yi, k in enumerate(KDS):
    y = len(rows) - 1 - yi
    for a in AMPS:
        g = df[(df.amp_deg == a) & (df.Kd == k)].sort_values("perturb_id")
        xs = X[a] + (np.arange(len(g)) - (len(g) - 1) / 2) * dx
        for x, (_, r) in zip(xs, g.iterrows()):
            st = STYLE[r.outcome]
            ax.scatter(x, y, marker=st["marker"], s=70, color=st["color"],
                       edgecolor="white", linewidth=1.0, zorder=3)
        if len(g):  # ring the nominal run
            ax.scatter(xs[0], y, marker="o", s=190, facecolor="none", edgecolor=ink, linewidth=0.9, zorder=2)
        nw = int((g.outcome == "WALK").sum())
        ax.text(X[a], y - 0.30, f"{nw}/{len(g)} walk", ha="center", va="top", fontsize=7.5, color=muted)
# hardware row (from the paper; no per-trial counts given at 40/43/45)
y = 0
for a in (40.0, 43.0, 45.0):
    ax.scatter(X[a], y, marker="o", s=90, color=STYLE["WALK"]["color"], edgecolor="white", linewidth=1.0, zorder=3)
    ax.text(X[a], y - 0.30, "walked", ha="center", va="top", fontsize=7.5, color=muted)
ax.scatter(X[47.0], y, marker="o", s=90, facecolor="white", edgecolor=ink, linewidth=1.4, zorder=3)
ax.text(X[47.0], y - 0.30, "0/6 walked", ha="center", va="top", fontsize=7.5, color=muted)

ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rows[::-1], color=ink)
ax.set_xticks(range(len(AMPS)))
ax.set_xticklabels([f"{a:g}°" for a in AMPS], color=ink)
ax.set_xlim(-0.5, len(AMPS) - 0.5)
ax.set_ylim(-0.75, len(rows) - 0.45)
ax.axhline(0.5, color="#d6d6d2", lw=0.8)
ax.set_xlabel("Commanded hip amplitude", color=ink)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#b5b5b0")
ax.tick_params(length=0)
ax.set_title("Gait outcome vs. hip amplitude and hip damping Kd" + suffix, loc="left", fontsize=11, color=ink, pad=18)
ax.text(0, 1.02, "Each sim cell: 6 runs (ringed = nominal start, then perturbations p1–p5); Kp 29.1, 0.53 Hz",
        transform=ax.transAxes, fontsize=7.5, color=muted)
from matplotlib.lines import Line2D
handles = [Line2D([], [], ls="", marker=STYLE[o]["marker"], color=STYLE[o]["color"], markersize=8,
                  markeredgecolor="white", label=STYLE[o]["label"]) for o in ("WALK", "STAND", "FALL")]
if df.outcome.isin(["NAN", "CRASH"]).any():
    handles.append(Line2D([], [], ls="", marker="D", color=STYLE["NAN"]["color"], markersize=8, label="NaN / crash"))
handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=ink,
                      markersize=8, label="Hardware: did not walk"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(handles),
          frameon=False, fontsize=8, handletextpad=0.3, columnspacing=1.2)
fig.tight_layout()
fig.savefig(run / "outcome_vs_amp_kd.png", facecolor="white")
print("wrote", run / "outcome_vs_amp_kd.png")
