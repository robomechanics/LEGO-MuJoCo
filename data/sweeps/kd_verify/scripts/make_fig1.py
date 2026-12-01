#!/usr/bin/env python3
"""GRFP Figure 1: gait outcome grid from existing kd_verify results (no simulation).

Source: data/sweeps/kd_verify/supplementary_perturb_x0.1/results.csv
  p0 = nominal start (identical to p0 in the main results.csv), p1-p5 = small perturbations
  (+-0.05 deg hip, +-0.1 deg roll/pitch).
Columns: amp_deg, Kd, perturb_id, outcome_path_heading, net_yaw_deg.
"Turned" = |net_yaw_deg| > 90 (net heading change from gait onset to end of run).
"""
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "mpl"))
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / "data/sweeps/kd_verify/supplementary_perturb_x0.1/results.csv"
MAIN = REPO / "data/sweeps/kd_verify/results.csv"
OUT = REPO / "figures"
AMPS = (40.0, 43.0, 45.0, 47.0)
KDS = (8.2, 5.0, 3.2)
TURN_DEG = 90.0

ARIAL = Path("/mnt/c/Windows/Fonts/arial.ttf")
if ARIAL.exists():
    fm.fontManager.addfont(str(ARIAL))
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none",
})

BLUE, VERM, GRAY, INK = "#0072B2", "#D55E00", "#6E6E6E", "#222222"

# ---- load + checks -----------------------------------------------------------
rows = list(csv.DictReader(SRC.open()))
main_p0 = {(r["amp_deg"], r["Kd"]): r for r in csv.DictReader(MAIN.open()) if r["perturb_id"] == "0"}
cells = {}
problems = []
for a in AMPS:
    for k in KDS:
        g = sorted((r for r in rows if float(r["amp_deg"]) == a and float(r["Kd"]) == k),
                   key=lambda r: int(r["perturb_id"]))
        if [int(r["perturb_id"]) for r in g] != [0, 1, 2, 3, 4, 5]:
            problems.append(f"cell {a:g}/{k:g}: perturb ids {[r['perturb_id'] for r in g]}")
        for r in g:
            if r["outcome_path_heading"] not in ("WALK", "STAND", "FALL"):
                problems.append(f"{a:g}/{k:g} p{r['perturb_id']}: outcome {r['outcome_path_heading']!r}")
            r["turned"] = abs(float(r["net_yaw_deg"])) > TURN_DEG
        p0 = g[0]
        m = main_p0[(p0["amp_deg"], p0["Kd"])]
        if any(p0[c] != m[c] for c in ("outcome_path_heading", "net_yaw_deg", "fwd_progress_inst_heading_m")):
            problems.append(f"{a:g}/{k:g}: p0 differs between main and supplementary CSV")
        cells[(a, k)] = g

print("Problems:", problems or "none (12 cells x 6 runs, all outcomes valid, p0 matches main CSV)")
print("\nWALK counts (outcome_path_heading), runs p0 + small p1-p5")
print("| Kd | " + " | ".join(f"{a:g}°" for a in AMPS) + " | Total /24 |")
print("|---|" + "---|" * (len(AMPS) + 1))
for k in KDS:
    n = [sum(r["outcome_path_heading"] == "WALK" for r in cells[(a, k)]) for a in AMPS]
    print(f"| {k:g} | " + " | ".join(f"{x}/6" for x in n) + f" | {sum(n)}/24 |")
print("\nAll outcome counts per Kd (of 24):")
for k in KDS:
    rs = [r for a in AMPS for r in cells[(a, k)]]
    c = {o: sum(r["outcome_path_heading"] == o for r in rs) for o in ("WALK", "STAND", "FALL")}
    tw = sum(r["outcome_path_heading"] == "WALK" and r["turned"] for r in rs)
    print(f"  Kd {k:g}: {c}  | WALK runs with |net heading change| > 90°: {tw}")
print("\nRuns with |net heading change| > 90° (all outcomes):")
for (a, k), g in cells.items():
    for r in g:
        if r["turned"]:
            print(f"  {a:g}° Kd {k:g} p{r['perturb_id']}: {r['outcome_path_heading']}, net yaw {float(r['net_yaw_deg']):+.0f}°")

# ---- figure ------------------------------------------------------------------
W, H = 3.25, 1.6
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

label_w = 0.80          # left column for row labels (in)
col_w = (W - label_w - 0.03) / len(AMPS)
top_h, legend_h = 0.16, 0.17
row_h = (H - top_h - legend_h) / 4
ms = 3.4                # marker size (pt)
mew = 0.8
dx = 0.088              # spacing between the 6 run markers (in)

def cx(i):
    return label_w + (i + 0.5) * col_w

def row_y(j):  # j = 0 hardware (top) .. 3
    return H - top_h - (j + 0.5) * row_h

def draw(x, y, kind, size=ms):
    if kind == "WALK":
        ax.plot(x, y, "o", ms=size, mfc=BLUE, mec=BLUE, mew=mew)
    elif kind == "WALK_TURNED":
        ax.plot(x, y, "o", ms=size, mfc="white", mec=BLUE, mew=mew)
    elif kind == "FALL":
        ax.plot(x, y, "x", ms=size, mec=VERM, mew=mew + 0.1)
    elif kind == "STAND":
        ax.plot(x, y, "s", ms=size * 0.9, mfc="white", mec=GRAY, mew=mew)

for i, a in enumerate(AMPS):
    ax.text(cx(i), H - top_h / 2, f"{a:g}°", ha="center", va="center", color=INK)
ax.text(label_w - 0.05, H - top_h / 2, "Amplitude", ha="right", va="center", color=INK)

labels = ["Hardware", "Sim Kd 8.2", "Sim Kd 5 (driver limit)", "Sim Kd 3.2"]
for j, lab in enumerate(labels):
    lab = lab.replace(" (", "\n(")
    ax.text(label_w - 0.05, row_y(j), lab, ha="right", va="center", color=INK, linespacing=0.95)

# light separators between rows
for j in range(1, 4):
    y = H - top_h - j * row_h
    ax.plot([0.03, W - 0.03], [y, y], color="#E2E2E2", lw=0.4)

# hardware row
for i, a in enumerate(AMPS):
    x0 = cx(i) - col_w / 2 + 0.07
    if a < 47.0:
        draw(x0, row_y(0), "WALK")
        ax.text(x0 + 0.06, row_y(0), "walked,\nall trials", ha="left", va="center", color=INK, linespacing=0.95)
    else:
        draw(x0, row_y(0), "FALL")
        ax.text(x0 + 0.06, row_y(0), "0/6", ha="left", va="center", color=INK)

# sim rows: 1x6 per cell, nominal (p0) first
for j, k in enumerate(KDS, start=1):
    for i, a in enumerate(AMPS):
        g = cells[(a, k)]
        x0 = cx(i) - 2.5 * dx - 0.03
        for n, r in enumerate(g):
            # legend shows only Walk/Fall, so a STAND run would be unlabeled
            assert r["outcome_path_heading"] != "STAND", f"STAND run at {a:g}/{k:g} p{r['perturb_id']}"
            draw(x0 + n * dx, row_y(j), r["outcome_path_heading"])

# legend (one line)
ly = legend_h / 2
items = [("WALK", "Walk"), ("FALL", "Fall")]
x = 0.12
for kind, text in items:
    draw(x, ly, kind)
    t = ax.text(x + 0.06, ly, text, ha="left", va="center", color=INK)
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(ax.transData.inverted())
    x = bb.x1 + 0.13

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig1_kd_outcomes.pdf", facecolor="white")
fig.savefig(OUT / "fig1_kd_outcomes.png", dpi=600, facecolor="white")
print("\nwrote", OUT / "fig1_kd_outcomes.pdf", "and .png; font:",
      fm.findfont("Arial", fallback_to_default=False) if ARIAL.exists() else "Arial NOT FOUND")
