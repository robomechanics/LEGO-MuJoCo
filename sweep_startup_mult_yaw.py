#!/usr/bin/env python3
"""Sweep start_amp_mult × start_freq_mult for transient yaw.

Uses the current closed-loop parameters from test_sim_closedloop.py and holds
everything else fixed. Each cell is a 20 s trial:

  - fall                 → gray
  - survived, >3 steps   → light gray (less heading change) to dark gray (more)
  - survived, ≤3 steps   → white (did not walk)

Yaw is not a wall-clock snapshot. After the startup half-cycle ends,
heading is averaged over one full steady-state gait period so every cell
is compared at the same gait phase.

A second plot colors the same walked cells by XY displacement over the
full 20 s trial (start pose to end pose). Falls stay gray.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import mujoco
import numpy as np

import test_sim_sweep as sweep

# ── Match test_sim_closedloop.py ──────────────────────────────────────────────
KP = 29.1
KD = 8.2
FREQ_HZ = 0.524
LEG_AMP_DEG = 45.0
T_WAIT = 3.0
FOOT_X = 0.004
FOOT_Y = -0.023
USE_RAMP = False
RAMP_TIME = 2.0
CMD_DELAY_STEPS = 1
STARTUP_SETTLE_S = 8.0
STARTUP_SETTLE_AVG_S = 2.0
STARTUP_SETTLE_KP = 45.0
STARTUP_SETTLE_KD = 7.0
CLOSEDLOOP_START_AMP_MULT = 1.31
CLOSEDLOOP_START_FREQ_MULT = 1.93

MODEL_XML = Path("Bigfoot/scene.xml")
DEFAULT_CSV = Path("data/sweeps/startup_mult_yaw_results.csv")
DEFAULT_PNG = Path("data/sweeps/startup_mult_yaw.png")
DEFAULT_DISTANCE_PNG = Path("data/sweeps/startup_mult_distance.png")
DEFAULT_JSON = Path("data/sweeps/startup_mult_yaw_summary.json")

DURATION_S = 20.0
YAW_PERIODS = 1.0
MIN_STEPS = 3
MULT_MIN = 1.0
MULT_MAX = 2.5
MULT_STEP = 0.01

FALL_RGB = np.array([0.08, 0.08, 0.08], dtype=float)
WHITE_RGB = np.array([1.0, 1.0, 1.0], dtype=float)
YAW_CMAP_COLORS = ("#f2f2f2", "#b0b0b0", "#7d7d7d", "#4e4e4e", "#2a2a2a")

CSV_FIELDS = (
    "Start_Amp_Mult",
    "Start_Freq_Mult",
    "Fell",
    "Walked",
    "Survival_Time_s",
    "Alternating_Steps",
    "Yaw_0_Deg",
    "Startup_End_s",
    "Yaw_Window_End_s",
    "Yaw_Mean_Deg",
    "Yaw_Delta_Deg",
    "Abs_Yaw_Deg",
    "Distance_Traversed",
    "Forward_Progress",
)

_WORKER: "_Worker | None" = None


def mult_grid(lo: float, hi: float, step: float) -> np.ndarray:
    n = int(round((hi - lo) / step)) + 1
    return np.round(np.linspace(lo, hi, n), 4)


def wrapped_delta_deg(a_deg: float, b_deg: float) -> float:
    """Signed shortest yaw change from a to b, degrees."""
    return float(((b_deg - a_deg + 180.0) % 360.0) - 180.0)


def motor_yaw_deg(ctx: sweep.SimulationContext) -> float:
    return float(np.rad2deg(sweep.quat_to_rpy(ctx.data.xquat[ctx.torso_body_id])[2]))


def startup_end_s(start_freq_mult: float, hip_omega: float) -> float:
    """Wall time when the startup half-cycle hands off to steady gait."""
    w1 = hip_omega * float(start_freq_mult)
    if abs(w1) < 1e-12:
        raise ValueError(f"start_freq_mult produced zero startup omega: {start_freq_mult}")
    return T_WAIT + float(np.pi / w1)


def mean_unwrapped_yaw_deg(yaws_deg: list[float]) -> float:
    arr = np.deg2rad(np.asarray(yaws_deg, dtype=float))
    return float(np.rad2deg(np.mean(np.unwrap(arr))))


def pair_key(amp_mult: float, freq_mult: float) -> tuple[float, float]:
    return (round(float(amp_mult), 4), round(float(freq_mult), 4))


@dataclass
class _Worker:
    ctx: sweep.SimulationContext
    spawn_qpos: np.ndarray
    spawn_qvel: np.ndarray
    hip_omega: float
    leg_amp_rad: float
    duration_s: float
    yaw_periods: float
    min_steps: int

    def restore_spawn(self) -> None:
        mujoco.mj_resetData(self.ctx.model, self.ctx.data)
        self.ctx.data.qpos[:] = self.spawn_qpos
        self.ctx.data.qvel[:] = self.spawn_qvel
        self.ctx.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.ctx.model, self.ctx.data)

    def run(self, start_amp_mult: float, start_freq_mult: float) -> dict:
        ctx = self.ctx
        self.restore_spawn()

        cmd_buffer = [0.0] * CMD_DELAY_STEPS
        max_steps = int(self.duration_s / ctx.model.opt.timestep)
        dt = float(ctx.model.opt.timestep)
        fall_state = {"tilt_hold_s": 0.0}
        fell = False

        yaw0 = motor_yaw_deg(ctx)
        t_startup_end = startup_end_s(start_freq_mult, self.hip_omega)
        t_window_end = t_startup_end + self.yaw_periods * (2.0 * np.pi / self.hip_omega)
        yaw_window: list[float] = []
        start_xy = ctx.data.xpos[ctx.torso_body_id][:2].copy()
        start_forward_xy, _ = sweep.get_heading_axes(ctx.data.xmat[ctx.torso_body_id])

        right_geom_ids = ctx.foot_collision_geom_ids["right"]
        left_geom_ids = ctx.foot_collision_geom_ids["left"]
        right_in_contact, left_in_contact = sweep.collect_foot_contact_flags(
            ctx.data, right_geom_ids, left_geom_ids
        )
        landing_sequence: list[str] = []
        foot_metrics = {}
        for side, geom_ids in (("right", right_geom_ids), ("left", left_geom_ids)):
            foot_center = sweep.get_mean_geom_position(ctx.data, geom_ids)
            foot_metrics[side] = {
                "geom_ids": geom_ids,
                "baseline_z": float(foot_center[2]),
                "prev_contact": right_in_contact if side == "right" else left_in_contact,
                "current_air_max_clearance": 0.0,
            }

        def update_steps() -> None:
            right_now, left_now = sweep.collect_foot_contact_flags(
                ctx.data, right_geom_ids, left_geom_ids
            )
            contact_flags = {"right": right_now, "left": left_now}
            for side, metrics in foot_metrics.items():
                foot_center = sweep.get_mean_geom_position(ctx.data, metrics["geom_ids"])
                clearance = float(foot_center[2] - metrics["baseline_z"])
                in_contact = contact_flags[side]
                if not in_contact:
                    metrics["current_air_max_clearance"] = max(
                        metrics["current_air_max_clearance"], clearance
                    )
                elif not metrics["prev_contact"]:
                    if metrics["current_air_max_clearance"] >= sweep.MIN_SWING_CLEARANCE:
                        landing_sequence.append(side)
                    metrics["current_air_max_clearance"] = 0.0
                metrics["prev_contact"] = in_contact

        for step_idx in range(1, max_steps + 1):
            t = ctx.data.time
            target_pos, target_vel = sweep.calculate_sine_reference(
                t, self.hip_omega, self.leg_amp_rad, start_amp_mult, start_freq_mult
            )
            current_pos = ctx.data.qpos[ctx.qpos_idx]
            current_vel = ctx.data.qvel[ctx.qvel_idx]
            ramp = min(1.0, t / RAMP_TIME) if USE_RAMP and RAMP_TIME > 0 else 1.0
            tau = KP * ramp * (target_pos - current_pos) + KD * ramp * (target_vel - current_vel)
            cmd_buffer.append(tau)
            ctx.data.ctrl[0] = sweep.hip_ctrl(ctx.model, cmd_buffer.pop(0), current_vel)
            mujoco.mj_step(ctx.model, ctx.data)

            t_after = ctx.data.time
            if t_startup_end <= t_after <= t_window_end:
                yaw_window.append(motor_yaw_deg(ctx))

            if (step_idx % sweep.ANALYSIS_STRIDE) == 0:
                update_steps()

            if sweep.check_has_fallen(ctx, fall_state=fall_state, dt=dt):
                if (step_idx % sweep.ANALYSIS_STRIDE) != 0:
                    update_steps()
                fell = True
                break

        if not fell and (max_steps % sweep.ANALYSIS_STRIDE) != 0:
            update_steps()

        alternating_steps = sum(
            1
            for previous, current in zip(landing_sequence, landing_sequence[1:])
            if current != previous
        )
        walked = (not fell) and alternating_steps > self.min_steps
        window_complete = (not fell) and bool(yaw_window) and ctx.data.time >= t_window_end - dt
        if window_complete:
            yaw_mean = mean_unwrapped_yaw_deg(yaw_window)
            yaw_delta = wrapped_delta_deg(yaw0, yaw_mean)
        else:
            yaw_mean = float("nan")
            yaw_delta = float("nan")

        final_xy = ctx.data.xpos[ctx.torso_body_id][:2].copy()
        displacement_xy = final_xy - start_xy
        distance = float(np.linalg.norm(displacement_xy))
        forward = float(np.dot(displacement_xy, start_forward_xy))

        return {
            "Start_Amp_Mult": float(start_amp_mult),
            "Start_Freq_Mult": float(start_freq_mult),
            "Fell": bool(fell),
            "Walked": bool(walked),
            "Survival_Time_s": float(ctx.data.time),
            "Alternating_Steps": int(alternating_steps),
            "Yaw_0_Deg": float(yaw0),
            "Startup_End_s": float(t_startup_end),
            "Yaw_Window_End_s": float(t_window_end),
            "Yaw_Mean_Deg": yaw_mean,
            "Yaw_Delta_Deg": yaw_delta,
            "Abs_Yaw_Deg": float(abs(yaw_delta)) if np.isfinite(yaw_delta) else float("nan"),
            "Distance_Traversed": distance,
            "Forward_Progress": forward,
        }


def _init_worker(model_xml: str, duration_s: float, yaw_periods: float, min_steps: int) -> None:
    global _WORKER
    # calculate_sine_reference reads module-level T_WAIT.
    sweep.T_WAIT = T_WAIT
    ctx = sweep.load_simulation(model_xml)
    sweep.apply_foot_offsets(ctx, FOOT_X, FOOT_Y)
    sweep.settle_spawn_orientation(
        ctx,
        settle_s=STARTUP_SETTLE_S,
        avg_window_s=STARTUP_SETTLE_AVG_S,
        kp=STARTUP_SETTLE_KP,
        kd=STARTUP_SETTLE_KD,
    )
    _WORKER = _Worker(
        ctx=ctx,
        spawn_qpos=ctx.data.qpos.copy(),
        spawn_qvel=ctx.data.qvel.copy(),
        hip_omega=FREQ_HZ * 2.0 * np.pi,
        leg_amp_rad=float(np.deg2rad(LEG_AMP_DEG)),
        duration_s=duration_s,
        yaw_periods=yaw_periods,
        min_steps=min_steps,
    )


def _eval_chunk(pairs: list[tuple[float, float]]) -> list[dict]:
    if _WORKER is None:
        raise RuntimeError("Worker was not initialized.")
    return [_WORKER.run(amp, freq) for amp, freq in pairs]


def chunk_pairs(pairs: list[tuple[float, float]], n_chunks: int) -> list[list[tuple[float, float]]]:
    n_chunks = max(1, min(n_chunks, len(pairs)))
    size, extra = divmod(len(pairs), n_chunks)
    chunks: list[list[tuple[float, float]]] = []
    start = 0
    for i in range(n_chunks):
        end = start + size + (1 if i < extra else 0)
        if end > start:
            chunks.append(pairs[start:end])
        start = end
    return chunks


def load_completed(csv_path: Path) -> dict[tuple[float, float], dict]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return {}
    done: dict[tuple[float, float], dict] = {}
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        if "Distance_Traversed" not in fields or "Abs_Yaw_Deg" not in fields:
            raise SystemExit(
                f"{csv_path} is missing Distance_Traversed / Abs_Yaw_Deg. Re-run with --overwrite."
            )
        for row in reader:
            key = pair_key(float(row["Start_Amp_Mult"]), float(row["Start_Freq_Mult"]))
            done[key] = {
                "Start_Amp_Mult": float(row["Start_Amp_Mult"]),
                "Start_Freq_Mult": float(row["Start_Freq_Mult"]),
                "Fell": str(row["Fell"]).strip().lower() in {"1", "true", "yes"},
                "Walked": str(row["Walked"]).strip().lower() in {"1", "true", "yes"},
                "Survival_Time_s": float(row["Survival_Time_s"]),
                "Alternating_Steps": int(float(row["Alternating_Steps"])),
                "Yaw_0_Deg": float(row["Yaw_0_Deg"]),
                "Startup_End_s": float(row["Startup_End_s"]),
                "Yaw_Window_End_s": float(row["Yaw_Window_End_s"]),
                "Yaw_Mean_Deg": float(row["Yaw_Mean_Deg"]),
                "Yaw_Delta_Deg": float(row["Yaw_Delta_Deg"]),
                "Abs_Yaw_Deg": float(row["Abs_Yaw_Deg"]),
                "Distance_Traversed": float(row["Distance_Traversed"]),
                "Forward_Progress": float(row["Forward_Progress"]),
            }
    return done


def append_rows(rows: list[dict], csv_path: Path) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        if write_header:
            writer.writeheader()
        writer.writerows({key: row[key] for key in CSV_FIELDS} for row in rows)


def yaw_colormap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("startup_yaw", YAW_CMAP_COLORS)


def build_rgb(
    amp_vals: np.ndarray,
    freq_vals: np.ndarray,
    rows: list[dict],
    value_key: str,
    *,
    invert: bool = False,
) -> tuple[np.ndarray, float, float, int, int, int]:
    from matplotlib.colors import Normalize

    lookup = {
        pair_key(row["Start_Amp_Mult"], row["Start_Freq_Mult"]): row for row in rows
    }
    n_amp = len(amp_vals)
    n_freq = len(freq_vals)
    values = np.full((n_freq, n_amp), np.nan)
    fell = np.zeros((n_freq, n_amp), dtype=bool)
    walked = np.zeros((n_freq, n_amp), dtype=bool)

    for iy, freq in enumerate(freq_vals):
        for ix, amp in enumerate(amp_vals):
            row = lookup.get(pair_key(amp, freq))
            if row is None:
                continue
            fell[iy, ix] = bool(row["Fell"])
            walked[iy, ix] = bool(row["Walked"])
            raw = float(row[value_key])
            if walked[iy, ix] and np.isfinite(raw):
                values[iy, ix] = raw

    valid = values[np.isfinite(values)]
    if len(valid) == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin = float(np.min(valid))
        vmax = float(np.max(valid))
        if vmax - vmin < 1e-6:
            vmax = vmin + 1.0

    cmap = yaw_colormap().reversed() if invert else yaw_colormap()
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    rgb = np.ones((n_freq, n_amp, 3), dtype=float)
    finite = np.isfinite(values)
    rgb[finite] = cmap(norm(values[finite]))[:, :3]
    rgb[fell] = FALL_RGB
    rgb[~fell & ~walked] = WHITE_RGB
    return (
        rgb,
        vmin,
        vmax,
        int(np.count_nonzero(fell)),
        int(np.count_nonzero(walked)),
        int(np.count_nonzero(~fell & ~walked)),
    )


def _save_heatmap(
    rows: list[dict],
    amp_vals: np.ndarray,
    freq_vals: np.ndarray,
    out_path: Path,
    *,
    value_key: str,
    invert: bool,
    title: str,
    cbar_label: str,
    low_label: str,
    high_label: str,
) -> tuple[np.ndarray, float, float, int, int, int]:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    rgb, vmin, vmax, n_fell, n_walked, n_idle = build_rgb(
        amp_vals, freq_vals, rows, value_key, invert=invert
    )
    step_amp = float(amp_vals[1] - amp_vals[0]) if len(amp_vals) > 1 else MULT_STEP
    step_freq = float(freq_vals[1] - freq_vals[0]) if len(freq_vals) > 1 else MULT_STEP
    extent = (
        float(amp_vals[0] - 0.5 * step_amp),
        float(amp_vals[-1] + 0.5 * step_amp),
        float(freq_vals[0] - 0.5 * step_freq),
        float(freq_vals[-1] + 0.5 * step_freq),
    )
    cmap = yaw_colormap().reversed() if invert else yaw_colormap()

    fig, ax = plt.subplots(figsize=(9.2, 8.2))
    ax.imshow(
        rgb,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        aspect="equal",
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=11)

    ax.scatter(
        [CLOSEDLOOP_START_AMP_MULT],
        [CLOSEDLOOP_START_FREQ_MULT],
        s=70,
        facecolors="none",
        edgecolors="black",
        linewidths=1.6,
        zorder=5,
        label="closed-loop now",
    )
    ax.set_xlabel("start_amp_mult")
    ax.set_ylabel("start_freq_mult")
    ax.set_title(title)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.legend(
        handles=[
            Patch(facecolor=YAW_CMAP_COLORS[0], edgecolor="none", label=low_label),
            Patch(facecolor=YAW_CMAP_COLORS[-1], edgecolor="none", label=high_label),
            Patch(facecolor=FALL_RGB, edgecolor="none", label="fell"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="none",
                markeredgecolor="black",
                markersize=8,
                label="closed-loop now",
            ),
        ],
        loc="upper right",
        framealpha=0.92,
        fontsize=8,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return rgb, vmin, vmax, n_fell, n_walked, n_idle


def plot_sweep(
    rows: list[dict],
    amp_vals: np.ndarray,
    freq_vals: np.ndarray,
    out_path: Path,
    distance_path: Path | None = None,
) -> dict:
    _, vmin, vmax, n_fell, n_walked, n_idle = _save_heatmap(
        rows,
        amp_vals,
        freq_vals,
        out_path,
        value_key="Abs_Yaw_Deg",
        invert=False,
        title="Startup multiplier sweep — phase-matched yaw",
        cbar_label="|mean yaw after startup| (deg)",
        low_label="less yaw",
        high_label="more yaw",
    )

    walked_rows = [row for row in rows if row["Walked"] and np.isfinite(row["Abs_Yaw_Deg"])]
    best = min(walked_rows, key=lambda row: row["Abs_Yaw_Deg"]) if walked_rows else None
    distance_rows = [
        row for row in rows if row["Walked"] and np.isfinite(row.get("Distance_Traversed", float("nan")))
    ]
    farthest = max(distance_rows, key=lambda row: row["Distance_Traversed"]) if distance_rows else None

    summary = {
        "n_trials": len(rows),
        "n_fell": n_fell,
        "n_walked": n_walked,
        "n_survived_no_walk": n_idle,
        "yaw_vmin_deg": vmin,
        "yaw_vmax_deg": vmax,
        "plot": str(out_path),
        "best_low_yaw": None
        if best is None
        else {
            "start_amp_mult": best["Start_Amp_Mult"],
            "start_freq_mult": best["Start_Freq_Mult"],
            "abs_yaw_deg": best["Abs_Yaw_Deg"],
            "yaw_delta_deg": best["Yaw_Delta_Deg"],
            "alternating_steps": best["Alternating_Steps"],
            "distance_m": best.get("Distance_Traversed"),
        },
    }

    if distance_path is not None:
        _, dmin, dmax, _, _, _ = _save_heatmap(
            rows,
            amp_vals,
            freq_vals,
            distance_path,
            value_key="Distance_Traversed",
            invert=True,
            title="Startup multiplier sweep — 20 s distance",
            cbar_label="XY distance over 20 s (m)",
            low_label="farther",
            high_label="shorter",
        )
        summary.update(
            {
                "distance_plot": str(distance_path),
                "distance_vmin_m": dmin,
                "distance_vmax_m": dmax,
                "best_far": None
                if farthest is None
                else {
                    "start_amp_mult": farthest["Start_Amp_Mult"],
                    "start_freq_mult": farthest["Start_Freq_Mult"],
                    "distance_m": farthest["Distance_Traversed"],
                    "forward_m": farthest["Forward_Progress"],
                    "abs_yaw_deg": farthest.get("Abs_Yaw_Deg"),
                    "alternating_steps": farthest["Alternating_Steps"],
                },
            }
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min", type=float, default=MULT_MIN, dest="mult_min")
    parser.add_argument("--max", type=float, default=MULT_MAX, dest="mult_max")
    parser.add_argument("--step", type=float, default=MULT_STEP)
    parser.add_argument("--duration", type=float, default=DURATION_S)
    parser.add_argument(
        "--yaw-periods",
        type=float,
        default=YAW_PERIODS,
        help="Steady-state gait periods after startup over which to average yaw.",
    )
    parser.add_argument(
        "--min-steps",
        type=int,
        default=MIN_STEPS,
        help="Need more than this many alternating steps to count as a walk.",
    )
    parser.add_argument("--workers", type=int, default=0, help="0 = cpu_count().")
    parser.add_argument("--model-xml", type=Path, default=MODEL_XML)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--distance-plot", type=Path, default=DEFAULT_DISTANCE_PNG)
    parser.add_argument("--summary", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--overwrite", action="store_true", help="Ignore an existing CSV and rerun.")
    parser.add_argument("--plot-only", action="store_true", help="Rebuild the PNG from an existing CSV.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny 2×2 grid around the current closed-loop multipliers.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.mult_min = 1.30
        args.mult_max = 1.31
        args.step = 0.01
        amp_vals = np.array([1.30, 1.31])
        freq_vals = np.array([1.92, 1.93])
        args.csv = Path("data/sweeps/startup_mult_yaw_smoke.csv")
        args.plot = Path("data/sweeps/startup_mult_yaw_smoke.png")
        args.distance_plot = Path("data/sweeps/startup_mult_distance_smoke.png")
        args.summary = Path("data/sweeps/startup_mult_yaw_smoke.json")
    else:
        amp_vals = mult_grid(args.mult_min, args.mult_max, args.step)
        freq_vals = amp_vals.copy()

    pairs = [(float(amp), float(freq)) for freq in freq_vals for amp in amp_vals]
    if args.plot_only:
        rows = list(load_completed(args.csv).values())
        if not rows:
            raise SystemExit(f"No rows in {args.csv}")
        summary = plot_sweep(rows, amp_vals, freq_vals, args.plot, args.distance_plot)
        args.summary.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return

    if args.overwrite and args.csv.exists():
        args.csv.unlink()

    completed = load_completed(args.csv)
    todo = [pair for pair in pairs if pair_key(*pair) not in completed]
    n_workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(todo) if todo else 1))

    print(
        f"Startup-mult yaw sweep  amp,freq ∈ [{amp_vals[0]:.2f}, {amp_vals[-1]:.2f}] "
        f"step={args.step:.2f}  grid={len(amp_vals)}×{len(freq_vals)} "
        f"({len(pairs)} cells, {len(todo)} remaining)  "
        f"duration={args.duration:.1f}s  yaw={args.yaw_periods:.1f} period(s) after startup  "
        f"min_steps>{args.min_steps}  workers={n_workers}"
    )
    print(
        f"Fixed closed-loop params: amp={LEG_AMP_DEG:.1f}° freq={FREQ_HZ:.3f}Hz "
        f"Kp={KP:.1f} Kd={KD:.1f} fx={FOOT_X:.3f} fy={FOOT_Y:.3f} "
        f"sam0={CLOSEDLOOP_START_AMP_MULT:.2f} sfm0={CLOSEDLOOP_START_FREQ_MULT:.2f}"
    )

    if todo:
        n_chunks = max(n_workers, min(len(todo), n_workers * 8))
        chunks = chunk_pairs(todo, n_chunks)
        finished = 0
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(str(args.model_xml), args.duration, args.yaw_periods, args.min_steps),
        ) as pool:
            futures = {pool.submit(_eval_chunk, chunk): len(chunk) for chunk in chunks}
            for future in as_completed(futures):
                rows = future.result()
                append_rows(rows, args.csv)
                for row in rows:
                    completed[pair_key(row["Start_Amp_Mult"], row["Start_Freq_Mult"])] = row
                finished += len(rows)
                n_fell = sum(1 for row in rows if row["Fell"])
                n_walked = sum(1 for row in rows if row["Walked"])
                print(
                    f"[{finished:>6}/{len(todo)}] chunk {len(rows)}  "
                    f"walked={n_walked} fell={n_fell}  wrote {args.csv}",
                    flush=True,
                )

    ordered = [completed[pair_key(*pair)] for pair in pairs if pair_key(*pair) in completed]
    summary = plot_sweep(ordered, amp_vals, freq_vals, args.plot, args.distance_plot)
    summary.update(
        {
            "csv": str(args.csv),
            "amp_values": amp_vals.tolist(),
            "freq_values": freq_vals.tolist(),
            "step": args.step,
            "duration_s": args.duration,
            "yaw_periods": args.yaw_periods,
            "min_steps": args.min_steps,
            "fixed": {
                "Kp": KP,
                "Kd": KD,
                "amp_deg": LEG_AMP_DEG,
                "freq_hz": FREQ_HZ,
                "foot_x": FOOT_X,
                "foot_y": FOOT_Y,
                "t_wait": T_WAIT,
            },
        }
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    print(f"Saved plot → {args.plot}")
    if args.distance_plot:
        print(f"Saved distance plot → {args.distance_plot}")
    keys = ("n_trials", "n_fell", "n_walked", "n_survived_no_walk", "best_low_yaw", "best_far")
    print(json.dumps({k: summary[k] for k in keys if k in summary}, indent=2))


if __name__ == "__main__":
    import multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
