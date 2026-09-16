#!/usr/bin/env python3
"""Plot sweep results as a simple 2D or 3D scatter plot."""

import argparse
import csv
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np


def available_font_name(preferred: str, fallback: str) -> str:
    try:
        font_manager.findfont(preferred, fallback_to_default=False)
        return preferred
    except ValueError:
        return fallback


plt.rcParams["font.family"] = available_font_name("Times New Roman", "Liberation Serif")

from sweep_axis_utils import (
    axis_percent_label,
    axis_short_label,
    infer_base,
    percentage_difference,
    resolve_sweep_axes,
    validate_sweep_columns,
)


ACTUAL_AXIS_VALUE_COLUMNS = {
    "curve_x": "Curve_X",
    "curve_y": "Curve_Y",
    "curve_z": "Curve_Z",
    "box_x": "Box_X",
    "box_y": "Box_Y",
    "box_z": "Box_Z",
}


COLORBAR_METRICS = {
    "distance": ("Distance_Traversed", "Distance Traversed (m)"),
    "velocity": ("Average_Distance_Velocity", "Average Velocity (m/s)"),
    "roll": ("Average_Abs_Roll_Deg", "Average Absolute Roll (deg)"),
    "pitch": ("Average_Abs_Pitch_Deg", "Average Absolute Pitch (deg)"),
}

REVERSED_COLORBAR_METRICS = {"roll", "pitch"}

AXIS_LABEL_FONT_SIZE = 39
TICK_LABEL_FONT_SIZE = 32
LEGEND_FONT_SIZE = 22
COLORBAR_LABEL_FONT_SIZE = 35
AXIS_LABEL_PAD = 20
COLORBAR_LABEL_PAD = 20
SAVEFIG_PAD_INCHES = 0.25


def default_input_csv() -> Path:
    recent_sweep_csv = Path("data/sweeps/grid_7x6/sweep_results.csv")
    if recent_sweep_csv.exists():
        return recent_sweep_csv
    return Path("sweep_results.csv")


def default_success_min_distance() -> float:
    return 0.0


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def load_rows(csv_path: Path, filter_min_distance: float | None = None) -> list[dict]:
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    try:
        validate_sweep_columns(fieldnames)
    except ValueError as exc:
        raise ValueError(
            f"{csv_path}: {exc}. "
            "Use the combined CSV produced by run_sweep.py."
        ) from exc

    if not rows:
        raise ValueError(f"{csv_path} has no data rows.")

    if filter_min_distance is not None:
        rows = [
            row for row in rows
            if float(row["Distance_Traversed"]) >= filter_min_distance
        ]
        if not rows:
            raise ValueError(
                f"{csv_path} has no rows with Distance_Traversed >= {filter_min_distance}."
            )

    return rows


def parse_axis_list(values: list[str] | None) -> list[str]:
    axes: list[str] = []
    for value in values or []:
        axes.extend(axis.strip() for axis in value.split(",") if axis.strip())
    return axes


def prompt_for_ignored_axes(axis_names: tuple[str, ...], already_ignored: set[str]) -> set[str]:
    ignored_axes = set(already_ignored)
    while len(axis_names) - len(ignored_axes) > 3:
        remaining = [axis_name for axis_name in axis_names if axis_name not in ignored_axes]
        required = len(remaining) - 3
        print("CSV has more than 3 sweep axes.", file=sys.stderr)
        print("Axes:", ", ".join(axis_names), file=sys.stderr)
        print(
            f"Enter at least {required} axis name(s) to ignore. "
            "Ignored axes are filtered to their default/base value.",
            file=sys.stderr,
        )
        response = input("Ignore axis/axes: ")
        selected = {axis.strip() for axis in response.split(",") if axis.strip()}
        invalid = selected - set(axis_names)
        if invalid:
            print(f"Unknown axis name(s): {', '.join(sorted(invalid))}", file=sys.stderr)
            continue
        ignored_axes.update(selected)
    return ignored_axes


def resolve_active_axes(axis_names: tuple[str, ...], ignored_axes: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ignored_set = set(ignored_axes)
    invalid = ignored_set - set(axis_names)
    if invalid:
        raise ValueError(f"Cannot ignore unknown sweep axis/axes: {', '.join(sorted(invalid))}")

    if len(axis_names) - len(ignored_set) > 3:
        if not sys.stdin.isatty():
            needed = len(axis_names) - 3
            raise ValueError(
                f"CSV has {len(axis_names)} sweep axes. Pass at least {needed} "
                "axis name(s) with --ignore-axis so only 2 or 3 axes remain."
            )
        ignored_set = prompt_for_ignored_axes(axis_names, ignored_set)

    active_axes = tuple(axis_name for axis_name in axis_names if axis_name not in ignored_set)
    if len(active_axes) not in {2, 3}:
        raise ValueError(
            f"Expected 2 or 3 active axes after filtering, got {len(active_axes)}: "
            f"{', '.join(active_axes) or 'none'}"
        )
    return active_axes, tuple(axis_name for axis_name in axis_names if axis_name in ignored_set)


def axis_column(axis_spec, axis_name: str) -> str:
    try:
        return axis_spec.value_columns[axis_spec.axis_names.index(axis_name)]
    except ValueError as exc:
        raise ValueError(f"Unknown sweep axis: {axis_name}") from exc


def row_axis_value(row: dict, axis_spec, axis_name: str) -> float:
    actual_column = ACTUAL_AXIS_VALUE_COLUMNS.get(axis_name)
    column = actual_column if actual_column in row else axis_column(axis_spec, axis_name)
    return float(row[column])


def numeric_values(rows: list[dict], column: str) -> list[float]:
    values = []
    for row in rows:
        try:
            value = float(row[column])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def filter_default_axis_values(rows: list[dict], axis_spec, ignored_axes: tuple[str, ...]) -> list[dict]:
    filtered_rows = rows
    for axis_name in ignored_axes:
        observed_values = []
        for row in filtered_rows:
            try:
                value = row_axis_value(row, axis_spec, axis_name)
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                observed_values.append(value)
        if not observed_values:
            raise ValueError(f"No finite values found for ignored axis {axis_name}.")

        base = infer_base(observed_values, axis_name)
        nearest_value = min(observed_values, key=lambda value: abs(value - base))
        tolerance = max(1e-9, abs(nearest_value) * 1e-6)
        before_count = len(filtered_rows)
        next_rows = []
        for row in filtered_rows:
            try:
                value = row_axis_value(row, axis_spec, axis_name)
            except (KeyError, TypeError, ValueError):
                continue
            if math.isclose(value, nearest_value, rel_tol=1e-6, abs_tol=tolerance):
                next_rows.append(row)
        filtered_rows = next_rows
        print(
            f"Ignored {axis_name}: kept default/base slice {nearest_value:g} "
            f"({before_count} -> {len(filtered_rows)} rows)."
        )

    if not filtered_rows:
        raise ValueError("No rows remain after filtering ignored axes to default/base values.")
    return filtered_rows


def axis_percent_values(rows: list[dict], axis_spec, axis_name: str) -> list[float]:
    values = []
    for row in rows:
        try:
            value = row_axis_value(row, axis_spec, axis_name)
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        raise ValueError(f"No finite values found for active axis {axis_name}.")
    base = infer_base(values, axis_name)
    return [percentage_difference(row_axis_value(row, axis_spec, axis_name), base) for row in rows]


def row_distance(row: dict) -> float:
    try:
        value = float(row["Distance_Traversed"])
    except (KeyError, TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def finite_row_value(row: dict, column: str) -> float:
    try:
        value = float(row[column])
    except (KeyError, TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def row_instantaneous_forward_progress(row: dict) -> float:
    return finite_row_value(row, "Instantaneous_Forward_Progress")


def row_instantaneous_forward_velocity(row: dict) -> float:
    progress = row_instantaneous_forward_progress(row)
    motion_time = finite_row_value(row, "Motion_Time")
    if not math.isfinite(progress) or not math.isfinite(motion_time) or motion_time <= 1e-9:
        return float("nan")
    return progress# / motion_time


def row_colorbar_value(row: dict, colorbar_metric: str) -> float:
    column, _label = COLORBAR_METRICS[colorbar_metric]
    try:
        value = float(row[column])
    except (KeyError, TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def row_success(row: dict, min_distance: float) -> bool:
    distance = row_distance(row)
    return parse_bool(row.get("Gait_Quality_Pass", "")) and math.isfinite(distance) and distance >= min_distance


def plot_scatter(
    rows: list[dict],
    axis_spec,
    active_axes: tuple[str, ...],
    min_distance: float,
    output_path: Path,
    colorbar_metric: str = "distance",
) -> None:
    if colorbar_metric not in COLORBAR_METRICS:
        choices = ", ".join(sorted(COLORBAR_METRICS))
        raise ValueError(f"Unknown colorbar metric {colorbar_metric!r}. Expected one of: {choices}")

    axis_values = [axis_percent_values(rows, axis_spec, axis_name) for axis_name in active_axes]
    distances = np.array([row_distance(row) for row in rows], dtype=float)
    colorbar_values = np.array([row_colorbar_value(row, colorbar_metric) for row in rows], dtype=float)
    successes = np.array([row_success(row, min_distance) for row in rows], dtype=bool)
    successful_colorbar_values = colorbar_values[successes]
    color_column, color_label = COLORBAR_METRICS[colorbar_metric]

    if successes.any() and not np.isfinite(successful_colorbar_values).any():
        raise ValueError(
            f"No finite {color_column} values found for successful rows. "
            f"Use a CSV produced after that metric was added, or choose a different --colorbar."
        )
    cmap = "viridis_r" if colorbar_metric in REVERSED_COLORBAR_METRICS else "viridis"

    if len(active_axes) == 3:
        fig = plt.figure(figsize=(14, 10), constrained_layout=True)
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(
            np.array(axis_values[0])[~successes],
            np.array(axis_values[1])[~successes],
            np.array(axis_values[2])[~successes],
            c="#bdbdbd",
            marker="x",
            s=12,
            alpha=0.35,
            linewidths=0.8,
            label="Failed",
        )
        scatter = ax.scatter(
            np.array(axis_values[0])[successes],
            np.array(axis_values[1])[successes],
            np.array(axis_values[2])[successes],
            c=successful_colorbar_values,
            cmap=cmap,
            s=16,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.25,
            label="Successful",
        )
        ax.set_zlabel(axis_percent_label(active_axes[2]), fontsize=AXIS_LABEL_FONT_SIZE, labelpad=AXIS_LABEL_PAD)
    else:
        fig, ax = plt.subplots(figsize=(14, 10), constrained_layout=True)
        ax.scatter(
            np.array(axis_values[0])[~successes],
            np.array(axis_values[1])[~successes],
            c="#bdbdbd",
            marker="x",
            s=14,
            alpha=0.35,
            linewidths=0.8,
            label="Failed",
        )
        scatter = ax.scatter(
            np.array(axis_values[0])[successes],
            np.array(axis_values[1])[successes],
            c=successful_colorbar_values,
            cmap=cmap,
            s=18,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.25,
            label="Successful",
        )

    ax.set_xlabel(axis_percent_label(active_axes[0]), fontsize=AXIS_LABEL_FONT_SIZE, labelpad=AXIS_LABEL_PAD)
    ax.set_ylabel(axis_percent_label(active_axes[1]), fontsize=AXIS_LABEL_FONT_SIZE, labelpad=AXIS_LABEL_PAD)
    ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE, width=1.3, length=6)
    if len(active_axes) == 3:
        ax.tick_params(axis="z", which="major", labelsize=TICK_LABEL_FONT_SIZE, width=1.3, length=6)
    ax.grid(True, alpha=0.45, linewidth=1.0)
    ax.legend(
        loc="upper left",
        fontsize=LEGEND_FONT_SIZE,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#a8a8a8",
        fancybox=False,
        borderpad=0.8,
        labelspacing=0.6,
        handletextpad=0.8,
    )
    if successful_colorbar_values.size:
        colorbar = fig.colorbar(scatter, ax=ax)
        colorbar.set_label(color_label, fontsize=COLORBAR_LABEL_FONT_SIZE, labelpad=COLORBAR_LABEL_PAD)
        colorbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
        if colorbar_metric in REVERSED_COLORBAR_METRICS:
            colorbar.ax.invert_yaxis()

    fig.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=SAVEFIG_PAD_INCHES)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=default_input_csv(), help="Combined sweep CSV path.")
    parser.add_argument("--out", type=Path, default=Path("sweep_results_plot.png"), help="Output image path.")
    parser.add_argument(
        "--min-distance",
        type=float,
        default=default_success_min_distance(),
        help="Minimum distance for a trial to count as successful.",
    )
    parser.add_argument(
        "--filter-min-distance",
        type=float,
        default=None,
        help="Drop CSV rows with Distance_Traversed below this threshold before plotting.",
    )
    parser.add_argument(
        "--colorbar",
        choices=sorted(COLORBAR_METRICS),
        default="distance",
        help="Metric used to color successful points.",
    )
    parser.add_argument(
        "--ignore-axis",
        action="append",
        default=[],
        help=(
            "Sweep axis to ignore when the CSV has more than 3 axes. "
            "Can be passed multiple times or as comma-separated names. "
            "Ignored axes are filtered to their default/base value."
        ),
    )
    parser.add_argument(
        "--ignore-axes",
        action="append",
        default=[],
        help="Comma-separated alias for --ignore-axis.",
    )
    args = parser.parse_args()

    rows = load_rows(args.csv, args.filter_min_distance)
    axis_spec = resolve_sweep_axes(rows, list(rows[0].keys()))
    ignored_axes = parse_axis_list(args.ignore_axis + args.ignore_axes)
    active_axes, ignored_axes_tuple = resolve_active_axes(axis_spec.axis_names, ignored_axes)
    rows = filter_default_axis_values(rows, axis_spec, ignored_axes_tuple)
    plot_scatter(rows, axis_spec, active_axes, args.min_distance, args.out, args.colorbar)
    print(f"Wrote plot to {args.out}")


if __name__ == "__main__":
    main()
