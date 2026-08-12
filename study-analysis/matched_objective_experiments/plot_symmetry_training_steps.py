#!/usr/bin/env python3
"""Plot median WQK symmetry over training with interquartile-range bars."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "reciprocal_two_cycle": "#2563EB",
    "irreversible": "#E76F51",
}
LABELS = {
    "reciprocal_two_cycle": "reciprocal",
    "irreversible": "irreversible",
}
MARKERS = {
    "reciprocal_two_cycle": "o",
    "irreversible": "s",
}
OBJECTIVES = (
    ("uniform_mlm", "mlm objective"),
    ("target_only_ar", "autoregressive objective"),
)
DATASETS = ("reciprocal_two_cycle", "irreversible")


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    results = directory / "results_lr_schedule_ablation"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        default=results / "constant_lr" / "history_d256.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=results / "symmetry_over_steps_d256_median_iqr.png",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=results / "symmetry_over_steps_d256_median_iqr.csv",
    )
    parser.add_argument(
        "--figure-title",
        default=None,
        help="optional context title above the objective panels",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.history.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    dimensions = {int(float(row["dimension"])) for row in rows}
    if len(dimensions) != 1:
        raise ValueError(f"history must contain one dimension, found {dimensions}")

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(4.6, 6.2),
        sharex=True,
        sharey=True,
    )
    figure.patch.set_alpha(0.0)
    figure.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.09,
        top=0.90 if args.figure_title else 0.95,
        hspace=0.38,
    )
    if args.figure_title:
        figure.suptitle(
            args.figure_title,
            fontsize=12,
            fontweight="normal",
            y=0.985,
        )

    statistics_rows: list[dict[str, object]] = []
    for axis, (objective, title) in zip(axes, OBJECTIVES):
        axis.patch.set_alpha(0.0)
        for dataset in DATASETS:
            selected = [
                row
                for row in rows
                if row["objective"] == objective and row["dataset"] == dataset
            ]
            steps = sorted({int(float(row["step"])) for row in selected})
            medians: list[float] = []
            lower_errors: list[float] = []
            upper_errors: list[float] = []
            for step in steps:
                values = np.asarray(
                    [
                        float(row["wqk_symmetry"])
                        for row in selected
                        if int(float(row["step"])) == step
                    ],
                    dtype=float,
                )
                if len(values) != 5:
                    raise ValueError(
                        f"expected five seeds for {objective}, {dataset}, "
                        f"step {step}; found {len(values)}"
                    )
                q1, median, q3 = np.percentile(values, [25, 50, 75])
                medians.append(float(median))
                lower_errors.append(float(median - q1))
                upper_errors.append(float(q3 - median))
                statistics_rows.append(
                    {
                        "objective": objective,
                        "dataset": dataset,
                        "dimension": next(iter(dimensions)),
                        "step": step,
                        "seeds": len(values),
                        "q1": float(q1),
                        "median": float(median),
                        "q3": float(q3),
                    }
                )
            axis.errorbar(
                steps,
                medians,
                yerr=np.asarray([lower_errors, upper_errors]),
                color=COLORS[dataset],
                fmt="-",
                marker=MARKERS[dataset],
                markersize=3.5,
                linewidth=2.0,
                elinewidth=1.0,
                capsize=2.5,
                capthick=1.0,
                label=LABELS[dataset],
            )
        axis.set_title(title, fontsize=12, fontweight="normal", pad=8)
        axis.set_xlim(-15, 1015)
        axis.set_ylim(-0.05, 0.85)
        axis.set_ylabel("symmetry score", fontsize=10)
        axis.set_xlabel("training steps", fontsize=10)
        axis.grid(axis="y", alpha=0.18, linewidth=0.7)
        axis.tick_params(labelsize=8.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    ticks = [0, 250, 500, 750, 1000]
    axes[-1].set_xticks(ticks, [str(tick) for tick in ticks])
    axes[-1].legend(loc="upper right", frameon=False, fontsize=9)
    axes[0].tick_params(labelbottom=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        args.output,
        dpi=220,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(figure)

    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    with args.stats_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(statistics_rows[0]))
        writer.writeheader()
        writer.writerows(statistics_rows)
    print(args.output.resolve())
    print(args.stats_output.resolve())


if __name__ == "__main__":
    main()
