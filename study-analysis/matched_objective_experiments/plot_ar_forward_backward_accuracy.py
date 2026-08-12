#!/usr/bin/env python3
"""Compare forward and backward accuracy of autoregressively trained models."""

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
PANELS = (
    ("causal_target_accuracy", "forward evaluation", "forward"),
    ("causal_backward_source_accuracy", "backward evaluation", "backward"),
)
DATASETS = ("reciprocal_two_cycle", "irreversible")


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    results = directory / "results_lr_schedule_ablation"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=results / "constant_lr_matrix_symmetries" / "metrics.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            results
            / "autoregressive_forward_vs_backward_accuracy_by_embedding_median_iqr.png"
        ),
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=(
            results
            / "autoregressive_forward_vs_backward_accuracy_by_embedding_median_iqr.csv"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.metrics.open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["objective"] == "target_only_ar"
        ]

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
        top=0.95,
        hspace=0.38,
    )

    statistics_rows: list[dict[str, object]] = []
    for axis, (metric, title, direction) in zip(axes, PANELS):
        axis.patch.set_alpha(0.0)
        for dataset in DATASETS:
            selected = [row for row in rows if row["dataset"] == dataset]
            dimensions = sorted(
                {int(float(row["dimension"])) for row in selected}
            )
            medians: list[float] = []
            lower_errors: list[float] = []
            upper_errors: list[float] = []
            for dimension in dimensions:
                values = np.asarray(
                    [
                        float(row[metric])
                        for row in selected
                        if int(float(row["dimension"])) == dimension
                    ],
                    dtype=float,
                )
                if len(values) != 5:
                    raise ValueError(
                        f"expected five seeds for {dataset}, dimension "
                        f"{dimension}; found {len(values)}"
                    )
                q1, median, q3 = np.percentile(values, [25, 50, 75])
                medians.append(float(median))
                lower_errors.append(float(median - q1))
                upper_errors.append(float(q3 - median))
                statistics_rows.append(
                    {
                        "direction": direction,
                        "metric": metric,
                        "dataset": dataset,
                        "dimension": dimension,
                        "seeds": len(values),
                        "q1": float(q1),
                        "median": float(median),
                        "q3": float(q3),
                    }
                )
            axis.errorbar(
                dimensions,
                medians,
                yerr=np.asarray([lower_errors, upper_errors]),
                color=COLORS[dataset],
                fmt="-",
                marker=MARKERS[dataset],
                markersize=4.0,
                linewidth=2.0,
                elinewidth=1.1,
                capsize=3.0,
                capthick=1.1,
                label=LABELS[dataset],
            )
        axis.set_title(title, fontsize=12, fontweight="normal", pad=8)
        axis.set_xscale("log", base=2)
        axis.set_ylim(0.0, 1.02)
        axis.set_ylabel("accuracy", fontsize=10)
        axis.set_xlabel("embedding size", fontsize=10)
        axis.grid(axis="y", alpha=0.18, linewidth=0.7)
        axis.tick_params(labelsize=8.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    ticks = [8, 16, 32, 64, 128, 256]
    axes[-1].set_xticks(ticks, [str(tick) for tick in ticks])
    axes[-1].legend(loc="center right", frameon=False, fontsize=9)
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
