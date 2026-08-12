#!/usr/bin/env python3
"""Plot median final attention-matrix symmetry with interquartile bars."""

from __future__ import annotations

import argparse
import csv
import math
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


def quartile_extent(
    rows: list[dict[str, str]], objective: str, metric: str
) -> tuple[float, float]:
    quartiles: list[np.ndarray] = []
    dimensions = sorted({int(float(row["dimension"])) for row in rows})
    for dataset in DATASETS:
        for dimension in dimensions:
            values = np.asarray(
                [
                    float(row[metric])
                    for row in rows
                    if row["objective"] == objective
                    and row["dataset"] == dataset
                    and int(float(row["dimension"])) == dimension
                ],
                dtype=float,
            )
            if len(values):
                quartiles.append(np.percentile(values, [25, 75]))
    if not quartiles:
        raise ValueError(f"no values found for {objective}, {metric}")
    return (
        min(float(quartile[0]) for quartile in quartiles),
        max(float(quartile[1]) for quartile in quartiles),
    )


def rounded_upper_limit(value: float) -> float:
    """Add headroom and round to a readable multiple for the y-axis."""
    padded = max(1.0, value * 1.08)
    magnitude = 10 ** math.floor(math.log10(padded))
    step = magnitude / 2
    return math.ceil(padded / step) * step


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "constant_lr_matrix_symmetries"
            / "metrics.csv"
        ),
    )
    parser.add_argument(
        "--matrix",
        choices=("wqk", "wq", "wk", "wv"),
        default="wqk",
    )
    parser.add_argument(
        "--quantity",
        choices=(
            "symmetry",
            "lambda",
            "native_accuracy",
            "mlm_update_symmetry_and_lambda",
        ),
        default="symmetry",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--y-max",
        type=float,
        default=None,
        help="optional upper y-axis limit",
    )
    parser.add_argument(
        "--panel-title-prefix",
        default=None,
        help="optional matrix/model label prepended to each panel title",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.metrics.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.quantity in {"lambda", "mlm_update_symmetry_and_lambda"} and args.matrix != "wqk":
        raise ValueError("lambda is defined here only for the WQK matrix")
    if args.quantity == "mlm_update_symmetry_and_lambda":
        _, lambda_q3_max = quartile_extent(
            rows, "uniform_mlm", "relative_update_energy_lambda"
        )
        panels = (
            (
                "uniform_mlm",
                "wqk_update_symmetry",
                "update symmetry · mlm objective",
                (-0.05, 0.9),
                "symmetry score",
            ),
            (
                "uniform_mlm",
                "relative_update_energy_lambda",
                "relative update energy · mlm objective",
                (0.0, rounded_upper_limit(lambda_q3_max)),
                "relative update energy λ",
            ),
        )
    elif args.quantity == "native_accuracy":
        metrics_by_objective = {
            "uniform_mlm": "diagnostic_mlm_accuracy",
            "target_only_ar": "causal_target_accuracy",
        }
        panels = tuple(
            (
                objective,
                metrics_by_objective[objective],
                title,
                (0.0, 1.02),
                "accuracy",
            )
            for objective, title in OBJECTIVES
        )
    else:
        metric = (
            "relative_update_energy_lambda"
            if args.quantity == "lambda"
            else f"{args.matrix}_final_symmetry"
        )
        if args.quantity == "lambda":
            panel_limits = (0.0, 21.5)
            panel_label = "relative update energy λ"
        else:
            panel_limits = (
                (-0.1, 0.9) if args.matrix == "wqk" else (-0.25, 0.55)
            )
            panel_label = "symmetry score"
        panels = tuple(
            (objective, metric, title, panel_limits, panel_label)
            for objective, title in OBJECTIVES
        )
    for metric_name in {panel[1] for panel in panels}:
        if not rows or metric_name not in rows[0]:
            raise ValueError(f"metric {metric_name} is absent from {args.metrics}")
    output_directory = args.metrics.parent.parent
    if args.quantity in {"lambda", "mlm_update_symmetry_and_lambda"}:
        stem = "objective_wqk_lambda_by_embedding_median_iqr"
    elif args.quantity == "native_accuracy":
        stem = "objective_mlm_and_right_target_accuracy_by_embedding_median_iqr"
    else:
        stem = f"objective_{args.matrix}_symmetry_by_embedding_median_iqr"
    output = args.output or (output_directory / f"{stem}.png")
    stats_output = args.stats_output or (output_directory / f"{stem}.csv")
    if args.y_max is not None:
        panels = tuple(
            (objective, metric, title, (limits[0], args.y_max), label)
            for objective, metric, title, limits, label in panels
        )
    if args.panel_title_prefix:
        panels = tuple(
            (
                objective,
                metric,
                f"{args.panel_title_prefix} · {title}",
                limits,
                label,
            )
            for objective, metric, title, limits, label in panels
        )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(4.6, 6.2),
        sharex=True,
        sharey=args.quantity != "mlm_update_symmetry_and_lambda",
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
    for axis, (
        objective,
        objective_metric,
        title,
        y_limits,
        y_label,
    ) in zip(axes, panels):
        axis.patch.set_alpha(0.0)
        for dataset in DATASETS:
            selected = [
                row
                for row in rows
                if row["objective"] == objective and row["dataset"] == dataset
            ]
            dimensions = sorted(
                {int(float(row["dimension"])) for row in selected}
            )
            medians: list[float] = []
            lower_errors: list[float] = []
            upper_errors: list[float] = []
            for dimension in dimensions:
                values = np.asarray(
                    [
                        float(row[objective_metric])
                        for row in selected
                        if int(float(row["dimension"])) == dimension
                    ],
                    dtype=float,
                )
                if len(values) != 5:
                    raise ValueError(
                        f"expected five seeds for {objective}, {dataset}, "
                        f"dimension {dimension}; found {len(values)}"
                    )
                first_quartile, median, third_quartile = np.percentile(
                    values, [25, 50, 75]
                )
                medians.append(float(median))
                lower_errors.append(float(median - first_quartile))
                upper_errors.append(float(third_quartile - median))
                statistics_rows.append(
                    {
                        "objective": objective,
                        "dataset": dataset,
                        "metric": objective_metric,
                        "dimension": dimension,
                        "seeds": len(values),
                        "q1": float(first_quartile),
                        "median": float(median),
                        "q3": float(third_quartile),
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
        axis.set_ylim(y_limits)
        axis.set_ylabel(y_label, fontsize=10)
        axis.set_xlabel("embedding size", fontsize=10)
        axis.grid(axis="y", alpha=0.18, linewidth=0.7)
        axis.tick_params(labelsize=8.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    plotted_dimensions = sorted(
        {int(float(row["dimension"])) for row in rows}
    )
    minimum_dimension = min(plotted_dimensions)
    maximum_dimension = max(plotted_dimensions)
    if len(plotted_dimensions) <= 8:
        ticks = plotted_dimensions
    else:
        ticks = []
        tick = 1
        while tick < minimum_dimension:
            tick *= 2
        while tick <= maximum_dimension:
            ticks.append(tick)
            tick *= 2
    axes[-1].set_xticks(ticks, [str(tick) for tick in ticks])
    axes[-1].legend(
        loc="lower right" if args.quantity == "native_accuracy" else "upper right",
        frameon=False,
        fontsize=9,
    )
    axes[0].tick_params(labelbottom=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        dpi=220,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(figure)
    stats_output.parent.mkdir(parents=True, exist_ok=True)
    with stats_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(statistics_rows[0]))
        writer.writeheader()
        writer.writerows(statistics_rows)
    print(output.resolve())
    print(stats_output.resolve())


if __name__ == "__main__":
    main()
