#!/usr/bin/env python3
"""Plot the MLM-only sequence-length sweep with median and IQR bars."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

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
DATASETS = ("reciprocal_two_cycle", "irreversible")


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=(
            directory
            / "results_sequence_length_sweep"
            / "mlm_attention_only"
            / "metrics.csv"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def aggregate(
    rows: list[dict[str, str]], metric: str
) -> tuple[dict[str, tuple[np.ndarray, ...]], list[dict[str, Any]]]:
    series: dict[str, tuple[np.ndarray, ...]] = {}
    statistics: list[dict[str, Any]] = []
    for dataset in DATASETS:
        selected = [row for row in rows if row["dataset"] == dataset]
        lengths = sorted(
            {int(float(row["sequence_length"])) for row in selected}
        )
        medians: list[float] = []
        lower_errors: list[float] = []
        upper_errors: list[float] = []
        for sequence_length in lengths:
            values = np.asarray(
                [
                    float(row[metric])
                    for row in selected
                    if int(float(row["sequence_length"])) == sequence_length
                ],
                dtype=float,
            )
            if len(values) != 5:
                raise ValueError(
                    f"expected five seeds for {dataset}, sequence length "
                    f"{sequence_length}; found {len(values)}"
                )
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            medians.append(float(median))
            lower_errors.append(float(median - q1))
            upper_errors.append(float(q3 - median))
            statistics.append(
                {
                    "objective": "uniform_mlm",
                    "dataset": dataset,
                    "metric": metric,
                    "dimension": 256,
                    "sequence_length": sequence_length,
                    "seeds": len(values),
                    "q1": float(q1),
                    "median": float(median),
                    "q3": float(q3),
                }
            )
        series[dataset] = (
            np.asarray(lengths, dtype=float),
            np.asarray(medians),
            np.asarray(lower_errors),
            np.asarray(upper_errors),
        )
    return series, statistics


def plot_metric(
    axis: plt.Axes,
    series: dict[str, tuple[np.ndarray, ...]],
    title: str,
    ylabel: str,
    ylim: tuple[float, float],
    legend: bool,
) -> None:
    for dataset in DATASETS:
        lengths, medians, lower_errors, upper_errors = series[dataset]
        axis.errorbar(
            lengths,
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
    axis.patch.set_alpha(0.0)
    axis.set_title(title, fontsize=12, fontweight="normal", pad=8)
    axis.set_xscale("log", base=2)
    axis.set_xticks(
        [16, 32, 64, 128, 256],
        ["16", "32", "64", "128", "256"],
    )
    axis.set_ylim(ylim)
    axis.set_ylabel(ylabel, fontsize=10)
    axis.set_xlabel("sequence length", fontsize=10)
    axis.grid(axis="y", alpha=0.18, linewidth=0.7)
    axis.tick_params(labelsize=8.5)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if legend:
        axis.legend(loc="best", frameon=False, fontsize=9)


def save_statistics(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_single_figure(
    rows: list[dict[str, str]],
    output_dir: Path,
    metric: str,
    ylabel: str,
    ylim: tuple[float, float],
    stem: str,
) -> None:
    series, statistics = aggregate(rows, metric)
    figure, axis = plt.subplots(figsize=(4.6, 3.35))
    figure.patch.set_alpha(0.0)
    figure.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.89)
    plot_metric(axis, series, "mlm objective", ylabel, ylim, legend=True)
    figure.savefig(
        output_dir / f"{stem}.png",
        dpi=220,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(figure)
    save_statistics(statistics, output_dir / f"{stem}.csv")


def save_combined_figure(
    rows: list[dict[str, str]], output_dir: Path
) -> None:
    symmetry_series, symmetry_statistics = aggregate(
        rows, "wqk_update_symmetry"
    )
    lambda_series, lambda_statistics = aggregate(
        rows, "relative_update_energy_lambda"
    )
    lambda_maximum = max(row["q3"] for row in lambda_statistics)
    lambda_upper = max(1.0, 1.1 * float(lambda_maximum))
    figure, axes = plt.subplots(2, 1, figsize=(4.6, 6.2), sharex=True)
    figure.patch.set_alpha(0.0)
    figure.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.09,
        top=0.95,
        hspace=0.38,
    )
    plot_metric(
        axes[0],
        symmetry_series,
        "update symmetry · mlm objective",
        "symmetry score",
        (-0.05, 1.0),
        legend=False,
    )
    plot_metric(
        axes[1],
        lambda_series,
        "relative update energy · mlm objective",
        "relative update energy λ",
        (0.0, lambda_upper),
        legend=True,
    )
    axes[0].tick_params(labelbottom=True)
    stem = "mlm_update_symmetry_and_lambda_by_sequence_length_median_iqr"
    figure.savefig(
        output_dir / f"{stem}.png",
        dpi=220,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(figure)
    save_statistics(
        symmetry_statistics + lambda_statistics,
        output_dir / f"{stem}.csv",
    )


def main() -> None:
    args = parse_args()
    with args.metrics.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no metrics found in {args.metrics}")
    required = {
        "diagnostic_mlm_accuracy",
        "wqk_final_symmetry",
        "wqk_update_symmetry",
        "relative_update_energy_lambda",
        "sequence_length",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"missing metrics: {sorted(missing)}")
    if {row["objective"] for row in rows} != {"uniform_mlm"}:
        raise ValueError("this plot expects MLM-only results")
    output_dir = args.output_dir or args.metrics.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    save_single_figure(
        rows,
        output_dir,
        "wqk_final_symmetry",
        "symmetry score",
        (-0.05, 1.0),
        "mlm_wqk_symmetry_by_sequence_length_median_iqr",
    )
    save_single_figure(
        rows,
        output_dir,
        "diagnostic_mlm_accuracy",
        "accuracy",
        (0.0, 1.02),
        "mlm_accuracy_by_sequence_length_median_iqr",
    )
    save_combined_figure(rows, output_dir)
    print(output_dir.resolve())


if __name__ == "__main__":
    main()
