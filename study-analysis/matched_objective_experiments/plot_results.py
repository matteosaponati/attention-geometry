#!/usr/bin/env python3
"""Create the four requested publication-style figures from experiment CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import DATASETS, OBJECTIVES


COLORS = {
    "reciprocal_two_cycle": "#2563EB",
    "irreversible": "#E76F51",
}
LABELS = {
    "reciprocal_two_cycle": "Reciprocal directed 2-cycles",
    "irreversible": "Irreversible left-to-right",
}
OBJECTIVE_TITLES = {
    "uniform_mlm": "Uniform MLM (15% all positions)",
    "target_only_ar": "Target-only autoregressive (30% RHS)",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _series(
    rows: list[dict[str, str]], objective: str, dataset: str, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = [
        row
        for row in rows
        if row["objective"] == objective and row["dataset"] == dataset
    ]
    dimensions = sorted({int(float(row["dimension"])) for row in selected})
    means, standard_deviations = [], []
    for dimension in dimensions:
        values = np.asarray(
            [
                float(row[metric])
                for row in selected
                if int(float(row["dimension"])) == dimension
            ],
            dtype=float,
        )
        means.append(float(values.mean()))
        standard_deviations.append(
            float(values.std(ddof=1)) if len(values) > 1 else 0.0
        )
    return (
        np.asarray(dimensions, dtype=float),
        np.asarray(means),
        np.asarray(standard_deviations),
    )


def _curve_series(
    rows: list[dict[str, str]], objective: str, dataset: str, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = [
        row
        for row in rows
        if row["objective"] == objective
        and row["dataset"] == dataset
        and int(float(row["dimension"])) == 128
    ]
    steps = sorted({int(float(row["step"])) for row in selected})
    means, standard_deviations = [], []
    for step in steps:
        values = np.asarray(
            [
                float(row[metric])
                for row in selected
                if int(float(row["step"])) == step
            ],
            dtype=float,
        )
        means.append(float(values.mean()))
        standard_deviations.append(
            float(values.std(ddof=1)) if len(values) > 1 else 0.0
        )
    return (
        np.asarray(steps, dtype=float),
        np.asarray(means),
        np.asarray(standard_deviations),
    )


def _plot_line(
    axis: plt.Axes,
    x: np.ndarray,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    dataset: str,
) -> None:
    color = COLORS[dataset]
    axis.plot(
        x,
        mean,
        color=color,
        marker="o",
        markersize=3.8,
        linewidth=2.0,
        label=LABELS[dataset],
    )
    axis.fill_between(
        x,
        mean - standard_deviation,
        mean + standard_deviation,
        color=color,
        alpha=0.14,
        linewidth=0,
    )


def _format_dimension_axis(
    axis: plt.Axes, dimensions: np.ndarray, *, compact: bool = False
) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks(dimensions, [str(int(value)) for value in dimensions])
    if compact:
        axis.tick_params(axis="x", labelsize=8)
        for label in axis.get_xticklabels():
            label.set_rotation(45)
            label.set_ha("right")
    axis.set_xlabel("Embedding dimension")
    axis.grid(alpha=0.22)


def _format_score_axis(axis: plt.Axes) -> None:
    axis.set_ylim(-1.05, 1.05)
    axis.axhline(0.0, color="#64748B", linewidth=0.8)


def _save_figure(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    figure.savefig(output_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_figure_1(rows: list[dict[str, str]], output_dir: Path) -> None:
    metrics = (
        (
            "diagnostic_mlm_accuracy",
            "Overall diagnostic MLM accuracy",
        ),
        (
            "native_backward_accuracy",
            "Native backward source accuracy\n(right targets → left sources)",
        ),
        (
            "native_target_accuracy",
            "Native forward target accuracy\n(left sources → right targets)",
        ),
    )
    figure, axes = plt.subplots(3, 2, figsize=(14.6, 12.0), sharey="row")
    figure.subplots_adjust(
        left=0.085, right=0.985, bottom=0.065, top=0.875, hspace=0.28, wspace=0.08
    )
    for column, objective in enumerate(OBJECTIVES):
        axes[0, column].set_title(OBJECTIVE_TITLES[objective], fontsize=13)
        for row_index, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index, column]
            selected_metric = (
                (
                    "causal_backward_source_accuracy"
                    if objective == "target_only_ar"
                    else "diagnostic_source_accuracy"
                )
                if metric == "native_backward_accuracy"
                else (
                    "causal_target_accuracy"
                    if metric == "native_target_accuracy"
                    and objective == "target_only_ar"
                    else (
                        "diagnostic_target_accuracy"
                        if metric == "native_target_accuracy"
                        else metric
                    )
                )
            )
            dimensions = np.asarray([])
            for dataset in DATASETS:
                dimensions, mean, standard_deviation = _series(
                    rows, objective, dataset, selected_metric
                )
                _plot_line(axis, dimensions, mean, standard_deviation, dataset)
            _format_dimension_axis(axis, dimensions)
            axis.set_ylim(-0.015, 1.015)
            if column == 0:
                axis.set_ylabel(ylabel)
            if row_index in (1, 2):
                axis.text(
                    0.02,
                    0.94,
                    (
                        "Masked-token reconstruction"
                        if objective == "uniform_mlm"
                        else (
                            "Causal right-to-left generation"
                            if row_index == 1
                            else "Causal left-to-right generation"
                        )
                    ),
                    transform=axis.transAxes,
                    va="top",
                    fontsize=9,
                    color="#475569",
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "Figure 1 · Overall MLM diagnostic and native directional performance",
        fontsize=16,
        y=0.985,
    )
    _save_figure(figure, output_dir, "figure_1_accuracy_vs_dimension")


def _metric_axis(
    axis: plt.Axes,
    rows: list[dict[str, str]],
    objective: str,
    metric: str,
    title: str,
    score_limits: bool = True,
) -> None:
    dimensions = np.asarray([])
    for dataset in DATASETS:
        dimensions, mean, standard_deviation = _series(
            rows, objective, dataset, metric
        )
        _plot_line(axis, dimensions, mean, standard_deviation, dataset)
    _format_dimension_axis(axis, dimensions, compact=True)
    axis.set_title(title, fontsize=10.5)
    if score_limits:
        _format_score_axis(axis)


def plot_figure_2(rows: list[dict[str, str]], output_dir: Path) -> None:
    """Use a 3x2 outer grid and nested axes for all five requested metrics."""
    figure = plt.figure(figsize=(17.0, 12.3))
    outer = figure.add_gridspec(
        3,
        2,
        height_ratios=(1.0, 1.0, 1.05),
        left=0.04,
        right=0.985,
        bottom=0.065,
        top=0.82,
        hspace=0.34,
        wspace=0.08,
    )
    first_axes: list[plt.Axes] = []
    for column, objective in enumerate(OBJECTIVES):
        top = outer[0, column].subgridspec(1, 2, wspace=0.24)
        middle = outer[1, column].subgridspec(1, 2, wspace=0.24)
        update_axis = figure.add_subplot(top[0, 0])
        wqk_axis = figure.add_subplot(top[0, 1])
        wq_axis = figure.add_subplot(middle[0, 0])
        wk_axis = figure.add_subplot(middle[0, 1])
        lambda_axis = figure.add_subplot(outer[2, column])
        first_axes.append(update_axis)

        _metric_axis(
            update_axis,
            rows,
            objective,
            "wqk_update_symmetry",
            r"Weight-update symmetry $s(\Delta W_{QK})$",
        )
        _metric_axis(
            wqk_axis,
            rows,
            objective,
            "wqk_final_symmetry",
            r"Overall symmetry $s(W_{QK})$",
        )
        _metric_axis(
            wq_axis,
            rows,
            objective,
            "wq_final_symmetry",
            r"Query symmetry $s(W_Q)$",
        )
        _metric_axis(
            wk_axis,
            rows,
            objective,
            "wk_final_symmetry",
            r"Key symmetry $s(W_K)$",
        )
        _metric_axis(
            lambda_axis,
            rows,
            objective,
            "relative_update_energy_lambda",
            r"Relative update energy $\lambda=\|\Delta W_{QK}\|_F^2/\|W_{QK}^{(0)}\|_F^2$",
            score_limits=False,
        )
        figure.text(
            0.26 if column == 0 else 0.75,
            0.875,
            OBJECTIVE_TITLES[objective],
            fontsize=13,
            fontweight="bold",
            ha="center",
        )
    handles, labels = first_axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "Figure 2 · Symmetry and relative WQK update energy across widths",
        fontsize=16,
        y=0.985,
    )
    _save_figure(figure, output_dir, "figure_2_symmetry_vs_dimension")


def plot_figure_3(rows: list[dict[str, str]], output_dir: Path) -> None:
    metrics = (
        ("diagnostic_mlm_accuracy", "Diagnostic MLM accuracy"),
        (
            "native_target_accuracy",
            "Native forward target accuracy\n(left sources → right targets)",
        ),
        ("wqk_symmetry", r"Overall symmetry score $s(W_{QK})$"),
        (
            "wqk_directionality_score",
            r"Overall directionality score $d(W_{QK})$ ($\gamma=1$)",
        ),
    )
    figure, axes = plt.subplots(
        4, 2, figsize=(14.6, 14.8), sharex=True, sharey="row"
    )
    figure.subplots_adjust(
        left=0.085, right=0.985, bottom=0.065, top=0.875, hspace=0.08, wspace=0.08
    )
    for column, objective in enumerate(OBJECTIVES):
        axes[0, column].set_title(OBJECTIVE_TITLES[objective], fontsize=13)
        for row_index, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index, column]
            selected_metric = (
                (
                    "native_target_accuracy"
                    if objective == "target_only_ar"
                    else "diagnostic_target_accuracy"
                )
                if metric == "native_target_accuracy"
                else metric
            )
            for dataset in DATASETS:
                steps, mean, standard_deviation = _curve_series(
                    rows, objective, dataset, selected_metric
                )
                _plot_line(axis, steps, mean, standard_deviation, dataset)
            axis.grid(alpha=0.22)
            if row_index < 2:
                axis.set_ylim(-0.015, 1.015)
            else:
                _format_score_axis(axis)
            if column == 0:
                axis.set_ylabel(ylabel)
            if row_index == 3:
                axis.set_xlabel("Optimizer step")
            if row_index == 1:
                axis.text(
                    0.02,
                    0.94,
                    "Masked-token reconstruction"
                    if objective == "uniform_mlm"
                    else "Causal next-token prediction",
                    transform=axis.transAxes,
                    va="top",
                    fontsize=9,
                    color="#475569",
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "Figure 3 · Training dynamics at embedding dimension 128",
        fontsize=16,
        y=0.985,
    )
    _save_figure(figure, output_dir, "figure_3_training_curves_d128")


def plot_figure_4(rows: list[dict[str, str]], output_dir: Path) -> None:
    metric = "wqk_final_directionality_score"
    figure, axes = plt.subplots(1, 2, figsize=(14.6, 5.3), sharey=True)
    figure.subplots_adjust(
        left=0.075, right=0.985, bottom=0.16, top=0.74, wspace=0.08
    )
    for column, objective in enumerate(OBJECTIVES):
        axis = axes[column]
        dimensions = np.asarray([])
        for dataset in DATASETS:
            dimensions, mean, standard_deviation = _series(
                rows, objective, dataset, metric
            )
            _plot_line(axis, dimensions, mean, standard_deviation, dataset)
        _format_dimension_axis(axis, dimensions)
        axis.axhline(0.0, color="#64748B", linewidth=0.9)
        # Use one shared, symmetric scale that contains every mean +/- one SD.
        # The theoretical score range is [-1, 1], but the observed width-sweep
        # bands lie inside [-0.66, 0.66]; this zoom makes the size trend legible.
        axis.set_ylim(-0.7, 0.7)
        axis.set_title(OBJECTIVE_TITLES[objective], fontsize=13)
        if column == 0:
            axis.set_ylabel(r"Overall directionality $d(W_{QK})$ ($\gamma=1$)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "Figure 4 · Final WQK directionality across embedding dimensions",
        fontsize=16,
        y=0.985,
    )
    _save_figure(figure, output_dir, "figure_4_directionality_vs_dimension")


def make_all_figures(
    metrics_path: Path, history_path: Path, output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = read_csv(metrics_path)
    history = read_csv(history_path)
    if not metrics:
        raise ValueError(f"no metric rows in {metrics_path}")
    if not history:
        raise ValueError(f"no history rows in {history_path}")
    plot_figure_1(metrics, output_dir)
    plot_figure_2(metrics, output_dir)
    plot_figure_3(history, output_dir)
    plot_figure_4(metrics, output_dir)


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=directory / "results" / "metrics.csv",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=directory / "results" / "history_d128.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=directory / "results"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    make_all_figures(args.metrics, args.history, args.output_dir)
    print(f"Figures written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
