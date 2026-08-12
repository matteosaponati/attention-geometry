#!/usr/bin/env python3
"""Rerun width-128 pairs and plot WQK update geometry over training."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import (
    DATASETS,
    OBJECTIVES,
    ExperimentConfig,
    build_reciprocal_two_cycles,
    train_run,
)


ARCHITECTURES = ("direct_wqk", "direct_wqk_no_softmax")
ARCHITECTURE_LABELS = {
    "direct_wqk": "softmax",
    "direct_wqk_no_softmax": "no softmax",
}
COLORS = {
    "reciprocal_two_cycle": "#2563EB",
    "irreversible": "#E76F51",
}
DATASET_LABELS = {
    "reciprocal_two_cycle": "reciprocal",
    "irreversible": "irreversible",
}
OBJECTIVE_LABELS = {
    "uniform_mlm": "mlm objective",
    "target_only_ar": "autoregressive objective",
}


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument(
        "--softmax-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "direct_wqk_constant_lr"
        ),
    )
    parser.add_argument(
        "--no-softmax-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "direct_wqk_no_softmax_constant_lr"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "direct_wqk_softmax_training_dynamics_d128"
        ),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_config(directory: Path) -> tuple[ExperimentConfig, dict[str, Any]]:
    stored = json.loads((directory / "run_config.json").read_text())
    config_fields = {field.name for field in fields(ExperimentConfig)}
    config = ExperimentConfig(
        **{name: stored[name] for name in config_fields if name in stored}
    )
    config.validate()
    return config, stored


def condition_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return row["objective"], row["dataset"], int(row["repeat"])


def rerun_architecture(
    architecture: str,
    directory: Path,
    dimension: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    config, stored_config = load_config(directory)
    if config.architecture != architecture:
        raise ValueError(
            f"expected {architecture} in {directory}, found {config.architecture}"
        )
    metrics = [
        row
        for row in read_csv(directory / "metrics.csv")
        if int(float(row["dimension"])) == dimension
    ]
    expected = len(OBJECTIVES) * len(DATASETS) * int(stored_config["repeats"])
    if len(metrics) != expected:
        raise ValueError(f"expected {expected} width-{dimension} runs, found {len(metrics)}")
    reciprocal_mapping = build_reciprocal_two_cycles(
        config.vocabulary_size, int(stored_config["seed"]) + 991
    )
    histories: list[dict[str, Any]] = []
    endpoints: list[dict[str, Any]] = []
    for stored_row in sorted(metrics, key=condition_key):
        objective, dataset, repeat = condition_key(stored_row)
        seed = int(stored_row["seed"])
        final_metrics, history = train_run(
            dimension,
            seed,
            dataset,
            objective,
            config,
            reciprocal_mapping,
            collect_history=True,
        )
        for checkpoint in history:
            row: dict[str, Any] = {
                "architecture": architecture,
                "objective": objective,
                "dataset": dataset,
                "dimension": dimension,
                "repeat": repeat,
                "seed": seed,
            }
            row.update(checkpoint)
            histories.append(row)
        endpoint: dict[str, Any] = {
            "architecture": architecture,
            "objective": objective,
            "dataset": dataset,
            "dimension": dimension,
            "repeat": repeat,
            "seed": seed,
        }
        endpoint.update(final_metrics)
        endpoints.append(endpoint)

        for metric in (
            "wqk_final_symmetry",
            "wqk_update_symmetry",
            "relative_update_energy_lambda",
        ):
            if not math.isclose(
                float(final_metrics[metric]),
                float(stored_row[metric]),
                rel_tol=1e-6,
                abs_tol=1e-7,
            ):
                raise AssertionError(
                    f"rerun mismatch for {architecture}, {condition_key(stored_row)}, "
                    f"{metric}: {final_metrics[metric]} != {stored_row[metric]}"
                )
    return histories, endpoints


def summarize(histories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for architecture in ARCHITECTURES:
        for objective in OBJECTIVES:
            for dataset in DATASETS:
                selected = [
                    row
                    for row in histories
                    if row["architecture"] == architecture
                    and row["objective"] == objective
                    and row["dataset"] == dataset
                ]
                for step in sorted({int(row["step"]) for row in selected}):
                    at_step = [row for row in selected if int(row["step"]) == step]
                    record: dict[str, Any] = {
                        "architecture": architecture,
                        "objective": objective,
                        "dataset": dataset,
                        "dimension": int(at_step[0]["dimension"]),
                        "step": step,
                        "seeds": len(at_step),
                    }
                    for metric in (
                        "wqk_update_symmetry",
                        "relative_update_energy_lambda",
                    ):
                        values = np.asarray(
                            [float(row[metric]) for row in at_step], dtype=float
                        )
                        if np.isnan(values).all():
                            q1 = median = q3 = float("nan")
                        else:
                            q1, median, q3 = np.nanpercentile(
                                values, [25, 50, 75]
                            )
                        record[f"{metric}_q1"] = float(q1)
                        record[f"{metric}_median"] = float(median)
                        record[f"{metric}_q3"] = float(q3)
                    summary.append(record)
    return summary


def rounded_lambda_limit(summary: list[dict[str, Any]]) -> float:
    maximum = max(
        float(row["relative_update_energy_lambda_q3"])
        for row in summary
    )
    padded = maximum * 1.08
    step = 0.1 if padded <= 1.0 else 0.5
    return math.ceil(padded / step) * step


def plot_dynamics(
    summary: list[dict[str, Any]], output: Path, dimension: int
) -> None:
    metrics = (
        (
            "wqk_update_symmetry",
            r"Cumulative-update symmetry $s(\Delta W_{QK}(t))$",
            "symmetry score",
        ),
        (
            "relative_update_energy_lambda",
            r"Relative update energy $\lambda(t)$",
            r"$\|\Delta W_{QK}(t)\|_F^2/\|W_{QK}(0)\|_F^2$",
        ),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.8), sharex=True)
    figure.patch.set_alpha(0.0)
    figure.subplots_adjust(
        left=0.10,
        right=0.985,
        bottom=0.09,
        top=0.84,
        hspace=0.34,
        wspace=0.19,
    )
    lambda_limit = rounded_lambda_limit(summary)
    for row_index, objective in enumerate(OBJECTIVES):
        for column, (metric, title, ylabel) in enumerate(metrics):
            axis = axes[row_index, column]
            axis.patch.set_alpha(0.0)
            for dataset in DATASETS:
                for architecture, linestyle, marker in (
                    ("direct_wqk", "-", "o"),
                    ("direct_wqk_no_softmax", "--", "x"),
                ):
                    selected = [
                        row
                        for row in summary
                        if row["architecture"] == architecture
                        and row["objective"] == objective
                        and row["dataset"] == dataset
                    ]
                    if metric == "wqk_update_symmetry":
                        selected = [row for row in selected if int(row["step"]) > 0]
                    steps = [int(row["step"]) for row in selected]
                    medians = [float(row[f"{metric}_median"]) for row in selected]
                    q1 = [float(row[f"{metric}_q1"]) for row in selected]
                    q3 = [float(row[f"{metric}_q3"]) for row in selected]
                    errors = np.asarray(
                        [
                            np.asarray(medians) - np.asarray(q1),
                            np.asarray(q3) - np.asarray(medians),
                        ]
                    )
                    axis.errorbar(
                        steps,
                        medians,
                        yerr=errors,
                        color=COLORS[dataset],
                        linestyle=linestyle,
                        marker=marker,
                        markevery=2,
                        markersize=3.8,
                        linewidth=1.9,
                        elinewidth=0.9,
                        capsize=2.2,
                        label=(
                            f"{DATASET_LABELS[dataset]} · "
                            f"{ARCHITECTURE_LABELS[architecture]}"
                            if row_index == 0 and column == 0
                            else None
                        ),
                    )
            axis.set_xlim(0, 1000)
            axis.set_xticks([0, 200, 400, 600, 800, 1000])
            axis.grid(axis="y", alpha=0.18, linewidth=0.7)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(labelsize=8.5)
            axis.set_title(title, fontsize=10.5, fontweight="normal")
            axis.set_xlabel("optimizer step", fontsize=10)
            axis.set_ylabel(
                f"{OBJECTIVE_LABELS[objective]}\n{ylabel}", fontsize=10
            )
            if metric == "wqk_update_symmetry":
                axis.set_ylim(-0.30, 1.02)
            else:
                axis.set_ylim(0.0, lambda_limit)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.97),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        f"Direct-WQK training dynamics at embedding width {dimension}",
        fontsize=14,
        y=0.995,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        dpi=220,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(figure)


def main() -> None:
    args = parse_args()
    softmax_histories, softmax_endpoints = rerun_architecture(
        "direct_wqk", args.softmax_dir, args.dimension
    )
    raw_histories, raw_endpoints = rerun_architecture(
        "direct_wqk_no_softmax", args.no_softmax_dir, args.dimension
    )
    histories = softmax_histories + raw_histories
    endpoints = softmax_endpoints + raw_endpoints
    summary = summarize(histories)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(histories, args.output_dir / "history.csv")
    write_csv(endpoints, args.output_dir / "endpoints.csv")
    write_csv(summary, args.output_dir / "median_iqr.csv")
    plot_dynamics(
        summary,
        args.output_dir / "wqk_update_symmetry_and_lambda_over_training.png",
        args.dimension,
    )
    print(
        f"Wrote {len(histories)} checkpoints from {len(endpoints)} reruns to "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()
