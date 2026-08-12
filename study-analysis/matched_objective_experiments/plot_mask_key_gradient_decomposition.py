#!/usr/bin/env python3
"""Plot where one-layer reciprocal-MLM WQK symmetry comes from."""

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
    "masked": "#2563EB",
    "visible": "#E76F51",
    "full": "#64748B",
    "actual": "#1F2937",
}


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    default_directory = (
        directory
        / "results_lr_schedule_ablation"
        / "mask_key_gradient_decomposition"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=default_directory / "history.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=default_directory)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows
        if row["position"] == "learned" and row["attention"] == "softmax"
    ]
    metrics = (
        "actual_wqk_update_symmetry",
        "cumulative_full_symmetry",
        "cumulative_masked_key_symmetry",
        "cumulative_visible_key_symmetry",
        "cumulative_masked_key_symmetric_energy_share",
        "cumulative_visible_key_symmetric_energy_share",
    )
    summary: list[dict[str, Any]] = []
    for step in sorted({int(row["step"]) for row in selected}):
        at_step = [row for row in selected if int(row["step"]) == step]
        record: dict[str, Any] = {"step": step, "seeds": len(at_step)}
        for metric in metrics:
            values = np.asarray(
                [float(row[metric]) for row in at_step], dtype=float
            )
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            record[f"{metric}_q1"] = float(q1)
            record[f"{metric}_median"] = float(median)
            record[f"{metric}_q3"] = float(q3)
        summary.append(record)
    return summary


def draw_series(
    axis: plt.Axes,
    summary: list[dict[str, Any]],
    metric: str,
    label: str,
    color: str,
    linestyle: str = "-",
    marker: str = "o",
    zorder: int = 2,
) -> None:
    steps = np.asarray([int(row["step"]) for row in summary])
    q1 = np.asarray([float(row[f"{metric}_q1"]) for row in summary])
    median = np.asarray(
        [float(row[f"{metric}_median"]) for row in summary]
    )
    q3 = np.asarray([float(row[f"{metric}_q3"]) for row in summary])
    axis.fill_between(
        steps,
        q1,
        q3,
        color=color,
        alpha=0.10,
        linewidth=0,
        zorder=zorder - 1,
    )
    axis.plot(
        steps,
        median,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markevery=2,
        markersize=3.6,
        linewidth=1.9,
        label=label,
        zorder=zorder,
    )


def plot(summary: list[dict[str, Any]], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    figure.patch.set_alpha(0.0)
    figure.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.15,
        top=0.77,
        wspace=0.22,
    )
    for axis in axes:
        axis.patch.set_alpha(0.0)
        axis.set_xlim(0, 1000)
        axis.set_xticks([0, 200, 400, 600, 800, 1000])
        axis.grid(axis="y", alpha=0.18, linewidth=0.7)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=8.5)
        axis.set_xlabel("optimizer step", fontsize=10)

    draw_series(
        axes[0],
        summary,
        "cumulative_masked_key_symmetry",
        "masked keys",
        COLORS["masked"],
    )
    draw_series(
        axes[0],
        summary,
        "cumulative_visible_key_symmetry",
        "visible keys",
        COLORS["visible"],
    )
    draw_series(
        axes[0],
        summary,
        "cumulative_full_symmetry",
        "full gradient",
        COLORS["full"],
        linestyle="--",
        marker="s",
    )
    draw_series(
        axes[0],
        summary,
        "actual_wqk_update_symmetry",
        "actual update",
        COLORS["actual"],
        linestyle=":",
        marker="^",
        zorder=3,
    )
    axes[0].axhline(0.0, color="#94A3B8", linewidth=0.8)
    axes[0].set_ylim(-0.10, 1.04)
    axes[0].set_title(
        r"Symmetry of cumulative components",
        fontsize=10.5,
        fontweight="normal",
    )
    axes[0].set_ylabel("symmetry score", fontsize=10)

    draw_series(
        axes[1],
        summary,
        "cumulative_masked_key_symmetric_energy_share",
        "masked keys",
        COLORS["masked"],
    )
    draw_series(
        axes[1],
        summary,
        "cumulative_visible_key_symmetric_energy_share",
        "visible keys",
        COLORS["visible"],
    )
    axes[1].axhline(0.0, color="#94A3B8", linewidth=0.8)
    axes[1].axhline(1.0, color="#94A3B8", linewidth=0.8, linestyle=":")
    axes[1].set_ylim(-0.14, 1.14)
    axes[1].set_title(
        "Attribution of symmetric energy",
        fontsize=10.5,
        fontweight="normal",
    )
    axes[1].set_ylabel("additive share of symmetric energy", fontsize=10)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.87),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        r"Where one-layer reciprocal-MLM $W_{QK}$ symmetry comes from",
        fontsize=14,
        y=0.985,
    )
    figure.text(
        0.5,
        0.91,
        r"direct $W_{QK}$ · embedding width 128 · median and IQR over 5 seeds",
        ha="center",
        va="center",
        fontsize=9,
        color="#475569",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        dpi=220,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    figure.savefig(
        output.with_suffix(".pdf"),
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(figure)


def main() -> None:
    args = parse_args()
    summary = summarize(read_csv(args.input))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary, args.output_dir / "plot_median_iqr.csv")
    output = args.output_dir / "mask_key_gradient_decomposition_over_training.png"
    plot(summary, output)
    print(f"Wrote {output} and {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
