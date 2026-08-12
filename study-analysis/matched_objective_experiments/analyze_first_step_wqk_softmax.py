#!/usr/bin/env python3
"""Compare first-step direct-WQK geometry with and without attention softmax."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import (
    AdamW,
    DATASETS,
    OBJECTIVES,
    ExperimentConfig,
    ar_forward_backward,
    build_reciprocal_two_cycles,
    initialize_model,
    make_sequences,
    mlm_forward_backward,
    sample_sources,
    sample_target_ar_mask,
    sample_uniform_mask,
    symmetry_score,
)
from run_experiments import DEFAULT_DIMENSIONS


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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "direct_wqk_softmax_first_step_comparison"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--dimensions", type=int, nargs="+", default=list(DEFAULT_DIMENSIONS)
    )
    return parser.parse_args()


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left64 = left.astype(np.float64, copy=False)
    right64 = right.astype(np.float64, copy=False)
    denominator = np.linalg.norm(left64) * np.linalg.norm(right64)
    if denominator == 0.0:
        raise ValueError("gradient cosine is undefined for a zero gradient")
    return float(np.sum(left64 * right64) / denominator)


def first_adamw_update(initial: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    parameter = initial.copy()
    optimizer = AdamW({"wqk": parameter})
    optimizer.step({"wqk": parameter}, {"wqk": gradient}, learning_rate=1e-3)
    return parameter - initial


def first_batch_gradients(
    dimension: int,
    seed: int,
    dataset: str,
    objective: str,
    config: ExperimentConfig,
    reciprocal_mapping: np.ndarray,
) -> dict[str, float]:
    spawned = np.random.SeedSequence(seed).spawn(6)
    softmax_model = initialize_model(
        np.random.default_rng(spawned[0]),
        config.vocabulary_size,
        config.sequence_length,
        dimension,
        "direct_wqk",
    )
    raw_model = initialize_model(
        np.random.default_rng(spawned[0]),
        config.vocabulary_size,
        config.sequence_length,
        dimension,
        "direct_wqk_no_softmax",
    )
    for name in softmax_model.parameters():
        if not np.array_equal(
            softmax_model.parameters()[name], raw_model.parameters()[name]
        ):
            raise AssertionError(f"paired initialization mismatch for {name}")
    assert softmax_model.wqk is not None
    assert raw_model.wqk is not None

    source_rng = np.random.default_rng(spawned[1])
    selection_rng = np.random.default_rng(spawned[2])
    sources = sample_sources(
        source_rng,
        config.batch_size,
        config.sequence_length,
        config.vocabulary_size,
    )
    tokens = make_sequences(
        sources,
        dataset,
        reciprocal_mapping,
        config.vocabulary_size,
        config.hidden_bits,
    )
    if objective == "uniform_mlm":
        selection_mask = sample_uniform_mask(
            selection_rng,
            config.batch_size,
            config.sequence_length,
            config.uniform_mask_probability,
        )
        inputs = tokens.copy()
        inputs[selection_mask] = config.vocabulary_size
        softmax_loss, _, softmax_gradients = mlm_forward_backward(
            softmax_model, inputs, tokens, selection_mask
        )
        raw_loss, _, raw_gradients = mlm_forward_backward(
            raw_model, inputs, tokens, selection_mask
        )
    elif objective == "target_only_ar":
        selection_mask = sample_target_ar_mask(
            selection_rng,
            config.batch_size,
            config.sequence_length,
            config.target_ar_probability,
        )
        softmax_loss, _, softmax_gradients = ar_forward_backward(
            softmax_model, tokens, selection_mask
        )
        raw_loss, _, raw_gradients = ar_forward_backward(
            raw_model, tokens, selection_mask
        )
    else:
        raise ValueError(f"unknown objective: {objective}")

    softmax_gradient = softmax_gradients["wqk"]
    raw_gradient = raw_gradients["wqk"]
    softmax_update = first_adamw_update(softmax_model.wqk, softmax_gradient)
    raw_update = first_adamw_update(raw_model.wqk, raw_gradient)
    softmax_gradient_norm = float(
        np.linalg.norm(softmax_gradient.astype(np.float64, copy=False))
    )
    raw_gradient_norm = float(
        np.linalg.norm(raw_gradient.astype(np.float64, copy=False))
    )
    return {
        "selected_tokens": float(selection_mask.sum()),
        "initial_wqk_symmetry": symmetry_score(softmax_model.wqk),
        "softmax_loss": softmax_loss,
        "raw_loss": raw_loss,
        "softmax_gradient_symmetry": symmetry_score(softmax_gradient),
        "raw_gradient_symmetry": symmetry_score(raw_gradient),
        "softmax_minus_raw_gradient_symmetry": (
            symmetry_score(softmax_gradient) - symmetry_score(raw_gradient)
        ),
        "softmax_first_update_symmetry": symmetry_score(softmax_update),
        "raw_first_update_symmetry": symmetry_score(raw_update),
        "softmax_minus_raw_first_update_symmetry": (
            symmetry_score(softmax_update) - symmetry_score(raw_update)
        ),
        "softmax_gradient_norm": softmax_gradient_norm,
        "raw_gradient_norm": raw_gradient_norm,
        "softmax_over_raw_gradient_norm": (
            softmax_gradient_norm / raw_gradient_norm
        ),
        "softmax_raw_gradient_cosine": cosine_similarity(
            softmax_gradient, raw_gradient
        ),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    identifier_fields = {"objective", "dataset", "dimension", "repeat", "seed"}
    metric_fields = [field for field in rows[0] if field not in identifier_fields]
    summary: list[dict[str, Any]] = []
    for objective in OBJECTIVES:
        for dataset in DATASETS:
            for dimension in sorted({int(row["dimension"]) for row in rows}):
                selected = [
                    row
                    for row in rows
                    if row["objective"] == objective
                    and row["dataset"] == dataset
                    and int(row["dimension"]) == dimension
                ]
                record: dict[str, Any] = {
                    "objective": objective,
                    "dataset": dataset,
                    "dimension": dimension,
                    "seeds": len(selected),
                }
                for metric in metric_fields:
                    values = np.asarray(
                        [float(row[metric]) for row in selected], dtype=float
                    )
                    q1, median, q3 = np.percentile(values, [25, 50, 75])
                    record[f"{metric}_q1"] = float(q1)
                    record[f"{metric}_median"] = float(median)
                    record[f"{metric}_q3"] = float(q3)
                summary.append(record)
    return summary


def plot_comparison(rows: list[dict[str, Any]], output: Path) -> None:
    panels = (
        (
            "softmax_gradient_symmetry",
            "raw_gradient_symmetry",
            r"First-batch gradient symmetry $s(\nabla W_{QK})$",
        ),
        (
            "softmax_first_update_symmetry",
            "raw_first_update_symmetry",
            r"First AdamW update symmetry $s(\Delta W_{QK}^{(1)})$",
        ),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.8), sharex=True, sharey=True)
    figure.patch.set_alpha(0.0)
    figure.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.09,
        top=0.84,
        hspace=0.34,
        wspace=0.15,
    )
    for row_index, objective in enumerate(OBJECTIVES):
        for column, (softmax_metric, raw_metric, title) in enumerate(panels):
            axis = axes[row_index, column]
            axis.patch.set_alpha(0.0)
            for dataset in DATASETS:
                selected = [
                    row
                    for row in rows
                    if row["objective"] == objective and row["dataset"] == dataset
                ]
                dimensions = sorted({int(row["dimension"]) for row in selected})
                for architecture, metric, linestyle, marker in (
                    ("softmax", softmax_metric, "-", "o"),
                    ("no softmax", raw_metric, "--", "x"),
                ):
                    medians: list[float] = []
                    lower: list[float] = []
                    upper: list[float] = []
                    for dimension in dimensions:
                        values = np.asarray(
                            [
                                float(row[metric])
                                for row in selected
                                if int(row["dimension"]) == dimension
                            ],
                            dtype=float,
                        )
                        q1, median, q3 = np.percentile(values, [25, 50, 75])
                        medians.append(float(median))
                        lower.append(float(median - q1))
                        upper.append(float(q3 - median))
                    axis.errorbar(
                        dimensions,
                        medians,
                        yerr=np.asarray([lower, upper]),
                        color=COLORS[dataset],
                        linestyle=linestyle,
                        marker=marker,
                        markersize=4.0,
                        linewidth=1.9,
                        elinewidth=1.0,
                        capsize=2.5,
                        label=(
                            f"{DATASET_LABELS[dataset]} · {architecture}"
                            if row_index == 0 and column == 0
                            else None
                        ),
                    )
            axis.set_xscale("log", base=2)
            axis.set_ylim(-0.35, 1.02)
            axis.axhline(0.0, color="#64748B", linewidth=0.8)
            axis.grid(axis="y", alpha=0.18, linewidth=0.7)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(labelsize=8.5)
            axis.set_title(title, fontsize=10.5, fontweight="normal")
            axis.set_xlabel("embedding size", fontsize=10)
            if column == 0:
                axis.set_ylabel(
                    f"{OBJECTIVE_LABELS[objective]}\nsymmetry score", fontsize=10
                )
    ticks = [8, 16, 32, 64, 128, 256]
    for axis in axes[-1]:
        axis.set_xticks(ticks, [str(tick) for tick in ticks])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.97),
        ncol=2,
        frameon=False,
        fontsize=9,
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
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    if len(set(args.dimensions)) != len(args.dimensions):
        raise ValueError("dimensions must not contain duplicates")
    config = ExperimentConfig(
        steps=1000,
        batch_size=32,
        learning_rate=1e-3,
        warmup_steps=0,
        learning_rate_schedule="constant",
    )
    reciprocal_mapping = build_reciprocal_two_cycles(
        config.vocabulary_size, args.seed + 991
    )
    paired_seeds = np.random.SeedSequence(args.seed).spawn(
        len(args.dimensions) * args.repeats
    )
    specifications: list[tuple[int, int, int]] = []
    seed_index = 0
    for dimension in args.dimensions:
        for repeat in range(args.repeats):
            seed = int(paired_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            specifications.append((dimension, repeat, seed))

    rows: list[dict[str, Any]] = []
    for dimension, repeat, seed in specifications:
        for objective in OBJECTIVES:
            for dataset in DATASETS:
                row: dict[str, Any] = {
                    "objective": objective,
                    "dataset": dataset,
                    "dimension": dimension,
                    "repeat": repeat,
                    "seed": seed,
                }
                row.update(
                    first_batch_gradients(
                        dimension,
                        seed,
                        dataset,
                        objective,
                        config,
                        reciprocal_mapping,
                    )
                )
                rows.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "first_step_metrics.csv")
    write_csv(summarize(rows), args.output_dir / "first_step_summary.csv")
    plot_comparison(
        rows,
        args.output_dir
        / "first_step_wqk_geometry_by_embedding_median_iqr.png",
    )
    print(f"Wrote {len(rows)} paired first-step comparisons to {args.output_dir}")


if __name__ == "__main__":
    main()
