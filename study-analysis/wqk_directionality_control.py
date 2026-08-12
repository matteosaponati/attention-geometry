#!/usr/bin/env python3
"""Measure learned W_QK directionality in the four decisive factorial cases.

The two data conditions are reciprocal and irreversible left-to-right.  The
two loss conditions are uniform 15% MLM masking and right-target-only masking
with the same expected number of masked tokens.  Attention remains
bidirectional in both loss conditions.

The primary metric is Definition 3.2 of Saponati et al.:

    d(M) = (row_outlier_mass - column_outlier_mass)
           / (row_outlier_mass + column_outlier_mass).

Rows and columns are outliers when their L2 norm exceeds mean + gamma * std.
Positive values mean row dominance and negative values column dominance.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from directionality_factorial_experiment import (
    build_permutations,
    diagnostic_evaluation,
    make_batch,
)
from one_layer_mlm_symmetry_experiment import (
    AdamW,
    decisive_decomposition,
    effective_wqk,
    forward_backward,
    initialize_model,
    scheduled_learning_rate,
)


Array = np.ndarray
DATA_CONDITIONS = ("reciprocal", "irreversible")
OBJECTIVES = ("bidirectional", "target_only")
GAMMAS = (1.0, 1.5, 2.0)


def gamma_label(gamma: float) -> str:
    return str(gamma).replace(".", "p")


def directionality_details(matrix: Array, gamma: float) -> dict[str, float]:
    """Return the paper directionality score and its constituent statistics."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("directionality requires a nonempty square matrix")
    row_norms = np.linalg.norm(matrix, axis=1).astype(np.float64)
    column_norms = np.linalg.norm(matrix, axis=0).astype(np.float64)
    row_threshold = float(row_norms.mean() + gamma * row_norms.std(ddof=0))
    column_threshold = float(
        column_norms.mean() + gamma * column_norms.std(ddof=0)
    )
    row_outliers = row_norms[row_norms > row_threshold]
    column_outliers = column_norms[column_norms > column_threshold]
    row_mass = float(row_outliers.sum())
    column_mass = float(column_outliers.sum())
    denominator = row_mass + column_mass
    score = 0.0 if denominator == 0.0 else (row_mass - column_mass) / denominator
    return {
        "score": float(np.clip(score, -1.0, 1.0)),
        "row_outlier_mass": row_mass,
        "column_outlier_mass": column_mass,
        "row_outlier_count": float(len(row_outliers)),
        "column_outlier_count": float(len(column_outliers)),
        "row_threshold": row_threshold,
        "column_threshold": column_threshold,
    }


def variance_directionality(matrix: Array) -> float:
    """Threshold-free companion: positive rows, negative columns."""
    row_variance = float(np.var(np.linalg.norm(matrix, axis=1), ddof=0))
    column_variance = float(np.var(np.linalg.norm(matrix, axis=0), ddof=0))
    denominator = row_variance + column_variance
    if denominator == 0.0:
        return 0.0
    return (row_variance - column_variance) / denominator


def matrix_directionality_metrics(prefix: str, matrix: Array) -> dict[str, float]:
    metrics = {f"{prefix}_variance_directionality": variance_directionality(matrix)}
    for gamma in GAMMAS:
        label = gamma_label(gamma)
        details = directionality_details(matrix, gamma)
        for name, value in details.items():
            metrics[f"{prefix}_directionality_{name}_gamma_{label}"] = value
    return metrics


def train_one_condition(
    dimension: int,
    seed: int,
    data_condition: str,
    objective: str,
    args: argparse.Namespace,
    permutations: dict[str, Array],
) -> dict[str, float]:
    spawned = np.random.SeedSequence(seed).spawn(5)
    model_rng = np.random.default_rng(spawned[0])
    train_source_rng = np.random.default_rng(spawned[1])
    train_mask_rng = np.random.default_rng(spawned[2])
    validation_source_rng = np.random.default_rng(spawned[3])
    validation_mask_rng = np.random.default_rng(spawned[4])

    model = initialize_model(
        model_rng, args.vocabulary_size, args.sequence_length, dimension
    )
    initial_wqk = effective_wqk(model).copy()
    optimizer = AdamW(model.parameters())
    started = time.perf_counter()
    for step in range(args.steps):
        inputs, targets, mask = make_batch(
            train_source_rng,
            train_mask_rng,
            args.batch_size,
            args.sequence_length,
            args.vocabulary_size,
            data_condition,
            objective,
            args.mask_probability,
            permutations,
            args.hidden_bits,
        )
        _, _, gradients = forward_backward(model, inputs, targets, mask)
        learning_rate = scheduled_learning_rate(
            step, args.steps, args.warmup_steps, args.learning_rate
        )
        optimizer.step(model.parameters(), gradients, learning_rate)

    final_wqk = effective_wqk(model).copy()
    update_wqk = final_wqk - initial_wqk
    metrics = decisive_decomposition(initial_wqk, final_wqk)
    metrics.update(matrix_directionality_metrics("initial", initial_wqk))
    metrics.update(matrix_directionality_metrics("update", update_wqk))
    metrics.update(matrix_directionality_metrics("final", final_wqk))
    metrics.update(
        diagnostic_evaluation(
            model,
            validation_source_rng,
            validation_mask_rng,
            args.validation_batches,
            args.batch_size,
            args.sequence_length,
            args.vocabulary_size,
            data_condition,
            args.mask_probability,
            permutations,
            args.hidden_bits,
        )
    )
    metrics["elapsed_seconds"] = time.perf_counter() - started
    metrics["dimension"] = float(dimension)
    return metrics


def summarize(rows: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
    excluded = {"objective", "data_condition", "repeat", "seed", "dimension"}
    metric_names = [name for name in rows[0] if name not in excluded]
    output: list[dict[str, float | str]] = []
    dimensions = sorted({int(row["dimension"]) for row in rows})
    for objective in OBJECTIVES:
        for data_condition in DATA_CONDITIONS:
            for dimension in dimensions:
                selected = [
                    row
                    for row in rows
                    if row["objective"] == objective
                    and row["data_condition"] == data_condition
                    and int(row["dimension"]) == dimension
                ]
                record: dict[str, float | str] = {
                    "objective": objective,
                    "data_condition": data_condition,
                    "dimension": float(dimension),
                    "repeats": float(len(selected)),
                }
                for metric in metric_names:
                    values = np.asarray([float(row[metric]) for row in selected])
                    record[f"{metric}_mean"] = float(values.mean())
                    record[f"{metric}_std"] = float(
                        values.std(ddof=1) if len(values) > 1 else 0.0
                    )
                output.append(record)
    return output


def write_csv(rows: list[dict[str, float | str]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selected_series(
    summary: list[dict[str, float | str]], objective: str, data_condition: str
) -> list[dict[str, float | str]]:
    rows = [
        row
        for row in summary
        if row["objective"] == objective
        and row["data_condition"] == data_condition
    ]
    return sorted(rows, key=lambda row: float(row["dimension"]))


def setup_axis(axis: plt.Axes, dimensions: Array) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks(dimensions, [str(int(value)) for value in dimensions])
    axis.set_xlabel("Embedding dimension = WQK size")
    axis.set_ylim(-1.05, 1.05)
    axis.axhline(0.0, color="#64748b", linewidth=0.9)
    axis.grid(alpha=0.22)


def plot_four_conditions(
    summary: list[dict[str, float | str]],
    metric: str,
    title: str,
    ylabel: str,
    path: Path,
) -> None:
    dimensions = np.asarray(
        sorted({int(float(row["dimension"])) for row in summary}), dtype=float
    )
    styles = {
        ("bidirectional", "reciprocal"): ("#2563eb", "o", "-"),
        ("bidirectional", "irreversible"): ("#16a34a", "^", "-"),
        ("target_only", "reciprocal"): ("#9333ea", "s", "--"),
        ("target_only", "irreversible"): ("#ea580c", "D", "--"),
    }
    labels = {
        ("bidirectional", "reciprocal"): "Reciprocal data · uniform masks",
        ("bidirectional", "irreversible"): "Irreversible data · uniform masks",
        ("target_only", "reciprocal"): "Reciprocal data · target-only",
        ("target_only", "irreversible"): "Irreversible data · target-only",
    }
    fig, axis = plt.subplots(figsize=(9.8, 5.5), constrained_layout=True)
    for condition, (color, marker, linestyle) in styles.items():
        rows = selected_series(summary, *condition)
        means = np.asarray([float(row[f"{metric}_mean"]) for row in rows])
        stds = np.asarray([float(row[f"{metric}_std"]) for row in rows])
        axis.errorbar(
            dimensions,
            means,
            yerr=stds,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.8,
            capsize=2.5,
            label=labels[condition],
        )
    setup_axis(axis, dimensions)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend(frameon=False, ncol=2, loc="lower left")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_gamma_robustness(
    summary: list[dict[str, float | str]], path: Path
) -> None:
    dimensions = np.asarray(
        sorted({int(float(row["dimension"])) for row in summary}), dtype=float
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)
    panel_conditions = (
        ("bidirectional", "reciprocal"),
        ("bidirectional", "irreversible"),
        ("target_only", "reciprocal"),
        ("target_only", "irreversible"),
    )
    titles = (
        "Reciprocal · uniform masks",
        "Irreversible · uniform masks",
        "Reciprocal · target-only",
        "Irreversible · target-only",
    )
    colors = ("#2563eb", "#9333ea", "#ea580c")
    for axis, condition, title in zip(axes.flat, panel_conditions, titles):
        rows = selected_series(summary, *condition)
        for gamma, color in zip(GAMMAS, colors):
            metric = f"update_directionality_score_gamma_{gamma_label(gamma)}"
            means = np.asarray([float(row[f"{metric}_mean"]) for row in rows])
            axis.plot(
                dimensions,
                means,
                color=color,
                marker="o",
                linewidth=1.6,
                label=rf"$\gamma={gamma:g}$",
            )
        setup_axis(axis, dimensions)
        axis.set_title(title)
        axis.set_ylabel("Update directionality")
    axes[0, 0].legend(frameon=False, ncol=3)
    fig.suptitle("Threshold robustness of cumulative-update directionality")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_symmetry_directionality(
    rows: list[dict[str, float | str]], path: Path
) -> None:
    colors = {"reciprocal": "#2563eb", "irreversible": "#ea580c"}
    markers = {"bidirectional": "o", "target_only": "s"}
    fig, axis = plt.subplots(figsize=(8.2, 6.2), constrained_layout=True)
    for objective in OBJECTIVES:
        for data_condition in DATA_CONDITIONS:
            selected = [
                row
                for row in rows
                if row["objective"] == objective
                and row["data_condition"] == data_condition
            ]
            axis.scatter(
                [float(row["cumulative_update_score"]) for row in selected],
                [float(row["update_directionality_score_gamma_1p0"]) for row in selected],
                s=34,
                alpha=0.78,
                color=colors[data_condition],
                marker=markers[objective],
                label=(
                    f"{data_condition.capitalize()} · "
                    f"{'uniform masks' if objective == 'bidirectional' else 'target-only'}"
                ),
            )
    axis.axhline(0.0, color="#64748b", linewidth=0.9)
    axis.axvline(0.0, color="#64748b", linewidth=0.9)
    axis.set_xlim(-1.05, 1.05)
    axis.set_ylim(-1.05, 1.05)
    axis.set_xlabel("Cumulative-update symmetry score")
    axis.set_ylabel(r"Cumulative-update directionality ($\gamma=1$)")
    axis.set_title("Symmetry and directionality are distinct learned structures")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def write_config(args: argparse.Namespace, path: Path) -> None:
    text = f"""# WQK directionality control

- Architecture, optimizer, data generator, validation, and seeds match the
  preceding directionality factorial experiment.
- Dimensions: {', '.join(map(str, args.dimensions))}.
- {args.steps} AdamW steps, peak learning rate {args.learning_rate}, batch size
  {args.batch_size}, and {args.repeats} paired seeds per condition and width.
- Four cases: reciprocal versus irreversible data crossed with uniform 15%
  masking versus right-target-only masking. Attention is non-causal throughout.
- Primary directionality score: Definition 3.2 with gamma = 1.0.
- Threshold robustness: gamma in {GAMMAS}.
- The threshold-free variance contrast is
  (Var(row norms) - Var(column norms)) / their sum, with the same sign convention.
"""
    path.write_text(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dimensions",
        type=int,
        nargs="+",
        default=[8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256],
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--vocabulary-size", type=int, default=256)
    parser.add_argument("--hidden-bits", type=int, default=1)
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--validation-batches", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/wqk_directionality_control"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sequence_length != 16 or args.vocabulary_size != 256:
        raise ValueError("this matched control uses length 16 and vocabulary 256")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    permutations = build_permutations(args.vocabulary_size, args.seed + 991)
    run_seeds = np.random.SeedSequence(args.seed).spawn(
        len(args.dimensions) * args.repeats
    )
    rows: list[dict[str, float | str]] = []
    seed_index = 0
    started = time.perf_counter()
    for dimension in args.dimensions:
        for repeat in range(args.repeats):
            seed = int(run_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            for objective in OBJECTIVES:
                for data_condition in DATA_CONDITIONS:
                    metrics = train_one_condition(
                        dimension,
                        seed,
                        data_condition,
                        objective,
                        args,
                        permutations,
                    )
                    row: dict[str, float | str] = dict(metrics)
                    row.update(
                        objective=objective,
                        data_condition=data_condition,
                        repeat=float(repeat),
                        seed=float(seed),
                    )
                    rows.append(row)
                    print(
                        f"{objective:13s} {data_condition:12s} d={dimension:3d} "
                        f"rep={repeat + 1}/{args.repeats} "
                        f"sU={metrics['cumulative_update_score']:+.3f} "
                        f"dU={metrics['update_directionality_score_gamma_1p0']:+.3f} "
                        f"dF={metrics['final_directionality_score_gamma_1p0']:+.3f}",
                        flush=True,
                    )

    summary = summarize(rows)
    write_csv(rows, args.output_dir / "directionality_metrics.csv")
    write_csv(summary, args.output_dir / "directionality_summary.csv")
    write_config(args, args.output_dir / "experiment_config.md")
    plot_four_conditions(
        summary,
        "update_directionality_score_gamma_1p0",
        "Directionality of the learned WQK update",
        r"Cumulative-update directionality, $d(U_{QK})$",
        args.output_dir / "update_directionality_vs_dimension.png",
    )
    plot_four_conditions(
        summary,
        "final_directionality_score_gamma_1p0",
        "Directionality of the final WQK matrix",
        r"Final directionality, $d(W_{QK})$",
        args.output_dir / "final_directionality_vs_dimension.png",
    )
    plot_four_conditions(
        summary,
        "update_variance_directionality",
        "Threshold-free row/column variance contrast of the WQK update",
        "Variance directionality",
        args.output_dir / "update_variance_directionality_vs_dimension.png",
    )
    plot_gamma_robustness(
        summary, args.output_dir / "update_directionality_gamma_robustness.png"
    )
    plot_symmetry_directionality(
        rows, args.output_dir / "symmetry_directionality_scatter.png"
    )
    print(
        f"Completed {len(rows)} trainings in {time.perf_counter() - started:.1f}s; "
        f"outputs written to {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
