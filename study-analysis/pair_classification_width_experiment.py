#!/usr/bin/env python3
"""Capacity-sensitive bidirectional classification with one attention layer.

A fixed synthetic teacher defines a symmetric binary relation among tokens via
a rank-R bilinear matrix.  The student sees disjoint training and test token
pairs and classifies each pair using the raw compatibility score of one
self-attention layer:

    logit(i, j) = (E_i W_Q) dot (E_j W_K) / sqrt(d).

Both (i,j) and (j,i) are included in every loss, making training explicitly
bidirectional.  There is no MLP and no hidden classification network.  The
effective student relation has rank at most d, so increasing d should improve
classification until it reaches the teacher's intrinsic rank.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from one_layer_mlm_symmetry_experiment import AdamW, decisive_decomposition


Array = np.ndarray


def make_dataset(
    seed: int,
    vocabulary_size: int,
    teacher_rank: int,
    train_fraction: float,
) -> tuple[Array, Array, Array, Array]:
    rng = np.random.default_rng(seed)
    teacher_features = rng.standard_normal((vocabulary_size, teacher_rank))
    signs = np.ones(teacher_rank)
    signs[teacher_rank // 2 :] = -1.0
    rng.shuffle(signs)
    teacher_scores = (
        (teacher_features * signs) @ teacher_features.T / math.sqrt(teacher_rank)
    )

    first, second = np.triu_indices(vocabulary_size, k=1)
    pairs = np.column_stack([first, second]).astype(np.int64)
    relation_scores = teacher_scores[first, second]
    # A median split gives an exactly balanced binary classification problem.
    labels = (relation_scores > np.median(relation_scores)).astype(np.float32)
    permutation = rng.permutation(len(pairs))
    split = int(train_fraction * len(pairs))
    train_indices, test_indices = permutation[:split], permutation[split:]
    return (
        pairs[train_indices],
        labels[train_indices],
        pairs[test_indices],
        labels[test_indices],
    )


def initialize_student(
    rng: np.random.Generator, vocabulary_size: int, dimension: int
) -> dict[str, Array]:
    dtype = np.float32
    return {
        "embedding": rng.standard_normal(
            (vocabulary_size, dimension), dtype=dtype
        ),
        "wq": rng.standard_normal((dimension, dimension), dtype=dtype)
        / math.sqrt(dimension),
        "wk": rng.standard_normal((dimension, dimension), dtype=dtype)
        / math.sqrt(dimension),
        "bias": np.zeros(1, dtype=dtype),
    }


def sigmoid(values: Array) -> Array:
    output = np.empty_like(values)
    positive = values >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


def logits_for_pairs(parameters: dict[str, Array], pairs: Array) -> tuple[Array, Array]:
    embedding, wq, wk = parameters["embedding"], parameters["wq"], parameters["wk"]
    dimension = wq.shape[0]
    first, second = embedding[pairs[:, 0]], embedding[pairs[:, 1]]
    q_first, q_second = first @ wq, second @ wq
    k_first, k_second = first @ wk, second @ wk
    forward = np.sum(q_first * k_second, axis=1) / math.sqrt(dimension) + parameters["bias"][0]
    reverse = np.sum(q_second * k_first, axis=1) / math.sqrt(dimension) + parameters["bias"][0]
    return forward, reverse


def loss_and_gradients(
    parameters: dict[str, Array], pairs: Array, labels: Array
) -> tuple[float, float, dict[str, Array]]:
    embedding, wq, wk = parameters["embedding"], parameters["wq"], parameters["wk"]
    dimension = wq.shape[0]
    scale = 1.0 / math.sqrt(dimension)
    first_ids, second_ids = pairs[:, 0], pairs[:, 1]
    first, second = embedding[first_ids], embedding[second_ids]
    q_first, q_second = first @ wq, second @ wq
    k_first, k_second = first @ wk, second @ wk
    forward = np.sum(q_first * k_second, axis=1) * scale + parameters["bias"][0]
    reverse = np.sum(q_second * k_first, axis=1) * scale + parameters["bias"][0]
    all_logits = np.concatenate([forward, reverse])
    all_labels = np.concatenate([labels, labels])
    probabilities = sigmoid(all_logits)
    loss = float(
        np.mean(
            np.maximum(all_logits, 0.0)
            - all_logits * all_labels
            + np.log1p(np.exp(-np.abs(all_logits)))
        )
    )
    accuracy = float(np.mean((probabilities >= 0.5) == all_labels))

    derivative = (probabilities - all_labels) / len(all_labels)
    d_forward = derivative[: len(labels)]
    d_reverse = derivative[len(labels) :]
    dq_first = d_forward[:, None] * k_second * scale
    dk_second = d_forward[:, None] * q_first * scale
    dq_second = d_reverse[:, None] * k_first * scale
    dk_first = d_reverse[:, None] * q_second * scale

    gradients = {
        "embedding": np.zeros_like(embedding),
        "wq": first.T @ dq_first + second.T @ dq_second,
        "wk": second.T @ dk_second + first.T @ dk_first,
        "bias": np.array([derivative.sum()], dtype=np.float32),
    }
    d_first = dq_first @ wq.T + dk_first @ wk.T
    d_second = dq_second @ wq.T + dk_second @ wk.T
    np.add.at(gradients["embedding"], first_ids, d_first)
    np.add.at(gradients["embedding"], second_ids, d_second)
    return loss, accuracy, gradients


def evaluate(
    parameters: dict[str, Array], pairs: Array, labels: Array
) -> tuple[float, float, float, float]:
    forward, reverse = logits_for_pairs(parameters, pairs)
    logits = 0.5 * (forward + reverse)
    probabilities = sigmoid(logits)
    loss = float(
        np.mean(
            np.maximum(logits, 0.0)
            - logits * labels
            + np.log1p(np.exp(-np.abs(logits)))
        )
    )
    accuracy = float(np.mean((probabilities >= 0.5) == labels))
    order = np.argsort(probabilities)
    ranks = np.empty(len(probabilities), dtype=np.float64)
    ranks[order] = np.arange(1, len(probabilities) + 1)
    positive = labels == 1
    positive_count = int(positive.sum())
    negative_count = len(labels) - positive_count
    auc = float(
        (ranks[positive].sum() - positive_count * (positive_count + 1) / 2.0)
        / (positive_count * negative_count)
    )
    directional_disagreement = float(np.mean(np.abs(sigmoid(forward) - sigmoid(reverse))))
    return loss, accuracy, auc, directional_disagreement


def learning_rate(step: int, steps: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * max(0.0, (steps - step) / max(1, steps - warmup))


def train_run(
    dimension: int,
    seed: int,
    train_pairs: Array,
    train_labels: Array,
    test_pairs: Array,
    test_labels: Array,
    vocabulary_size: int,
    steps: int,
    batch_size: int,
    peak_learning_rate: float,
    warmup_steps: int,
    log_every: int,
) -> tuple[dict[str, float], list[tuple[int, float, float]]]:
    rng = np.random.default_rng(seed)
    parameters = initialize_student(rng, vocabulary_size, dimension)
    initial_wqk = (parameters["wq"] @ parameters["wk"].T).copy()
    optimizer = AdamW(parameters, weight_decay=0.001)
    history: list[tuple[int, float, float]] = []

    for step in range(steps):
        indices = rng.integers(0, len(train_pairs), size=batch_size)
        loss, accuracy, gradients = loss_and_gradients(
            parameters, train_pairs[indices], train_labels[indices]
        )
        optimizer.step(
            parameters,
            gradients,
            learning_rate(step, steps, warmup_steps, peak_learning_rate),
        )
        if step == 0 or (step + 1) % log_every == 0 or step + 1 == steps:
            history.append((step + 1, loss, accuracy))

    train_loss, train_accuracy, _, _ = evaluate(parameters, train_pairs, train_labels)
    test_loss, test_accuracy, test_auc, disagreement = evaluate(
        parameters, test_pairs, test_labels
    )
    final_wqk = parameters["wq"] @ parameters["wk"].T
    metrics = decisive_decomposition(initial_wqk, final_wqk)
    metrics.update(
        {
            "dimension": float(dimension),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_auc": test_auc,
            "directional_probability_disagreement": disagreement,
        }
    )
    return metrics, history


def summarize(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    dimensions = sorted({int(row["dimension"]) for row in rows})
    metrics = [
        "train_accuracy",
        "test_accuracy",
        "test_loss",
        "test_auc",
        "final_score",
        "cumulative_update_score",
        "relative_update_energy_lambda",
        "directional_probability_disagreement",
    ]
    output = []
    for dimension in dimensions:
        selected = [row for row in rows if int(row["dimension"]) == dimension]
        result: dict[str, float] = {"dimension": float(dimension), "repeats": float(len(selected))}
        for metric in metrics:
            values = np.array([row[metric] for row in selected])
            result[f"{metric}_mean"] = float(values.mean())
            result[f"{metric}_std"] = float(values.std(ddof=1) if len(values) > 1 else 0.0)
        output.append(result)
    return output


def plot_results(summary: list[dict[str, float]], teacher_rank: int, output_path: Path) -> None:
    dimensions = np.array([row["dimension"] for row in summary])
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)

    for metric, label, style in [
        ("train_accuracy", "Training pairs", "s--"),
        ("test_accuracy", "Held-out pairs", "o-"),
    ]:
        axes[0, 0].errorbar(
            dimensions,
            [row[f"{metric}_mean"] for row in summary],
            yerr=[row[f"{metric}_std"] for row in summary],
            fmt=style,
            capsize=3,
            label=label,
        )
    axes[0, 0].axhline(0.5, color="#64748b", linewidth=0.8, linestyle=":")
    axes[0, 0].axvline(teacher_rank, color="#dc2626", linewidth=1.0, linestyle=":", label="Teacher rank")
    axes[0, 0].set_ylabel("Classification accuracy")
    axes[0, 0].set_ylim(0.45, 1.01)
    axes[0, 0].legend(frameon=False)

    axes[0, 1].errorbar(
        dimensions,
        [row["test_auc_mean"] for row in summary],
        yerr=[row["test_auc_std"] for row in summary],
        fmt="o-",
        capsize=3,
        color="#7c3aed",
    )
    axes[0, 1].axhline(0.5, color="#64748b", linewidth=0.8, linestyle=":")
    axes[0, 1].set_ylabel("Held-out ROC-AUC")
    axes[0, 1].set_ylim(0.45, 1.01)

    axes[1, 0].errorbar(
        dimensions,
        [row["final_score_mean"] for row in summary],
        yerr=[row["final_score_std"] for row in summary],
        fmt="o-",
        capsize=3,
        label="Final WQK",
    )
    axes[1, 0].errorbar(
        dimensions,
        [row["cumulative_update_score_mean"] for row in summary],
        yerr=[row["cumulative_update_score_std"] for row in summary],
        fmt="s--",
        capsize=3,
        label="Cumulative update U",
    )
    axes[1, 0].axhline(0, color="#64748b", linewidth=0.8)
    axes[1, 0].set_ylabel("Symmetry score")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].errorbar(
        dimensions,
        [row["relative_update_energy_lambda_mean"] for row in summary],
        yerr=[row["relative_update_energy_lambda_std"] for row in summary],
        fmt="o-",
        capsize=3,
        color="#ea580c",
    )
    axes[1, 1].set_ylabel(r"Relative update energy, $\lambda$")

    for axis in axes.ravel():
        axis.set_xscale("log", base=2)
        axis.set_xticks(dimensions, [str(int(value)) for value in dimensions])
        axis.set_xlabel("Embedding dimension = WQK size")
        axis.grid(alpha=0.22)
    fig.suptitle(
        "One-layer attention on a capacity-sensitive bidirectional relation task",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_training(
    histories: dict[int, list[list[tuple[int, float, float]]]], output_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
    for dimension, repeated in histories.items():
        values = np.asarray(repeated)
        steps = values[0, :, 0]
        axes[0].plot(steps, values[:, :, 1].mean(axis=0), label=f"d={dimension}")
        axes[1].plot(steps, values[:, :, 2].mean(axis=0), label=f"d={dimension}")
    axes[0].set_ylabel("Minibatch classification loss")
    axes[1].set_ylabel("Minibatch classification accuracy")
    axes[1].set_ylim(0.45, 1.01)
    for axis in axes:
        axis.set_xlabel("Optimizer step")
        axis.grid(alpha=0.22)
        axis.legend(frameon=False)
    fig.suptitle("Training curves for the token-pair relation task", fontsize=14)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_csv(rows: list[dict[str, float]], output_path: Path) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    parser.add_argument("--vocabulary-size", type=int, default=128)
    parser.add_argument("--teacher-rank", type=int, default=32)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("results/pair_classification"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_pairs, train_labels, test_pairs, test_labels = make_dataset(
        args.seed,
        args.vocabulary_size,
        args.teacher_rank,
        args.train_fraction,
    )
    run_seeds = np.random.SeedSequence(args.seed + 1).spawn(
        len(args.dimensions) * args.repeats
    )
    rows: list[dict[str, float]] = []
    histories: dict[int, list[list[tuple[int, float, float]]]] = {
        dimension: [] for dimension in args.dimensions
    }
    seed_index = 0
    for dimension in args.dimensions:
        for repeat in range(args.repeats):
            seed = int(run_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            metrics, history = train_run(
                dimension,
                seed,
                train_pairs,
                train_labels,
                test_pairs,
                test_labels,
                args.vocabulary_size,
                args.steps,
                args.batch_size,
                args.learning_rate,
                args.warmup_steps,
                args.log_every,
            )
            metrics["repeat"] = float(repeat)
            metrics["seed"] = float(seed)
            rows.append(metrics)
            histories[dimension].append(history)
            print(
                f"d={dimension:3d} repeat={repeat + 1}/{args.repeats} "
                f"train={metrics['train_accuracy']:.3f} "
                f"test={metrics['test_accuracy']:.3f} "
                f"sym={metrics['final_score']:+.3f}",
                flush=True,
            )

    summary = summarize(rows)
    write_csv(rows, args.output_dir / "all_runs.csv")
    write_csv(summary, args.output_dir / "summary.csv")
    plot_results(summary, args.teacher_rank, args.output_dir / "performance_vs_width.png")
    plot_training(histories, args.output_dir / "training_curves.png")
    print(f"Outputs written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
