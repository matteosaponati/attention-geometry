"""Matched causal control for reciprocal versus directed token relations.

Both conditions use the same latent codewords, partner positions, token entropy,
mask realizations, model initializations, and optimization budget.  They differ
only in the token permutation relating each pair of partner positions:

* reciprocal: a fixed-point-free involution, P == P^{-1};
* directed: disjoint four-cycles, P != P^{-1}.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from one_layer_mlm_symmetry_experiment import train_one_size


Array = np.ndarray
CONDITIONS = ("reciprocal", "directed")


def build_permutations(vocabulary_size: int, seed: int) -> dict[str, Array]:
    if vocabulary_size % 4:
        raise ValueError("vocabulary size must be divisible by four")
    order = np.random.default_rng(seed).permutation(vocabulary_size)

    reciprocal = np.empty(vocabulary_size, dtype=np.int64)
    pairs = order.reshape(-1, 2)
    reciprocal[pairs[:, 0]] = pairs[:, 1]
    reciprocal[pairs[:, 1]] = pairs[:, 0]

    directed = np.empty(vocabulary_size, dtype=np.int64)
    cycles = order.reshape(-1, 4)
    for cycle in cycles:
        directed[cycle] = np.roll(cycle, -1)

    assert np.array_equal(reciprocal[reciprocal], np.arange(vocabulary_size))
    assert not np.array_equal(directed[directed], np.arange(vocabulary_size))
    return {"reciprocal": reciprocal, "directed": directed}


def build_sequence_banks(
    codebook_size: int,
    sequence_length: int,
    vocabulary_size: int,
    seed: int,
) -> dict[str, Array]:
    if sequence_length % 2:
        raise ValueError("sequence length must be even")
    rng = np.random.default_rng(seed)
    latent = rng.integers(
        0,
        vocabulary_size,
        size=(codebook_size, sequence_length // 2),
        dtype=np.int64,
    )
    permutations = build_permutations(vocabulary_size, seed + 1)
    return {
        condition: np.concatenate(
            [latent, permutation[latent[:, ::-1]]], axis=1
        )
        for condition, permutation in permutations.items()
    }


def summarize(rows: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
    metrics = (
        "validation_accuracy",
        "validation_loss",
        "final_score",
        "cumulative_update_score",
        "relative_update_energy_lambda",
        "normalized_numerator_cross",
        "normalized_denominator_cross",
    )
    output: list[dict[str, float | str]] = []
    dimensions = sorted({int(row["dimension"]) for row in rows})
    for condition in CONDITIONS:
        for dimension in dimensions:
            selected = [
                row
                for row in rows
                if row["condition"] == condition
                and int(row["dimension"]) == dimension
            ]
            record: dict[str, float | str] = {
                "condition": condition,
                "dimension": float(dimension),
                "repeats": float(len(selected)),
            }
            for metric in metrics:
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


def format_width_axis(axis: plt.Axes, dimensions: Array) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks(dimensions, [str(int(value)) for value in dimensions])
    axis.set_xlabel("Embedding dimension = WQK size")
    axis.grid(alpha=0.22)


def plot_metric(
    axis: plt.Axes,
    summary_rows: list[dict[str, float | str]],
    metric: str,
    ylabel: str,
    dimensions: Array,
) -> None:
    styles = {
        "reciprocal": ("#2563eb", "o", "-"),
        "directed": ("#dc2626", "s", "--"),
    }
    for condition in CONDITIONS:
        selected = [row for row in summary_rows if row["condition"] == condition]
        selected.sort(key=lambda row: float(row["dimension"]))
        means = np.asarray([float(row[f"{metric}_mean"]) for row in selected])
        stds = np.asarray([float(row[f"{metric}_std"]) for row in selected])
        color, marker, linestyle = styles[condition]
        axis.plot(
            dimensions,
            means,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.8,
            label=condition.capitalize(),
        )
        for dimension, mean, std in zip(dimensions, means, stds):
            axis.plot(
                [dimension, dimension],
                [mean - std, mean + std],
                color=color,
                linewidth=1.2,
            )
    axis.set_ylabel(ylabel)
    format_width_axis(axis, dimensions)


def make_plots(summary_rows: list[dict[str, float | str]], output_dir: Path) -> None:
    dimensions = np.asarray(
        sorted({int(row["dimension"]) for row in summary_rows}), dtype=float
    )

    specifications = (
        (
            "validation_accuracy",
            "Masked-token validation accuracy",
            "matched_accuracy_vs_dimension.png",
            "Matched task performance",
        ),
        (
            "final_score",
            "Final WQK symmetry score",
            "matched_final_symmetry_vs_dimension.png",
            "Final WQK symmetry",
        ),
        (
            "cumulative_update_score",
            "Cumulative-update symmetry score",
            "matched_update_symmetry_vs_dimension.png",
            "Symmetry of the learned WQK update",
        ),
    )
    for metric, ylabel, filename, title in specifications:
        fig, axis = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
        plot_metric(axis, summary_rows, metric, ylabel, dimensions)
        if metric == "validation_accuracy":
            axis.set_ylim(0.0, 1.0)
        else:
            axis.axhline(0.0, color="#64748b", linewidth=0.8)
            axis.set_ylim(-1.0, 1.0)
        axis.set_title(title)
        axis.legend(frameon=False)
        fig.savefig(output_dir / filename, dpi=220)
        plt.close(fig)

    decomposition_metrics = (
        ("relative_update_energy_lambda", r"Relative update energy, $\lambda$"),
        ("normalized_numerator_cross", "Symmetry cross / initial energy"),
        ("normalized_denominator_cross", "Energy cross / initial energy"),
    )
    all_means_and_stds = []
    for metric, _ in decomposition_metrics:
        for row in summary_rows:
            all_means_and_stds.extend(
                [
                    float(row[f"{metric}_mean"]) - float(row[f"{metric}_std"]),
                    float(row[f"{metric}_mean"]) + float(row[f"{metric}_std"]),
                ]
            )
    low = min(0.0, min(all_means_and_stds))
    high = max(all_means_and_stds)
    pad = 0.07 * max(high - low, 0.1)
    shared_limits = (low - pad, high + pad)

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), constrained_layout=True)
    for axis, (metric, ylabel) in zip(axes, decomposition_metrics):
        plot_metric(axis, summary_rows, metric, ylabel, dimensions)
        axis.axhline(0.0, color="#64748b", linewidth=0.8)
        axis.set_ylim(*shared_limits)
    axes[0].legend(frameon=False)
    fig.suptitle("Exact initialization-update decomposition", fontsize=14)
    fig.savefig(output_dir / "matched_decomposition_vs_dimension.png", dpi=220)
    plt.close(fig)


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
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument("--codebook-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--validation-batches", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/matched_reciprocity_control"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    banks = build_sequence_banks(
        args.codebook_size,
        args.sequence_length,
        args.vocabulary_size,
        args.seed + 991,
    )
    run_seeds = np.random.SeedSequence(args.seed).spawn(
        len(args.dimensions) * args.repeats
    )
    rows: list[dict[str, float | str]] = []
    seed_index = 0
    start = time.perf_counter()
    for dimension in args.dimensions:
        for repeat in range(args.repeats):
            seed = int(run_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            for condition in CONDITIONS:
                metrics, _ = train_one_size(
                    dimension=dimension,
                    seed=seed,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    sequence_length=args.sequence_length,
                    vocabulary_size=args.vocabulary_size,
                    mask_probability=args.mask_probability,
                    peak_learning_rate=args.learning_rate,
                    warmup_steps=args.warmup_steps,
                    log_every=args.steps,
                    validation_batches=args.validation_batches,
                    token_probabilities=None,
                    sequence_bank=banks[condition],
                )
                row: dict[str, float | str] = dict(metrics)
                row.update(
                    condition=condition,
                    repeat=float(repeat),
                    seed=float(seed),
                )
                rows.append(row)
                print(
                    f"{condition:10s} d={dimension:3d} "
                    f"repeat={repeat + 1}/{args.repeats} "
                    f"acc={metrics['validation_accuracy']:.3f} "
                    f"s(U)={metrics['cumulative_update_score']:+.3f} "
                    f"s(final)={metrics['final_score']:+.3f}",
                    flush=True,
                )

    summary_rows = summarize(rows)
    write_csv(rows, args.output_dir / "matched_metrics.csv")
    write_csv(summary_rows, args.output_dir / "matched_summary.csv")
    make_plots(summary_rows, args.output_dir)
    print(
        f"Completed {len(rows)} trainings in {time.perf_counter() - start:.1f}s; "
        f"outputs written to {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
