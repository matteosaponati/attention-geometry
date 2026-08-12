"""Factorial control of data reciprocity and masked-gradient directionality.

Data structures:
  reciprocal    -- a fixed-point-free involution, P == inverse(P)
  directed      -- disjoint four-cycles, P != inverse(P), but still bijective
  irreversible  -- right tokens discard one independent bit from each source

Training objectives:
  bidirectional -- mask 15% of all positions
  target_only   -- mask 30% of the right half (same 2.4 expected masks/sequence)

All sequences are generated online.  Every token position has a uniform
256-token marginal distribution in every data condition.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from one_layer_mlm_symmetry_experiment import (
    AdamW,
    decisive_decomposition,
    effective_wqk,
    forward_backward,
    forward_only,
    initialize_model,
    scheduled_learning_rate,
)


Array = np.ndarray
DATA_CONDITIONS = ("reciprocal", "directed", "irreversible")
OBJECTIVES = ("bidirectional", "target_only")


def build_permutations(vocabulary_size: int, seed: int) -> dict[str, Array]:
    if vocabulary_size % 4:
        raise ValueError("vocabulary size must be divisible by four")
    order = np.random.default_rng(seed).permutation(vocabulary_size)

    reciprocal = np.empty(vocabulary_size, dtype=np.int64)
    pairs = order.reshape(-1, 2)
    reciprocal[pairs[:, 0]] = pairs[:, 1]
    reciprocal[pairs[:, 1]] = pairs[:, 0]

    directed = np.empty(vocabulary_size, dtype=np.int64)
    for cycle in order.reshape(-1, 4):
        directed[cycle] = np.roll(cycle, -1)

    assert np.array_equal(reciprocal[reciprocal], np.arange(vocabulary_size))
    assert not np.array_equal(directed[directed], np.arange(vocabulary_size))
    return {"reciprocal": reciprocal, "directed": directed}


def make_sequences(
    sources: Array,
    data_condition: str,
    permutations: dict[str, Array],
    vocabulary_size: int,
    hidden_bits: int,
) -> Array:
    if data_condition in permutations:
        right = permutations[data_condition][sources]
    elif data_condition == "irreversible":
        retained_cardinality = vocabulary_size >> hidden_bits
        retained = sources >> hidden_bits
        neighbor_bits = np.roll(retained, -1, axis=1) & ((1 << hidden_bits) - 1)
        right = retained + retained_cardinality * neighbor_bits
    else:
        raise ValueError(f"unknown data condition: {data_condition}")
    return np.concatenate([sources, right[:, ::-1]], axis=1)


def sample_mask(
    rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    objective: str,
    mask_probability: float,
) -> Array:
    half = sequence_length // 2
    mask = np.zeros((batch_size, sequence_length), dtype=bool)
    if objective == "bidirectional":
        mask[:] = rng.random(mask.shape) < mask_probability
    elif objective == "target_only":
        target_probability = mask_probability * sequence_length / half
        mask[:, half:] = rng.random((batch_size, half)) < target_probability
    else:
        raise ValueError(f"unknown objective: {objective}")
    empty = np.flatnonzero(~mask.any(axis=1))
    if len(empty):
        if objective == "bidirectional":
            positions = rng.integers(0, sequence_length, size=len(empty))
        else:
            positions = rng.integers(half, sequence_length, size=len(empty))
        mask[empty, positions] = True
    return mask


def make_batch(
    source_rng: np.random.Generator,
    mask_rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
    data_condition: str,
    objective: str,
    mask_probability: float,
    permutations: dict[str, Array],
    hidden_bits: int,
) -> tuple[Array, Array, Array]:
    sources = source_rng.integers(
        0,
        vocabulary_size,
        size=(batch_size, sequence_length // 2),
        dtype=np.int64,
    )
    targets = make_sequences(
        sources, data_condition, permutations, vocabulary_size, hidden_bits
    )
    mask = sample_mask(
        mask_rng, batch_size, sequence_length, objective, mask_probability
    )
    inputs = targets.copy()
    inputs[mask] = vocabulary_size
    return inputs, targets, mask


def diagnostic_evaluation(
    model,
    source_rng: np.random.Generator,
    mask_rng: np.random.Generator,
    batches: int,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
    data_condition: str,
    mask_probability: float,
    permutations: dict[str, Array],
    hidden_bits: int,
) -> dict[str, float]:
    half = sequence_length // 2
    totals = {"overall": 0.0, "source": 0.0, "target": 0.0}
    counts = {"overall": 0, "source": 0, "target": 0}
    total_loss = 0.0
    loss_count = 0
    for _ in range(batches):
        inputs, targets, mask = make_batch(
            source_rng,
            mask_rng,
            batch_size,
            sequence_length,
            vocabulary_size,
            data_condition,
            "bidirectional",
            mask_probability,
            permutations,
            hidden_bits,
        )
        loss, accuracy = forward_only(model, inputs, targets, mask)
        count = int(mask.sum())
        total_loss += loss * count
        loss_count += count
        totals["overall"] += accuracy * count
        counts["overall"] += count

        source_mask = mask.copy()
        source_mask[:, half:] = False
        target_mask = mask.copy()
        target_mask[:, :half] = False
        for name, selected_mask in (("source", source_mask), ("target", target_mask)):
            selected_count = int(selected_mask.sum())
            if selected_count:
                _, selected_accuracy = forward_only(
                    model, inputs, targets, selected_mask
                )
                totals[name] += selected_accuracy * selected_count
                counts[name] += selected_count
    return {
        "validation_loss": total_loss / loss_count,
        "validation_accuracy": totals["overall"] / counts["overall"],
        "source_accuracy": totals["source"] / counts["source"],
        "target_accuracy": totals["target"] / counts["target"],
    }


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

    final_wqk = effective_wqk(model)
    metrics = decisive_decomposition(initial_wqk, final_wqk)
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
    metrics = (
        "validation_accuracy",
        "source_accuracy",
        "target_accuracy",
        "validation_loss",
        "final_score",
        "cumulative_update_score",
        "relative_update_energy_lambda",
        "normalized_numerator_cross",
        "normalized_denominator_cross",
    )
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


def plot_series(
    axis: plt.Axes,
    summary_rows: list[dict[str, float | str]],
    objective: str,
    metric: str,
    dimensions: Array,
) -> None:
    styles = {
        "reciprocal": ("#2563eb", "o", "-"),
        "directed": ("#dc2626", "s", "--"),
        "irreversible": ("#16a34a", "^", ":"),
    }
    for data_condition in DATA_CONDITIONS:
        selected = [
            row
            for row in summary_rows
            if row["objective"] == objective
            and row["data_condition"] == data_condition
        ]
        selected.sort(key=lambda row: float(row["dimension"]))
        means = np.asarray([float(row[f"{metric}_mean"]) for row in selected])
        stds = np.asarray([float(row[f"{metric}_std"]) for row in selected])
        color, marker, linestyle = styles[data_condition]
        axis.plot(
            dimensions,
            means,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.8,
            label=data_condition.capitalize(),
        )
        for dimension, mean, std in zip(dimensions, means, stds):
            axis.plot(
                [dimension, dimension],
                [mean - std, mean + std],
                color=color,
                linewidth=1.1,
            )
    format_width_axis(axis, dimensions)


def make_two_panel_plot(
    summary_rows: list[dict[str, float | str]],
    metric: str,
    ylabel: str,
    title: str,
    filename: str,
    output_dir: Path,
    limits: tuple[float, float] | None = None,
) -> None:
    dimensions = np.asarray(
        sorted({int(row["dimension"]) for row in summary_rows}), dtype=float
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), constrained_layout=True)
    for axis, objective in zip(axes, OBJECTIVES):
        plot_series(axis, summary_rows, objective, metric, dimensions)
        axis.set_title(
            "15% masks across all positions"
            if objective == "bidirectional"
            else "Right-target-only loss"
        )
        axis.set_ylabel(ylabel)
        if limits is not None:
            axis.set_ylim(*limits)
        if limits is None or limits[0] < 0.0:
            axis.axhline(0.0, color="#64748b", linewidth=0.8)
    axes[0].legend(frameon=False)
    fig.suptitle(title, fontsize=14)
    fig.savefig(output_dir / filename, dpi=220)
    plt.close(fig)


def make_plots(summary_rows: list[dict[str, float | str]], output_dir: Path) -> None:
    specifications = (
        (
            "validation_accuracy",
            "Overall diagnostic MLM accuracy",
            "Overall accuracy under uniform diagnostic masks",
            "overall_accuracy_vs_dimension.png",
            (0.0, 1.0),
        ),
        (
            "source_accuracy",
            "Masked source-half accuracy",
            "Reverse prediction: right context to left sources",
            "source_accuracy_vs_dimension.png",
            (0.0, 1.0),
        ),
        (
            "target_accuracy",
            "Masked target-half accuracy",
            "Forward prediction: left sources to right targets",
            "target_accuracy_vs_dimension.png",
            (0.0, 1.0),
        ),
        (
            "cumulative_update_score",
            "Cumulative-update symmetry score",
            "Symmetry of the learned WQK update",
            "update_symmetry_vs_dimension.png",
            (-1.0, 1.0),
        ),
        (
            "final_score",
            "Final WQK symmetry score",
            "Final WQK symmetry",
            "final_symmetry_vs_dimension.png",
            (-1.0, 1.0),
        ),
    )
    for metric, ylabel, title, filename, limits in specifications:
        make_two_panel_plot(
            summary_rows, metric, ylabel, title, filename, output_dir, limits
        )

    decomposition_metrics = (
        ("relative_update_energy_lambda", r"Relative update energy, $\lambda$"),
        ("normalized_numerator_cross", "Symmetry cross / initial energy"),
        ("normalized_denominator_cross", "Energy cross / initial energy"),
    )
    dimensions = np.asarray(
        sorted({int(row["dimension"]) for row in summary_rows}), dtype=float
    )
    all_bounds = []
    for metric, _ in decomposition_metrics:
        for row in summary_rows:
            mean = float(row[f"{metric}_mean"])
            std = float(row[f"{metric}_std"])
            all_bounds.extend((mean - std, mean + std))
    low, high = min(0.0, min(all_bounds)), max(all_bounds)
    pad = 0.06 * max(high - low, 0.1)
    shared_limits = (low - pad, high + pad)
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), constrained_layout=True)
    for row_axes, objective in zip(axes, OBJECTIVES):
        for axis, (metric, ylabel) in zip(row_axes, decomposition_metrics):
            plot_series(axis, summary_rows, objective, metric, dimensions)
            axis.set_ylabel(ylabel)
            axis.set_ylim(*shared_limits)
            axis.axhline(0.0, color="#64748b", linewidth=0.8)
        row_axes[0].legend(frameon=False)
        row_axes[1].set_title(
            "15% masks across all positions"
            if objective == "bidirectional"
            else "Right-target-only loss"
        )
    fig.suptitle("Exact initialization-update decomposition", fontsize=14)
    fig.savefig(output_dir / "decomposition_vs_dimension.png", dpi=220)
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
        default=Path("results/directionality_factorial"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sequence_length != 16:
        raise ValueError("this control is defined for eight source and eight target positions")
    if args.vocabulary_size != 256:
        raise ValueError("this control currently uses an eight-bit, 256-token vocabulary")
    if not 1 <= args.hidden_bits <= 4:
        raise ValueError("hidden-bits must be between one and four")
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
                        f"src={metrics['source_accuracy']:.3f} "
                        f"tgt={metrics['target_accuracy']:.3f} "
                        f"sU={metrics['cumulative_update_score']:+.3f} "
                        f"sF={metrics['final_score']:+.3f}",
                        flush=True,
                    )

    summary_rows = summarize(rows)
    write_csv(rows, args.output_dir / "factorial_metrics.csv")
    write_csv(summary_rows, args.output_dir / "factorial_summary.csv")
    make_plots(summary_rows, args.output_dir)
    print(
        f"Completed {len(rows)} trainings in {time.perf_counter() - started:.1f}s; "
        f"outputs written to {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
