#!/usr/bin/env python3
"""Causal next-token controls on the existing reciprocal/irreversible data.

Two new objectives are trained with a triangular causal attention mask:

``matched_causal``
    Predict a Bernoulli-sampled subset of the eight right-half next tokens.
    The sampling rate and forced-nonempty rule match the previous target-only
    MLM, giving the same expected supervised-token budget per sequence.

``standard_ar``
    Predict every next token, as in a standard decoder-only language model.

The script combines these runs with the already completed uniform-MLM and
target-only-MLM results, using identical seeds, widths, initialization,
optimizer, schedule, data generator, and number of update steps.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from directionality_factorial_experiment import build_permutations, make_sequences
from one_layer_mlm_symmetry_experiment import (
    AdamW,
    Model,
    decisive_decomposition,
    effective_wqk,
    initialize_model,
    layer_norm_backward,
    layer_norm_forward,
    scheduled_learning_rate,
)
from wqk_directionality_control import (
    DATA_CONDITIONS,
    GAMMAS,
    gamma_label,
    matrix_directionality_metrics,
)


Array = np.ndarray
CAUSAL_OBJECTIVES = ("matched_causal", "standard_ar")
ALL_OBJECTIVES = (
    "uniform_mlm",
    "target_only_mlm",
    "matched_causal",
    "standard_ar",
)


def causal_forward_backward(
    model: Model,
    tokens: Array,
    loss_mask: Array,
) -> tuple[float, float, dict[str, Array]]:
    """Causal self-attention forward/backward for next-token prediction."""
    batch_size, sequence_length = tokens.shape
    dimension = model.wq.shape[0]
    if loss_mask.shape != (batch_size, sequence_length - 1):
        raise ValueError("loss mask must select next-token predictions")
    positions = np.arange(sequence_length)
    x = model.token_embedding[tokens] + model.position_embedding[positions][None, :, :]
    normalized, norm_cache = layer_norm_forward(x)

    q = normalized @ model.wq
    k = normalized @ model.wk
    v = normalized @ model.wv
    attention_logits = (q @ k.swapaxes(1, 2)) / math.sqrt(dimension)
    future = np.triu(np.ones((sequence_length, sequence_length), dtype=bool), k=1)
    attention_logits[:, future] = -1e9
    attention_logits -= attention_logits.max(axis=-1, keepdims=True)
    attention = np.exp(attention_logits)
    attention /= attention.sum(axis=-1, keepdims=True)
    attended = attention @ v
    hidden = normalized + attended

    prediction_hidden = hidden[:, :-1, :]
    next_targets = tokens[:, 1:]
    selected_hidden = prediction_hidden[loss_mask]
    selected_targets = next_targets[loss_mask]
    logits = selected_hidden @ model.output + model.output_bias
    logits -= logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    count = len(selected_targets)
    if count == 0:
        raise ValueError("at least one next-token prediction must be selected")
    loss = -float(
        np.log(probabilities[np.arange(count), selected_targets] + 1e-12).mean()
    )
    accuracy = float((probabilities.argmax(axis=-1) == selected_targets).mean())

    dlogits = probabilities
    dlogits[np.arange(count), selected_targets] -= 1.0
    dlogits /= count
    gradients: dict[str, Array] = {
        "output": selected_hidden.T @ dlogits,
        "output_bias": dlogits.sum(axis=0),
    }
    dhidden = np.zeros_like(hidden)
    selected_batch, selected_position = np.nonzero(loss_mask)
    dhidden[selected_batch, selected_position] = dlogits @ model.output.T

    dnormalized = dhidden.copy()
    dattention = dhidden @ v.swapaxes(1, 2)
    dv = attention.swapaxes(1, 2) @ dhidden
    dattention_logits = attention * (
        dattention - (dattention * attention).sum(axis=-1, keepdims=True)
    )
    scale = 1.0 / math.sqrt(dimension)
    dq = (dattention_logits @ k) * scale
    dk = (dattention_logits.swapaxes(1, 2) @ q) * scale

    flat_normalized = normalized.reshape(-1, dimension)
    gradients["wq"] = flat_normalized.T @ dq.reshape(-1, dimension)
    gradients["wk"] = flat_normalized.T @ dk.reshape(-1, dimension)
    gradients["wv"] = flat_normalized.T @ dv.reshape(-1, dimension)
    dnormalized += dq @ model.wq.T + dk @ model.wk.T + dv @ model.wv.T
    dx = layer_norm_backward(dnormalized, norm_cache)

    gradients["token_embedding"] = np.zeros_like(model.token_embedding)
    np.add.at(
        gradients["token_embedding"],
        tokens.ravel(),
        dx.reshape(-1, dimension),
    )
    gradients["position_embedding"] = dx.sum(axis=0)
    return loss, accuracy, gradients


def causal_forward_only(
    model: Model,
    tokens: Array,
    loss_mask: Array,
) -> tuple[float, float]:
    batch_size, sequence_length = tokens.shape
    dimension = model.wq.shape[0]
    if loss_mask.shape != (batch_size, sequence_length - 1):
        raise ValueError("loss mask must select next-token predictions")
    positions = np.arange(sequence_length)
    x = model.token_embedding[tokens] + model.position_embedding[positions][None, :, :]
    normalized, _ = layer_norm_forward(x)
    q = normalized @ model.wq
    k = normalized @ model.wk
    v = normalized @ model.wv
    attention_logits = (q @ k.swapaxes(1, 2)) / math.sqrt(dimension)
    future = np.triu(np.ones((sequence_length, sequence_length), dtype=bool), k=1)
    attention_logits[:, future] = -1e9
    attention_logits -= attention_logits.max(axis=-1, keepdims=True)
    attention = np.exp(attention_logits)
    attention /= attention.sum(axis=-1, keepdims=True)
    hidden = normalized + attention @ v
    selected_hidden = hidden[:, :-1, :][loss_mask]
    selected_targets = tokens[:, 1:][loss_mask]
    logits = selected_hidden @ model.output + model.output_bias
    logits -= logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    count = len(selected_targets)
    loss = -float(
        np.log(probabilities[np.arange(count), selected_targets] + 1e-12).mean()
    )
    accuracy = float((probabilities.argmax(axis=-1) == selected_targets).mean())
    return loss, accuracy


def sample_training_loss_mask(
    rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    objective: str,
    mask_probability: float,
) -> Array:
    prediction_count = sequence_length - 1
    if objective == "standard_ar":
        return np.ones((batch_size, prediction_count), dtype=bool)
    if objective != "matched_causal":
        raise ValueError(f"unknown causal objective: {objective}")

    half = sequence_length // 2
    mask = np.zeros((batch_size, prediction_count), dtype=bool)
    target_probability = mask_probability * sequence_length / half
    # Prediction position 7 produces sequence token 8, and position 14
    # produces sequence token 15: exactly the eight right-half targets.
    mask[:, half - 1 :] = rng.random((batch_size, half)) < target_probability
    empty = np.flatnonzero(~mask.any(axis=1))
    if len(empty):
        positions = rng.integers(half - 1, prediction_count, size=len(empty))
        mask[empty, positions] = True
    return mask


def make_causal_batch(
    source_rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
    data_condition: str,
    permutations: dict[str, Array],
    hidden_bits: int,
) -> Array:
    sources = source_rng.integers(
        0,
        vocabulary_size,
        size=(batch_size, sequence_length // 2),
        dtype=np.int64,
    )
    return make_sequences(
        sources,
        data_condition,
        permutations,
        vocabulary_size,
        hidden_bits,
    )


def causal_evaluation(
    model: Model,
    source_rng: np.random.Generator,
    batches: int,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
    data_condition: str,
    permutations: dict[str, Array],
    hidden_bits: int,
) -> dict[str, float]:
    half = sequence_length // 2
    total_loss = {"overall": 0.0, "source": 0.0, "target": 0.0}
    total_accuracy = {"overall": 0.0, "source": 0.0, "target": 0.0}
    total_count = {"overall": 0, "source": 0, "target": 0}
    for _ in range(batches):
        tokens = make_causal_batch(
            source_rng,
            batch_size,
            sequence_length,
            vocabulary_size,
            data_condition,
            permutations,
            hidden_bits,
        )
        masks = {
            "overall": np.ones((batch_size, sequence_length - 1), dtype=bool),
            "source": np.zeros((batch_size, sequence_length - 1), dtype=bool),
            "target": np.zeros((batch_size, sequence_length - 1), dtype=bool),
        }
        masks["source"][:, : half - 1] = True
        masks["target"][:, half - 1 :] = True
        for name, mask in masks.items():
            loss, accuracy = causal_forward_only(model, tokens, mask)
            count = int(mask.sum())
            total_loss[name] += loss * count
            total_accuracy[name] += accuracy * count
            total_count[name] += count
    return {
        "validation_loss": total_loss["overall"] / total_count["overall"],
        "validation_accuracy": total_accuracy["overall"] / total_count["overall"],
        "source_accuracy": total_accuracy["source"] / total_count["source"],
        "target_accuracy": total_accuracy["target"] / total_count["target"],
        "source_loss": total_loss["source"] / total_count["source"],
        "target_loss": total_loss["target"] / total_count["target"],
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
    loss_rng = np.random.default_rng(spawned[2])
    validation_source_rng = np.random.default_rng(spawned[3])

    model = initialize_model(
        model_rng, args.vocabulary_size, args.sequence_length, dimension
    )
    initial_wqk = effective_wqk(model).copy()
    optimizer = AdamW(model.parameters())
    started = time.perf_counter()
    for step in range(args.steps):
        tokens = make_causal_batch(
            train_source_rng,
            args.batch_size,
            args.sequence_length,
            args.vocabulary_size,
            data_condition,
            permutations,
            args.hidden_bits,
        )
        loss_mask = sample_training_loss_mask(
            loss_rng,
            args.batch_size,
            args.sequence_length,
            objective,
            args.mask_probability,
        )
        _, _, gradients = causal_forward_backward(model, tokens, loss_mask)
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
        causal_evaluation(
            model,
            validation_source_rng,
            args.validation_batches,
            args.batch_size,
            args.sequence_length,
            args.vocabulary_size,
            data_condition,
            permutations,
            args.hidden_bits,
        )
    )
    metrics["elapsed_seconds"] = time.perf_counter() - started
    metrics["dimension"] = float(dimension)
    return metrics


def write_csv(rows: list[dict[str, float | str]], path: Path) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_baseline_rows(path: Path) -> list[dict[str, float | str]]:
    with path.open() as handle:
        rows: list[dict[str, float | str]] = list(csv.DictReader(handle))
    objective_names = {
        "bidirectional": "uniform_mlm",
        "target_only": "target_only_mlm",
    }
    output = []
    for row in rows:
        if row["data_condition"] not in DATA_CONDITIONS:
            continue
        converted = dict(row)
        converted["objective"] = objective_names[row["objective"]]
        converted["evaluation_mode"] = "uniform_masked_token"
        output.append(converted)
    return output


SUMMARY_METRICS = (
    "validation_accuracy",
    "source_accuracy",
    "target_accuracy",
    "validation_loss",
    "final_score",
    "cumulative_update_score",
    "relative_update_energy_lambda",
    "update_directionality_score_gamma_1p0",
    "final_directionality_score_gamma_1p0",
    "update_variance_directionality",
)


def summarize(rows: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
    dimensions = sorted({int(float(row["dimension"])) for row in rows})
    output: list[dict[str, float | str]] = []
    for data_condition in DATA_CONDITIONS:
        for objective in ALL_OBJECTIVES:
            for dimension in dimensions:
                selected = [
                    row
                    for row in rows
                    if row["data_condition"] == data_condition
                    and row["objective"] == objective
                    and int(float(row["dimension"])) == dimension
                ]
                if not selected:
                    continue
                record: dict[str, float | str] = {
                    "data_condition": data_condition,
                    "objective": objective,
                    "dimension": float(dimension),
                    "repeats": float(len(selected)),
                }
                for metric in SUMMARY_METRICS:
                    values = np.asarray([float(row[metric]) for row in selected])
                    record[f"{metric}_mean"] = float(values.mean())
                    record[f"{metric}_std"] = float(
                        values.std(ddof=1) if len(values) > 1 else 0.0
                    )
                output.append(record)
    return output


def series_rows(
    summary: list[dict[str, float | str]], data_condition: str, objective: str
) -> list[dict[str, float | str]]:
    return sorted(
        [
            row
            for row in summary
            if row["data_condition"] == data_condition
            and row["objective"] == objective
        ],
        key=lambda row: float(row["dimension"]),
    )


STYLES = {
    "uniform_mlm": ("#2563eb", "o", "-", "Uniform MLM"),
    "target_only_mlm": ("#9333ea", "s", "--", "Target-only MLM"),
    "matched_causal": ("#ea580c", "D", "--", "Matched causal"),
    "standard_ar": ("#16a34a", "^", "-", "Standard autoregressive"),
}


def setup_width_axis(axis: plt.Axes, dimensions: Array) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks(dimensions, [str(int(value)) for value in dimensions])
    axis.set_xlabel("Embedding dimension = WQK size")
    axis.grid(alpha=0.22)


def add_objective_series(
    axis: plt.Axes,
    summary: list[dict[str, float | str]],
    data_condition: str,
    metric: str,
    dimensions: Array,
) -> None:
    for objective in ALL_OBJECTIVES:
        rows = series_rows(summary, data_condition, objective)
        means = np.asarray([float(row[f"{metric}_mean"]) for row in rows])
        stds = np.asarray([float(row[f"{metric}_std"]) for row in rows])
        color, marker, linestyle, label = STYLES[objective]
        axis.errorbar(
            dimensions,
            means,
            yerr=stds,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.7,
            capsize=2.2,
            label=label,
        )
    setup_width_axis(axis, dimensions)


def plot_update_structure(
    summary: list[dict[str, float | str]], path: Path
) -> None:
    dimensions = np.asarray(
        sorted({int(float(row["dimension"])) for row in summary}), dtype=float
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.5), constrained_layout=True)
    for column, data_condition in enumerate(DATA_CONDITIONS):
        add_objective_series(
            axes[0, column],
            summary,
            data_condition,
            "cumulative_update_score",
            dimensions,
        )
        add_objective_series(
            axes[1, column],
            summary,
            data_condition,
            "update_directionality_score_gamma_1p0",
            dimensions,
        )
        axes[0, column].set_title(data_condition.capitalize() + " data")
        for axis in axes[:, column]:
            axis.set_ylim(-1.05, 1.05)
            axis.axhline(0.0, color="#64748b", linewidth=0.9)
    axes[0, 0].set_ylabel(r"Update symmetry, $s(U_{QK})$")
    axes[1, 0].set_ylabel(r"Update directionality, $d(U_{QK})$")
    axes[0, 0].legend(frameon=False, ncol=2, loc="lower left")
    fig.suptitle("Causal training on the same synthetic data", fontsize=14)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_metric_two_panel(
    summary: list[dict[str, float | str]],
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
    limits: tuple[float, float] | None = None,
) -> None:
    dimensions = np.asarray(
        sorted({int(float(row["dimension"])) for row in summary}), dtype=float
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)
    for axis, data_condition in zip(axes, DATA_CONDITIONS):
        add_objective_series(axis, summary, data_condition, metric, dimensions)
        axis.set_title(data_condition.capitalize() + " data")
        axis.set_ylabel(ylabel)
        if limits is not None:
            axis.set_ylim(*limits)
        if limits is None or limits[0] < 0:
            axis.axhline(0.0, color="#64748b", linewidth=0.9)
    axes[0].legend(frameon=False, ncol=2, loc="lower left")
    fig.suptitle(title, fontsize=14)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_causal_gamma_robustness(
    causal_rows: list[dict[str, float | str]], path: Path
) -> None:
    dimensions = np.asarray(
        sorted({int(float(row["dimension"])) for row in causal_rows}), dtype=float
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), constrained_layout=True)
    colors = ("#2563eb", "#9333ea", "#ea580c")
    panel_conditions = [
        (data_condition, objective)
        for objective in CAUSAL_OBJECTIVES
        for data_condition in DATA_CONDITIONS
    ]
    for axis, (data_condition, objective) in zip(axes.flat, panel_conditions):
        selected = sorted(
            [
                row
                for row in causal_rows
                if row["data_condition"] == data_condition
                and row["objective"] == objective
            ],
            key=lambda row: float(row["dimension"]),
        )
        for gamma, color in zip(GAMMAS, colors):
            metric = f"update_directionality_score_gamma_{gamma_label(gamma)}"
            means = []
            for dimension in dimensions:
                values = [
                    float(row[metric])
                    for row in selected
                    if int(float(row["dimension"])) == int(dimension)
                ]
                means.append(float(np.mean(values)))
            axis.plot(
                dimensions,
                means,
                color=color,
                marker="o",
                linewidth=1.6,
                label=rf"$\gamma={gamma:g}$",
            )
        setup_width_axis(axis, dimensions)
        axis.set_ylim(-1.05, 1.05)
        axis.axhline(0.0, color="#64748b", linewidth=0.9)
        axis.set_title(
            f"{data_condition.capitalize()} · {STYLES[objective][3]}"
        )
        axis.set_ylabel("Update directionality")
    axes[0, 0].legend(frameon=False, ncol=3)
    fig.suptitle("Threshold robustness under causal training", fontsize=14)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def write_config(args: argparse.Namespace, path: Path) -> None:
    text = f"""# Autoregressive control on the same data

- Existing baselines: uniform 15% MLM and right-target-only MLM, both with
  bidirectional attention.
- New matched causal condition: triangular attention mask and next-token loss
  on a 30% sample of the eight right-half targets, with a forced nonempty loss
  mask. This matches the target-only MLM supervised-token budget.
- New standard autoregressive condition: triangular attention mask and
  next-token loss at all 15 prediction positions.
- Data: the exact same reciprocal and irreversible sequences as before.
- Dimensions: {', '.join(map(str, args.dimensions))}.
- {args.steps} AdamW steps, learning rate {args.learning_rate}, batch size
  {args.batch_size}, and {args.repeats} paired seeds per width and condition.
- Attention has one head and no MLP in every condition.
- Primary directionality uses Definition 3.2 with gamma = 1.0; gamma 1.5 and
  2.0 plus a threshold-free variance contrast are retained as robustness
  checks.
- Causal evaluation reports next-token accuracy. Source accuracy covers the
  seven unpredictable source-to-source transitions; target accuracy covers the
  eight right-half targets. MLM baseline accuracy uses uniform diagnostic
  masks and is therefore shown as an objective-specific performance measure,
  not as an exactly identical likelihood.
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
        "--baseline-metrics",
        type=Path,
        default=Path("results/wqk_directionality_control/directionality_metrics.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/autoregressive_same_data"),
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
    causal_rows: list[dict[str, float | str]] = []
    seed_index = 0
    started = time.perf_counter()
    for dimension in args.dimensions:
        for repeat in range(args.repeats):
            seed = int(run_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            for objective in CAUSAL_OBJECTIVES:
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
                        evaluation_mode="causal_next_token",
                    )
                    causal_rows.append(row)
                    print(
                        f"{objective:14s} {data_condition:12s} d={dimension:3d} "
                        f"rep={repeat + 1}/{args.repeats} "
                        f"tgt={metrics['target_accuracy']:.3f} "
                        f"sU={metrics['cumulative_update_score']:+.3f} "
                        f"dU={metrics['update_directionality_score_gamma_1p0']:+.3f}",
                        flush=True,
                    )

    requested_dimensions = set(args.dimensions)
    baseline_rows = [
        row
        for row in load_baseline_rows(args.baseline_metrics)
        if int(float(row["dimension"])) in requested_dimensions
    ]
    combined_rows = baseline_rows + causal_rows
    summary = summarize(combined_rows)
    write_csv(causal_rows, args.output_dir / "causal_metrics.csv")
    write_csv(combined_rows, args.output_dir / "all_objectives_metrics.csv")
    write_csv(summary, args.output_dir / "all_objectives_summary.csv")
    write_config(args, args.output_dir / "experiment_config.md")
    plot_update_structure(
        summary, args.output_dir / "update_symmetry_directionality_vs_dimension.png"
    )
    plot_metric_two_panel(
        summary,
        "final_directionality_score_gamma_1p0",
        r"Final directionality, $d(W_{QK})$",
        "Final WQK directionality",
        args.output_dir / "final_directionality_vs_dimension.png",
        (-1.05, 1.05),
    )
    plot_metric_two_panel(
        summary,
        "update_variance_directionality",
        "Variance directionality",
        "Threshold-free directionality of the WQK update",
        args.output_dir / "update_variance_directionality_vs_dimension.png",
        (-1.05, 1.05),
    )
    plot_metric_two_panel(
        summary,
        "relative_update_energy_lambda",
        r"Relative update energy, $\lambda$",
        "Relative WQK update energy",
        args.output_dir / "relative_update_energy_vs_dimension.png",
    )
    plot_metric_two_panel(
        summary,
        "target_accuracy",
        "Right-target accuracy",
        "Forward-relation performance under each training objective",
        args.output_dir / "target_accuracy_vs_dimension.png",
        (0.0, 1.0),
    )
    plot_causal_gamma_robustness(
        causal_rows, args.output_dir / "causal_directionality_gamma_robustness.png"
    )
    print(
        f"Completed {len(causal_rows)} causal trainings in "
        f"{time.perf_counter() - started:.1f}s; outputs written to "
        f"{args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
