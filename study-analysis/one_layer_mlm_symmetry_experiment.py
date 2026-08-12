#!/usr/bin/env python3
"""Train a one-layer, no-MLP masked-language model across W_QK sizes.

The model is deliberately minimal:

    token + position embedding -> pre-layer normalization -> one-head
    bidirectional self-attention -> residual connection -> vocabulary output

There is no causal mask and no feed-forward/MLP block.  Synthetic sequences
are palindromic copies, and 15% of tokens are replaced by [MASK], making the
prediction task explicitly bidirectional.

For every embedding dimension d, the script saves W_QK = W_Q W_K^T at
initialization and after training and performs the exact decomposition

    W_QK(final) = W_QK(init) + U.

It then measures final symmetry, symmetry of U, relative update energy, and
the numerator/denominator cross terms needed to reconstruct the final score.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from symmetry_score_control import symmetry_score


Array = np.ndarray


@dataclass
class Model:
    token_embedding: Array
    position_embedding: Array
    wq: Array
    wk: Array
    wv: Array
    output: Array
    output_bias: Array

    def parameters(self) -> dict[str, Array]:
        return {
            "token_embedding": self.token_embedding,
            "position_embedding": self.position_embedding,
            "wq": self.wq,
            "wk": self.wk,
            "wv": self.wv,
            "output": self.output,
            "output_bias": self.output_bias,
        }


class AdamW:
    def __init__(
        self,
        parameters: dict[str, Array],
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.m = {name: np.zeros_like(value) for name, value in parameters.items()}
        self.v = {name: np.zeros_like(value) for name, value in parameters.items()}
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.step_number = 0

    def step(self, parameters: dict[str, Array], gradients: dict[str, Array], lr: float) -> None:
        self.step_number += 1
        correction1 = 1.0 - self.beta1**self.step_number
        correction2 = 1.0 - self.beta2**self.step_number
        decayed = {"wq", "wk", "wv", "output"}
        for name, parameter in parameters.items():
            gradient = gradients[name]
            self.m[name] *= self.beta1
            self.m[name] += (1.0 - self.beta1) * gradient
            self.v[name] *= self.beta2
            self.v[name] += (1.0 - self.beta2) * gradient * gradient
            update = (self.m[name] / correction1) / (
                np.sqrt(self.v[name] / correction2) + self.epsilon
            )
            if name in decayed:
                update += self.weight_decay * parameter
            parameter -= lr * update


def initialize_model(
    rng: np.random.Generator,
    vocabulary_size: int,
    sequence_length: int,
    dimension: int,
) -> Model:
    dtype = np.float32
    xavier = 1.0 / math.sqrt(dimension)
    return Model(
        token_embedding=rng.normal(
            0.0, 0.02, size=(vocabulary_size + 1, dimension)
        ).astype(dtype),
        position_embedding=rng.normal(
            0.0, 0.02, size=(sequence_length, dimension)
        ).astype(dtype),
        wq=(rng.standard_normal((dimension, dimension), dtype=dtype) * xavier),
        wk=(rng.standard_normal((dimension, dimension), dtype=dtype) * xavier),
        wv=(rng.standard_normal((dimension, dimension), dtype=dtype) * xavier),
        output=(rng.standard_normal((dimension, vocabulary_size), dtype=dtype) * xavier),
        output_bias=np.zeros(vocabulary_size, dtype=dtype),
    )


def synthetic_masked_batch(
    rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
    mask_probability: float,
    token_probabilities: Array | None = None,
    sequence_bank: Array | None = None,
) -> tuple[Array, Array, Array]:
    if sequence_bank is not None:
        indices = rng.integers(0, len(sequence_bank), size=batch_size)
        targets = sequence_bank[indices].copy()
    else:
        half = sequence_length // 2
        if token_probabilities is None:
            left = rng.integers(
                0, vocabulary_size, size=(batch_size, half), dtype=np.int64
            )
        else:
            left = rng.choice(
                vocabulary_size,
                size=(batch_size, half),
                replace=True,
                p=token_probabilities,
            )
        targets = np.concatenate([left, left[:, ::-1]], axis=1)
    mask = rng.random((batch_size, sequence_length)) < mask_probability
    empty_rows = np.flatnonzero(~mask.any(axis=1))
    if len(empty_rows):
        mask[empty_rows, rng.integers(0, sequence_length, size=len(empty_rows))] = True
    inputs = targets.copy()
    inputs[mask] = vocabulary_size  # Dedicated [MASK] token.
    return inputs, targets, mask


def layer_norm_forward(x: Array, epsilon: float = 1e-5) -> tuple[Array, tuple[Array, Array]]:
    centered = x - x.mean(axis=-1, keepdims=True)
    inverse_std = 1.0 / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + epsilon)
    normalized = centered * inverse_std
    return normalized, (normalized, inverse_std)


def layer_norm_backward(gradient: Array, cache: tuple[Array, Array]) -> Array:
    normalized, inverse_std = cache
    dimension = gradient.shape[-1]
    return (inverse_std / dimension) * (
        dimension * gradient
        - gradient.sum(axis=-1, keepdims=True)
        - normalized * (gradient * normalized).sum(axis=-1, keepdims=True)
    )


def forward_backward(
    model: Model,
    inputs: Array,
    targets: Array,
    mask: Array,
) -> tuple[float, float, dict[str, Array]]:
    batch_size, sequence_length = inputs.shape
    dimension = model.wq.shape[0]
    positions = np.arange(sequence_length)
    x = model.token_embedding[inputs] + model.position_embedding[positions][None, :, :]
    normalized, norm_cache = layer_norm_forward(x)

    q = normalized @ model.wq
    k = normalized @ model.wk
    v = normalized @ model.wv
    attention_logits = (q @ k.swapaxes(1, 2)) / math.sqrt(dimension)
    attention_logits -= attention_logits.max(axis=-1, keepdims=True)
    attention = np.exp(attention_logits)
    attention /= attention.sum(axis=-1, keepdims=True)
    attended = attention @ v
    hidden = normalized + attended

    masked_hidden = hidden[mask]
    masked_targets = targets[mask]
    logits = masked_hidden @ model.output + model.output_bias
    logits -= logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    count = len(masked_targets)
    loss = -float(np.log(probabilities[np.arange(count), masked_targets] + 1e-12).mean())
    accuracy = float((probabilities.argmax(axis=-1) == masked_targets).mean())

    dlogits = probabilities
    dlogits[np.arange(count), masked_targets] -= 1.0
    dlogits /= count
    gradients: dict[str, Array] = {
        "output": masked_hidden.T @ dlogits,
        "output_bias": dlogits.sum(axis=0),
    }
    dhidden = np.zeros_like(hidden)
    dhidden[mask] = dlogits @ model.output.T

    dnormalized = dhidden.copy()  # Residual path.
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
    np.add.at(gradients["token_embedding"], inputs.ravel(), dx.reshape(-1, dimension))
    gradients["position_embedding"] = dx.sum(axis=0)
    return loss, accuracy, gradients


def forward_only(
    model: Model,
    inputs: Array,
    targets: Array,
    mask: Array,
    wqk_override: Array | None = None,
) -> tuple[float, float]:
    """Evaluate a batch, optionally replacing only the effective W_QK."""
    sequence_length = inputs.shape[1]
    dimension = model.wq.shape[0]
    positions = np.arange(sequence_length)
    x = model.token_embedding[inputs] + model.position_embedding[positions][None, :, :]
    normalized, _ = layer_norm_forward(x)
    if wqk_override is None:
        q = normalized @ model.wq
        k = normalized @ model.wk
        attention_logits = (q @ k.swapaxes(1, 2)) / math.sqrt(dimension)
    else:
        attention_logits = (
            (normalized @ wqk_override) @ normalized.swapaxes(1, 2)
        ) / math.sqrt(dimension)
    attention_logits -= attention_logits.max(axis=-1, keepdims=True)
    attention = np.exp(attention_logits)
    attention /= attention.sum(axis=-1, keepdims=True)
    hidden = normalized + attention @ (normalized @ model.wv)
    masked_targets = targets[mask]
    logits = hidden[mask] @ model.output + model.output_bias
    logits -= logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    count = len(masked_targets)
    loss = -float(
        np.log(probabilities[np.arange(count), masked_targets] + 1e-12).mean()
    )
    accuracy = float((probabilities.argmax(axis=-1) == masked_targets).mean())
    return loss, accuracy


def evaluate(
    model: Model,
    rng: np.random.Generator,
    batches: int,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
    mask_probability: float,
    token_probabilities: Array | None,
    wqk_override: Array | None = None,
    sequence_bank: Array | None = None,
) -> tuple[float, float]:
    losses, accuracies = [], []
    for _ in range(batches):
        inputs, targets, mask = synthetic_masked_batch(
            rng,
            batch_size,
            sequence_length,
            vocabulary_size,
            mask_probability,
            token_probabilities,
            sequence_bank,
        )
        loss, accuracy = forward_only(
            model, inputs, targets, mask, wqk_override=wqk_override
        )
        losses.append(loss)
        accuracies.append(accuracy)
    return float(np.mean(losses)), float(np.mean(accuracies))


def effective_wqk(model: Model) -> Array:
    return model.wq @ model.wk.T


def decisive_decomposition(initial: Array, final: Array) -> dict[str, float]:
    update = final - initial
    initial_energy = float(np.sum(initial * initial, dtype=np.float64))
    update_energy = float(np.sum(update * update, dtype=np.float64))
    final_energy = float(np.sum(final * final, dtype=np.float64))
    numerator_cross = float(
        np.sum(initial * update.T, dtype=np.float64)
        + np.sum(update * initial.T, dtype=np.float64)
    )
    denominator_cross = float(2.0 * np.sum(initial * update, dtype=np.float64))
    initial_numerator = symmetry_score(initial) * initial_energy
    update_numerator = symmetry_score(update) * update_energy
    reconstructed = (
        initial_numerator + update_numerator + numerator_cross
    ) / (initial_energy + update_energy + denominator_cross)
    relative_update_energy = update_energy / initial_energy
    # Exact counterfactual: retain the learned update direction but rescale U so
    # every model has the same relative update energy lambda=1.
    update_rescaling = math.sqrt(1.0 / relative_update_energy)
    fixed_lambda_score = (
        symmetry_score(initial)
        + symmetry_score(update)
        + update_rescaling * numerator_cross / initial_energy
    ) / (
        2.0 + update_rescaling * denominator_cross / initial_energy
    )
    return {
        "initial_score": symmetry_score(initial),
        "final_score": symmetry_score(final),
        "cumulative_update_score": symmetry_score(update),
        "relative_update_energy_lambda": relative_update_energy,
        "counterfactual_final_score_at_lambda_1": fixed_lambda_score,
        "relative_final_energy": final_energy / initial_energy,
        "normalized_numerator_cross": numerator_cross / initial_energy,
        "normalized_denominator_cross": denominator_cross / initial_energy,
        "reconstructed_final_score": reconstructed,
    }


def scheduled_learning_rate(step: int, steps: int, warmup_steps: int, peak: float) -> float:
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, steps - warmup_steps)
    return peak * max(0.0, 1.0 - progress)


def train_one_size(
    dimension: int,
    seed: int,
    steps: int,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
    mask_probability: float,
    peak_learning_rate: float,
    warmup_steps: int,
    log_every: int,
    validation_batches: int,
    token_probabilities: Array | None,
    sequence_bank: Array | None,
) -> tuple[dict[str, float], list[tuple[int, float, float]]]:
    train_seed, validation_seed, model_seed = np.random.SeedSequence(seed).spawn(3)
    train_rng = np.random.default_rng(train_seed)
    model_rng = np.random.default_rng(model_seed)
    model = initialize_model(model_rng, vocabulary_size, sequence_length, dimension)
    initial_wqk = effective_wqk(model).copy()
    optimizer = AdamW(model.parameters())
    history: list[tuple[int, float, float]] = []
    started = time.perf_counter()

    for step in range(steps):
        inputs, targets, mask = synthetic_masked_batch(
            train_rng,
            batch_size,
            sequence_length,
            vocabulary_size,
            mask_probability,
            token_probabilities,
            sequence_bank,
        )
        loss, accuracy, gradients = forward_backward(model, inputs, targets, mask)
        learning_rate = scheduled_learning_rate(
            step, steps, warmup_steps, peak_learning_rate
        )
        optimizer.step(model.parameters(), gradients, learning_rate)
        if step == 0 or (step + 1) % log_every == 0 or step + 1 == steps:
            history.append((step + 1, loss, accuracy))

    validation_loss, validation_accuracy = evaluate(
        model,
        np.random.default_rng(validation_seed),
        batches=validation_batches,
        batch_size=batch_size,
        sequence_length=sequence_length,
        vocabulary_size=vocabulary_size,
        mask_probability=mask_probability,
        token_probabilities=token_probabilities,
        sequence_bank=sequence_bank,
    )
    final_wqk = effective_wqk(model)
    metrics = decisive_decomposition(initial_wqk, final_wqk)
    cumulative_update = final_wqk - initial_wqk
    counterfactual_scale = math.sqrt(
        1.0 / metrics["relative_update_energy_lambda"]
    )
    counterfactual_wqk = initial_wqk + counterfactual_scale * cumulative_update
    counterfactual_loss, counterfactual_accuracy = evaluate(
        model,
        np.random.default_rng(validation_seed),
        batches=validation_batches,
        batch_size=batch_size,
        sequence_length=sequence_length,
        vocabulary_size=vocabulary_size,
        mask_probability=mask_probability,
        token_probabilities=token_probabilities,
        wqk_override=counterfactual_wqk,
        sequence_bank=sequence_bank,
    )
    metrics.update(
        {
            "dimension": float(dimension),
            "parameter_count": float(sum(value.size for value in model.parameters().values())),
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "counterfactual_validation_loss_at_lambda_1": counterfactual_loss,
            "counterfactual_validation_accuracy_at_lambda_1": counterfactual_accuracy,
            "counterfactual_validation_accuracy_delta": (
                counterfactual_accuracy - validation_accuracy
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    if not np.isclose(
        metrics["final_score"], metrics["reconstructed_final_score"], atol=2e-6
    ):
        raise AssertionError("Exact score decomposition failed.")
    return metrics, history


def grouped_metric(
    rows: list[dict[str, float]], dimensions: Array, metric: str
) -> tuple[Array, Array]:
    means, standard_deviations = [], []
    for dimension in dimensions:
        values = np.array(
            [row[metric] for row in rows if row["dimension"] == dimension]
        )
        means.append(values.mean())
        standard_deviations.append(values.std(ddof=1) if len(values) > 1 else 0.0)
    return np.asarray(means), np.asarray(standard_deviations)


def plot_decisive_control(rows: list[dict[str, float]], output_path: Path) -> None:
    dimensions = np.array(sorted({row["dimension"] for row in rows}))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)
    fig.patch.set_alpha(0.0)

    final_mean, final_std = grouped_metric(rows, dimensions, "final_score")
    update_mean, update_std = grouped_metric(rows, dimensions, "cumulative_update_score")
    axes[0, 0].errorbar(
        dimensions,
        final_mean,
        yerr=final_std,
        color="#2563EB",
        fmt="o-",
        markersize=7,
        linewidth=2.5,
        elinewidth=1.5,
        capsize=4,
        capthick=1.5,
        label="final WQK",
    )
    axes[0, 0].errorbar(
        dimensions,
        update_mean,
        yerr=update_std,
        color="#E76F51",
        fmt="s--",
        markersize=7,
        linewidth=2.5,
        elinewidth=1.5,
        capsize=4,
        capthick=1.5,
        label="cumulative update U",
    )
    axes[0, 0].axhline(0, color="#64748b", linewidth=0.8)
    axes[0, 0].set_title("symmetry", fontsize=16, fontweight="normal", pad=10)
    axes[0, 0].set_ylabel("symmetry score", fontsize=15)
    axes[0, 0].legend(frameon=False, fontsize=13)

    lambda_mean, lambda_std = grouped_metric(
        rows, dimensions, "relative_update_energy_lambda"
    )
    axes[0, 1].errorbar(
        dimensions,
        lambda_mean,
        yerr=lambda_std,
        fmt="o-",
        markersize=7,
        linewidth=2.5,
        elinewidth=1.5,
        capsize=4,
        capthick=1.5,
        color="#7c3aed",
    )
    axes[0, 1].set_title(
        "relative update energy", fontsize=16, fontweight="normal", pad=10
    )
    axes[0, 1].set_ylabel(r"relative update energy $\lambda$", fontsize=15)

    accuracy_mean, accuracy_std = grouped_metric(rows, dimensions, "validation_accuracy")
    axes[1, 0].errorbar(
        dimensions,
        accuracy_mean,
        yerr=accuracy_std,
        fmt="o-",
        markersize=7,
        linewidth=2.5,
        elinewidth=1.5,
        capsize=4,
        capthick=1.5,
        color="#15803d",
    )
    axes[1, 0].set_title(
        "validation performance", fontsize=16, fontweight="normal", pad=10
    )
    axes[1, 0].set_ylabel("masked-token accuracy", fontsize=15)
    axes[1, 0].set_ylim(0, 1)

    numerator_mean, numerator_std = grouped_metric(
        rows, dimensions, "normalized_numerator_cross"
    )
    denominator_mean, denominator_std = grouped_metric(
        rows, dimensions, "normalized_denominator_cross"
    )
    axes[1, 1].errorbar(
        dimensions,
        numerator_mean,
        yerr=numerator_std,
        color="#2563EB",
        fmt="o-",
        markersize=7,
        linewidth=2.5,
        elinewidth=1.5,
        capsize=4,
        capthick=1.5,
        label="symmetry-numerator cross term",
    )
    axes[1, 1].errorbar(
        dimensions,
        denominator_mean,
        yerr=denominator_std,
        color="#E76F51",
        fmt="s--",
        markersize=7,
        linewidth=2.5,
        elinewidth=1.5,
        capsize=4,
        capthick=1.5,
        label="energy-denominator cross term",
    )
    axes[1, 1].axhline(0, color="#64748b", linewidth=0.8)
    axes[1, 1].set_title(
        "initialization–update cross terms",
        fontsize=16,
        fontweight="normal",
        pad=10,
    )
    axes[1, 1].set_ylabel("cross term / initial energy", fontsize=15)
    axes[1, 1].legend(frameon=False, fontsize=12)

    for axis in axes.ravel():
        axis.patch.set_alpha(0.0)
        axis.set_xscale("log", base=2)
        ticks = [8, 16, 32, 64, 128, 256]
        axis.set_xticks(ticks, [str(value) for value in ticks])
        axis.set_xlabel("embedding size", fontsize=15)
        axis.grid(axis="y", alpha=0.18, linewidth=0.9)
        axis.tick_params(labelsize=12.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.suptitle(
        "one-layer bidirectional MLM · exact WQK update decomposition",
        fontsize=20,
        fontweight="normal",
    )
    fig.savefig(
        output_path,
        dpi=220,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)


def plot_training_curves(
    histories: dict[int, list[list[tuple[int, float, float]]]], output_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
    for dimension, repeated_histories in histories.items():
        values = np.asarray(repeated_histories)
        steps = values[0, :, 0]
        loss_mean, loss_std = values[:, :, 1].mean(axis=0), values[:, :, 1].std(axis=0)
        accuracy_mean = values[:, :, 2].mean(axis=0)
        line = axes[0].plot(steps, loss_mean, label=f"d={dimension}")[0]
        axes[0].fill_between(
            steps, loss_mean - loss_std, loss_mean + loss_std,
            color=line.get_color(), alpha=0.12,
        )
        axes[1].plot(steps, accuracy_mean, label=f"d={dimension}")
    axes[0].set_ylabel("Training masked-token loss")
    axes[1].set_ylabel("Training masked-token accuracy")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.set_xlabel("Optimizer step")
        axis.grid(alpha=0.22)
        axis.legend(frameon=False)
    fig.suptitle("Training diagnostics for the synthetic bidirectional task", fontsize=14)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _format_dimension_axis(axis: plt.Axes, dimensions: Array) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks(dimensions, [str(int(value)) for value in dimensions])
    axis.set_xlabel("Embedding dimension = WQK size")
    axis.grid(alpha=0.22)


def _plot_mean_with_std(
    axis: plt.Axes,
    dimensions: Array,
    means: Array,
    standard_deviations: Array,
    *,
    color: str,
    marker: str = "o",
    linestyle: str = "-",
    label: str | None = None,
) -> None:
    """Plot means and vertical SD bars without Matplotlib errorbar artifacts."""
    axis.plot(
        dimensions,
        means,
        marker=marker,
        linestyle=linestyle,
        color=color,
        linewidth=1.8,
        label=label,
    )
    # Draw each bar as an independent Line2D. Matplotlib 3.11.1 can connect
    # LineCollection endpoints incorrectly when a log x-scale is applied later.
    for dimension, mean, standard_deviation in zip(
        dimensions, means, standard_deviations
    ):
        axis.plot(
            [dimension, dimension],
            [mean - standard_deviation, mean + standard_deviation],
            color=color,
            linewidth=1.4,
        )


def plot_requested_separate_controls(
    rows: list[dict[str, float]], output_dir: Path
) -> None:
    """Write the four standalone plots used in the harder-dataset control."""
    dimensions = np.array(sorted({row["dimension"] for row in rows}))
    accuracy_mean, accuracy_std = grouped_metric(rows, dimensions, "validation_accuracy")
    lambda_mean, lambda_std = grouped_metric(
        rows, dimensions, "relative_update_energy_lambda"
    )
    numerator_mean, numerator_std = grouped_metric(
        rows, dimensions, "normalized_numerator_cross"
    )
    denominator_mean, denominator_std = grouped_metric(
        rows, dimensions, "normalized_denominator_cross"
    )
    update_mean, update_std = grouped_metric(
        rows, dimensions, "cumulative_update_score"
    )
    final_mean, final_std = grouped_metric(rows, dimensions, "final_score")

    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    _plot_mean_with_std(
        axis, dimensions, accuracy_mean, accuracy_std, color="#15803d"
    )
    axis.set_ylabel("Masked-token validation accuracy")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Validation performance versus embedding dimension")
    _format_dimension_axis(axis, dimensions)
    fig.savefig(output_dir / "masked_token_accuracy_vs_dimension.png", dpi=220)
    plt.close(fig)

    shared_low = min(
        0.0,
        float(np.min(lambda_mean - lambda_std)),
        float(np.min(numerator_mean - numerator_std)),
        float(np.min(denominator_mean - denominator_std)),
    )
    shared_high = max(
        float(np.max(lambda_mean + lambda_std)),
        float(np.max(numerator_mean + numerator_std)),
        float(np.max(denominator_mean + denominator_std)),
    )
    padding = 0.08 * max(shared_high - shared_low, 0.1)
    shared_limits = (shared_low - padding, shared_high + padding)

    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    _plot_mean_with_std(
        axis, dimensions, lambda_mean, lambda_std, color="#7c3aed"
    )
    axis.axhline(0.0, color="#64748b", linewidth=0.8)
    axis.set_ylabel(r"Relative update energy, $\lambda$")
    axis.set_ylim(*shared_limits)
    axis.set_title("Relative WQK update energy versus embedding dimension")
    _format_dimension_axis(axis, dimensions)
    fig.savefig(output_dir / "relative_update_energy_vs_dimension.png", dpi=220)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    _plot_mean_with_std(
        axis, dimensions, numerator_mean, numerator_std,
        color="#1f77b4",
        label="Symmetry-numerator cross term",
    )
    _plot_mean_with_std(
        axis, dimensions, denominator_mean, denominator_std,
        color="#ff7f0e", marker="s", linestyle="--",
        label="Energy-denominator cross term",
    )
    axis.axhline(0.0, color="#64748b", linewidth=0.8)
    axis.set_ylabel("Cross term / initial WQK energy")
    axis.set_ylim(*shared_limits)
    axis.set_title("Initialization-update cross terms")
    axis.legend(frameon=False)
    _format_dimension_axis(axis, dimensions)
    fig.savefig(output_dir / "cross_terms_vs_dimension.png", dpi=220)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    _plot_mean_with_std(
        axis, dimensions, update_mean, update_std,
        color="#1f77b4", marker="s", linestyle="--",
        label="Cumulative update U",
    )
    _plot_mean_with_std(
        axis, dimensions, final_mean, final_std,
        color="#ff7f0e",
        label="Final WQK",
    )
    axis.axhline(0.0, color="#64748b", linewidth=0.8)
    score_low = max(-1.0, float(min((update_mean - update_std).min(), (final_mean - final_std).min())) - 0.04)
    score_high = min(1.0, float(max((update_mean + update_std).max(), (final_mean + final_std).max())) + 0.04)
    axis.set_ylim(score_low, score_high)
    axis.set_ylabel("Symmetry score")
    axis.set_title("Cumulative-update and final-WQK symmetry")
    axis.legend(frameon=False)
    _format_dimension_axis(axis, dimensions)
    fig.savefig(output_dir / "symmetry_scores_vs_dimension.png", dpi=220)
    plt.close(fig)


def write_metrics(rows: list[dict[str, float]], output_path: Path) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: list[dict[str, float]], output_path: Path) -> None:
    dimensions = np.array(sorted({row["dimension"] for row in rows}))
    metrics = [
        "final_score",
        "cumulative_update_score",
        "relative_update_energy_lambda",
        "counterfactual_final_score_at_lambda_1",
        "normalized_numerator_cross",
        "normalized_denominator_cross",
        "validation_loss",
        "validation_accuracy",
        "counterfactual_validation_loss_at_lambda_1",
        "counterfactual_validation_accuracy_at_lambda_1",
        "counterfactual_validation_accuracy_delta",
    ]
    fieldnames = ["dimension", "repeats"] + [
        suffix for metric in metrics for suffix in (f"{metric}_mean", f"{metric}_std")
    ]
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for dimension in dimensions:
            selected = [row for row in rows if row["dimension"] == dimension]
            output: dict[str, float | int] = {
                "dimension": int(dimension), "repeats": len(selected)
            }
            for metric in metrics:
                values = np.array([row[metric] for row in selected])
                output[f"{metric}_mean"] = float(values.mean())
                output[f"{metric}_std"] = float(
                    values.std(ddof=1) if len(values) > 1 else 0.0
                )
            writer.writerow(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--vocabulary-size", type=int, default=64)
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument(
        "--token-zipf-exponent",
        type=float,
        default=0.0,
        help="0 uses uniform tokens; positive values use p(rank) proportional to rank^-exponent.",
    )
    parser.add_argument(
        "--dataset",
        choices=["palindrome", "codebook"],
        default="palindrome",
        help="Synthetic sequence distribution; both use the same 15% MLM objective.",
    )
    parser.add_argument("--codebook-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("results/one_layer_mlm"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sequence_length % 2:
        raise ValueError("sequence-length must be even for the palindrome task.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_seeds = np.random.SeedSequence(args.seed).spawn(
        len(args.dimensions) * args.repeats
    )
    rows: list[dict[str, float]] = []
    histories: dict[int, list[list[tuple[int, float, float]]]] = {
        dimension: [] for dimension in args.dimensions
    }
    seed_index = 0
    token_probabilities = None
    if args.token_zipf_exponent > 0.0:
        ranks = np.arange(1, args.vocabulary_size + 1, dtype=np.float64)
        token_probabilities = ranks ** (-args.token_zipf_exponent)
        token_probabilities /= token_probabilities.sum()
    sequence_bank = None
    if args.dataset == "codebook":
        data_rng = np.random.default_rng(args.seed + 991)
        sequence_bank = data_rng.integers(
            0,
            args.vocabulary_size,
            size=(args.codebook_size, args.sequence_length),
            dtype=np.int64,
        )
    for dimension in args.dimensions:
        for repeat in range(args.repeats):
            seed = int(run_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            metrics, history = train_one_size(
                dimension,
                seed,
                args.steps,
                args.batch_size,
                args.sequence_length,
                args.vocabulary_size,
                args.mask_probability,
                args.learning_rate,
                args.warmup_steps,
                args.log_every,
                args.validation_batches,
                token_probabilities,
                sequence_bank,
            )
            metrics["repeat"] = float(repeat)
            metrics["seed"] = float(seed)
            rows.append(metrics)
            histories[dimension].append(history)
            print(
                f"d={dimension:4d} repeat={repeat + 1}/{args.repeats}  "
                f"final_s={metrics['final_score']:+.4f}  "
                f"s(U)={metrics['cumulative_update_score']:+.4f}  "
                f"lambda={metrics['relative_update_energy_lambda']:.4f}  "
                f"val_acc={metrics['validation_accuracy']:.3f}  "
                f"time={metrics['elapsed_seconds']:.1f}s",
                flush=True,
            )

    write_metrics(rows, args.output_dir / "decisive_control_metrics.csv")
    write_summary(rows, args.output_dir / "decisive_control_summary.csv")
    plot_decisive_control(rows, args.output_dir / "decisive_control_vs_size.png")
    plot_training_curves(histories, args.output_dir / "training_curves.png")
    plot_requested_separate_controls(rows, args.output_dir)
    print(f"Outputs written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
