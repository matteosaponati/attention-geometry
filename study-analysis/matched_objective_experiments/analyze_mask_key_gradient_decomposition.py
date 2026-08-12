#!/usr/bin/env python3
"""Decompose one-layer MLM WQK gradients by masked versus visible keys.

The experiment follows the existing direct-WQK reciprocal-MLM setup.  Every
training-step gradient is split exactly as

    G = G_masked_key + G_visible_key,

where the query rows are the selected MLM prediction positions.  It compares
the repository's learned absolute positions with an idealized no-position
control, and pairs attention-softmax and raw-score models on initialization,
data, and masks.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from experiment import (
    AdamW,
    ExperimentConfig,
    _attention_backward,
    _attention_forward,
    _selected_output,
    build_reciprocal_two_cycles,
    initialize_model,
    make_sequences,
    sample_sources,
    sample_uniform_mask,
    scheduled_learning_rate,
    symmetry_score,
)


ATTENTION_VARIANTS = {
    "softmax": "direct_wqk",
    "raw": "direct_wqk_no_softmax",
}
POSITION_VARIANTS = ("learned", "none")


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "mask_key_gradient_decomposition"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    return parser.parse_args()


def frobenius_inner(left: np.ndarray, right: np.ndarray) -> float:
    return float(
        np.sum(
            left.astype(np.float64, copy=False)
            * right.astype(np.float64, copy=False),
            dtype=np.float64,
        )
    )


def squared_norm(matrix: np.ndarray) -> float:
    return frobenius_inner(matrix, matrix)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.sqrt(squared_norm(left) * squared_norm(right))
    if denominator == 0.0:
        return float("nan")
    return frobenius_inner(left, right) / denominator


def safe_symmetry(matrix: np.ndarray) -> float:
    if squared_norm(matrix) == 0.0:
        return float("nan")
    return symmetry_score(matrix)


def symmetric_part(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def skew_part(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix - matrix.T)


def component_metrics(
    masked_key: np.ndarray,
    visible_key: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    """Return exact two-component energy and symmetry diagnostics.

    The Shapley-style energy shares assign half of each cross-term to either
    component.  The two shares therefore sum to one even when the components
    are not orthogonal.
    """
    full = masked_key + visible_key
    full_energy = squared_norm(full)
    masked_energy = squared_norm(masked_key)
    visible_energy = squared_norm(visible_key)
    energy_cross = frobenius_inner(masked_key, visible_key)

    masked_symmetric = symmetric_part(masked_key)
    visible_symmetric = symmetric_part(visible_key)
    full_symmetric = masked_symmetric + visible_symmetric
    full_symmetric_energy = squared_norm(full_symmetric)
    symmetric_cross = frobenius_inner(masked_symmetric, visible_symmetric)

    masked_skew = skew_part(masked_key)
    visible_skew = skew_part(visible_key)
    full_skew = masked_skew + visible_skew
    full_skew_energy = squared_norm(full_skew)
    skew_cross = frobenius_inner(masked_skew, visible_skew)

    return {
        f"{prefix}_full_symmetry": safe_symmetry(full),
        f"{prefix}_masked_key_symmetry": safe_symmetry(masked_key),
        f"{prefix}_visible_key_symmetry": safe_symmetry(visible_key),
        f"{prefix}_masked_key_norm_over_full": np.sqrt(masked_energy / full_energy),
        f"{prefix}_visible_key_norm_over_full": np.sqrt(visible_energy / full_energy),
        f"{prefix}_masked_visible_cosine": cosine_similarity(
            masked_key, visible_key
        ),
        f"{prefix}_masked_key_total_energy_share": (
            masked_energy + energy_cross
        )
        / full_energy,
        f"{prefix}_visible_key_total_energy_share": (
            visible_energy + energy_cross
        )
        / full_energy,
        f"{prefix}_masked_key_symmetric_energy_share": (
            squared_norm(masked_symmetric) + symmetric_cross
        )
        / full_symmetric_energy,
        f"{prefix}_visible_key_symmetric_energy_share": (
            squared_norm(visible_symmetric) + symmetric_cross
        )
        / full_symmetric_energy,
        f"{prefix}_masked_key_skew_energy_share": (
            squared_norm(masked_skew) + skew_cross
        )
        / full_skew_energy,
        f"{prefix}_visible_key_skew_energy_share": (
            squared_norm(visible_skew) + skew_cross
        )
        / full_skew_energy,
        f"{prefix}_symmetric_energy": full_symmetric_energy,
        f"{prefix}_skew_energy": full_skew_energy,
    }


def mlm_gradient_with_key_decomposition(
    model: Any,
    inputs: np.ndarray,
    targets: np.ndarray,
    selection_mask: np.ndarray,
) -> tuple[
    float,
    float,
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    float,
]:
    """Compute the normal gradient and its exact masked/visible-key split."""
    if not model.has_direct_wqk or model.attention_heads != 1:
        raise ValueError("diagnostic requires a one-head direct-WQK model")
    if model.has_mlp or model.wo is not None or model.wv is not None:
        raise ValueError("diagnostic requires the minimal direct-WQK block")
    if model.second_layer is not None:
        raise ValueError("diagnostic requires exactly one attention layer")

    hidden, cache = _attention_forward(model, inputs, causal=False)
    selected_hidden = hidden[selection_mask]
    selected_targets = targets[selection_mask]
    loss, accuracy, dlogits = _selected_output(
        model, selected_hidden, selected_targets
    )
    gradients: dict[str, np.ndarray] = {
        "output": selected_hidden.T @ dlogits,
        "output_bias": dlogits.sum(axis=0),
    }
    dhidden = np.zeros_like(hidden)
    dhidden[selection_mask] = dlogits @ model.output.T

    _, first_cache, second_cache = cache
    if second_cache is not None:
        raise AssertionError("unexpected second-layer cache")
    attention_cache, mlp_cache = first_cache
    if mlp_cache is not None:
        raise AssertionError("unexpected MLP cache")
    (
        normalized,
        _,
        _,
        _,
        values,
        attention,
        _,
        _,
    ) = attention_cache

    dattention = dhidden @ values.swapaxes(1, 2)
    if model.attention_softmax:
        dattention_logits = attention * (
            dattention
            - (dattention * attention).sum(axis=-1, keepdims=True)
        )
    else:
        dattention_logits = dattention

    # For a one-layer MLM, non-selected query rows must have zero score loss.
    nonselected_query_norm = float(
        np.linalg.norm(dattention_logits[~selection_mask].astype(np.float64))
    )
    if nonselected_query_norm > 1e-10:
        raise AssertionError(
            "non-selected queries unexpectedly contribute to WQK gradient"
        )

    query_selected = selection_mask[:, :, None]
    key_masked = selection_mask[:, None, :]
    masked_coefficients = dattention_logits * query_selected * key_masked
    visible_coefficients = (
        dattention_logits * query_selected * np.logical_not(key_masked)
    )
    normalized_transposed = normalized.swapaxes(1, 2)
    scale = 1.0 / np.sqrt(model.dimension)
    masked_key_gradient = (
        (
            normalized_transposed
            @ masked_coefficients
            @ normalized
        ).sum(axis=0)
        * scale
    )
    visible_key_gradient = (
        (
            normalized_transposed
            @ visible_coefficients
            @ normalized
        ).sum(axis=0)
        * scale
    )

    gradients.update(_attention_backward(model, dhidden, cache))
    reconstruction = masked_key_gradient + visible_key_gradient
    full_gradient = gradients["wqk"]
    relative_error = float(
        np.linalg.norm((reconstruction - full_gradient).astype(np.float64))
        / np.linalg.norm(full_gradient.astype(np.float64))
    )
    if relative_error > 2e-5:
        raise AssertionError(
            f"gradient decomposition relative error is {relative_error:.3e}"
        )
    return (
        loss,
        accuracy,
        gradients,
        masked_key_gradient,
        visible_key_gradient,
        relative_error,
    )


def run_condition(
    dimension: int,
    seed: int,
    repeat: int,
    attention_variant: str,
    position_variant: str,
    config: ExperimentConfig,
    reciprocal_mapping: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spawned = np.random.SeedSequence(seed).spawn(3)
    architecture = ATTENTION_VARIANTS[attention_variant]
    model = initialize_model(
        np.random.default_rng(spawned[0]),
        config.vocabulary_size,
        config.sequence_length,
        dimension,
        architecture,
    )
    assert model.wqk is not None
    if position_variant == "none":
        model.position_embedding.fill(0.0)
    initial_wqk = model.wqk.copy()
    optimizer = AdamW(model.parameters())
    source_rng = np.random.default_rng(spawned[1])
    mask_rng = np.random.default_rng(spawned[2])

    cumulative_masked = np.zeros_like(model.wqk)
    cumulative_visible = np.zeros_like(model.wqk)
    history: list[dict[str, Any]] = []
    checkpoint_steps = {1}
    checkpoint_steps.update(
        range(config.curve_every, config.steps + 1, config.curve_every)
    )
    checkpoint_steps.add(config.steps)
    last_loss = float("nan")
    last_accuracy = float("nan")
    last_relative_error = float("nan")

    for step in range(config.steps):
        sources = sample_sources(
            source_rng,
            config.batch_size,
            config.sequence_length,
            config.vocabulary_size,
        )
        tokens = make_sequences(
            sources,
            "reciprocal_two_cycle",
            reciprocal_mapping,
            config.vocabulary_size,
            config.hidden_bits,
        )
        selection_mask = sample_uniform_mask(
            mask_rng,
            config.batch_size,
            config.sequence_length,
            config.uniform_mask_probability,
        )
        inputs = tokens.copy()
        inputs[selection_mask] = config.vocabulary_size
        (
            last_loss,
            last_accuracy,
            gradients,
            masked_gradient,
            visible_gradient,
            last_relative_error,
        ) = mlm_gradient_with_key_decomposition(
            model, inputs, tokens, selection_mask
        )
        cumulative_masked += masked_gradient
        cumulative_visible += visible_gradient
        if position_variant == "none":
            gradients["position_embedding"].fill(0.0)

        learning_rate = scheduled_learning_rate(
            step,
            config.steps,
            config.warmup_steps,
            config.learning_rate,
            config.learning_rate_schedule,
        )
        optimizer.step(model.parameters(), gradients, learning_rate)
        completed_step = step + 1
        if completed_step in checkpoint_steps:
            actual_update = model.wqk - initial_wqk
            row: dict[str, Any] = {
                "attention": attention_variant,
                "position": position_variant,
                "dimension": dimension,
                "repeat": repeat,
                "seed": seed,
                "step": completed_step,
                "loss": last_loss,
                "accuracy": last_accuracy,
                "selected_tokens": int(selection_mask.sum()),
                "decomposition_relative_error": last_relative_error,
                "actual_wqk_update_symmetry": safe_symmetry(actual_update),
                "actual_update_cosine_with_negative_cumulative_gradient": (
                    cosine_similarity(
                        actual_update,
                        -(cumulative_masked + cumulative_visible),
                    )
                ),
                "actual_update_cosine_with_negative_masked_key_gradient": (
                    cosine_similarity(actual_update, -cumulative_masked)
                ),
                "actual_update_cosine_with_negative_visible_key_gradient": (
                    cosine_similarity(actual_update, -cumulative_visible)
                ),
            }
            row.update(
                component_metrics(
                    masked_gradient, visible_gradient, "instantaneous"
                )
            )
            row.update(
                component_metrics(
                    cumulative_masked,
                    cumulative_visible,
                    "cumulative",
                )
            )
            history.append(row)

    final = history[-1].copy()
    return history, final


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def median_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    identifier_fields = {
        "attention",
        "position",
        "dimension",
        "repeat",
        "seed",
        "step",
    }
    metrics = [field for field in rows[0] if field not in identifier_fields]
    result: list[dict[str, Any]] = []
    for position in POSITION_VARIANTS:
        for attention in ATTENTION_VARIANTS:
            selected = [
                row
                for row in rows
                if row["position"] == position
                and row["attention"] == attention
            ]
            record: dict[str, Any] = {
                "position": position,
                "attention": attention,
                "dimension": int(selected[0]["dimension"]),
                "step": int(selected[0]["step"]),
                "seeds": len(selected),
            }
            for metric in metrics:
                values = np.asarray(
                    [float(row[metric]) for row in selected], dtype=float
                )
                record[f"{metric}_median"] = float(np.nanmedian(values))
            result.append(record)
    return result


def checkpoint_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for step in sorted({int(row["step"]) for row in rows}):
        result.extend(
            median_summary(
                [row for row in rows if int(row["step"]) == step]
            )
        )
    return result


def format_number(value: float) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.3f}"


def write_analysis(
    summary: list[dict[str, Any]],
    checkpoints: list[dict[str, Any]],
    path: Path,
) -> None:
    lines = [
        "# Masked-key versus visible-key WQK gradient decomposition",
        "",
        "Each one-layer reciprocal-MLM run uses the minimal directly optimized ",
        "`WQK` architecture. Every exact training gradient is decomposed into ",
        "selected masked queries attending to masked keys and to visible keys. ",
        "The cumulative quantities sum the raw gradients seen during training; ",
        "the reported parameter update is the actual AdamW update.",
        "",
        "The symmetric-energy shares use an additive two-component attribution: ",
        "each component receives its own symmetric energy plus half of the ",
        "masked/visible cross-term. The two shares therefore sum to one.",
        "",
        "| Positions | Attention | Actual update symmetry | Cumulative gradient symmetry | Masked-key symmetry | Visible-key symmetry | Masked-key share of symmetric energy | Visible-key share of symmetric energy | Update cosine: masked | Update cosine: visible |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        values = [
            str(row["position"]),
            str(row["attention"]),
            format_number(float(row["actual_wqk_update_symmetry_median"])),
            format_number(float(row["cumulative_full_symmetry_median"])),
            format_number(
                float(row["cumulative_masked_key_symmetry_median"])
            ),
            format_number(
                float(row["cumulative_visible_key_symmetry_median"])
            ),
            format_number(
                float(
                    row[
                        "cumulative_masked_key_symmetric_energy_share_median"
                    ]
                )
            ),
            format_number(
                float(
                    row[
                        "cumulative_visible_key_symmetric_energy_share_median"
                    ]
                )
            ),
            format_number(
                float(
                    row[
                        "actual_update_cosine_with_negative_masked_key_gradient_median"
                    ]
                )
            ),
            format_number(
                float(
                    row[
                        "actual_update_cosine_with_negative_visible_key_gradient_median"
                    ]
                )
            ),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "`Masked-key symmetry` is literal `[MASK][MASK]^T` only in the ",
            "no-position condition. In the learned-position condition, masked ",
            "states are `LN(mask_embedding + position_embedding)` and are not ",
            "identical.",
        ]
    )
    learned_softmax_final = next(
        row
        for row in summary
        if row["position"] == "learned" and row["attention"] == "softmax"
    )
    learned_softmax_first = next(
        row
        for row in checkpoints
        if row["position"] == "learned"
        and row["attention"] == "softmax"
        and int(row["step"]) == 1
    )
    no_position_softmax_final = next(
        row
        for row in summary
        if row["position"] == "none" and row["attention"] == "softmax"
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "At the first step with learned positions and softmax, masked-key ",
            "terms account for "
            + format_number(
                100.0
                * float(
                    learned_softmax_first[
                        "instantaneous_masked_key_symmetric_energy_share_median"
                    ]
                )
            )
            + "% of the full gradient's symmetric energy. Thus the initial ",
            "symmetry bias is mostly seeded by masked-key interactions.",
            "",
            "Across training, the attribution reverses. At the final step, the ",
            "cumulative visible-key gradient has symmetry "
            + format_number(
                float(
                    learned_softmax_final[
                        "cumulative_visible_key_symmetry_median"
                    ]
                )
            )
            + " and its cosine with the actual AdamW update is "
            + format_number(
                float(
                    learned_softmax_final[
                        "actual_update_cosine_with_negative_visible_key_gradient_median"
                    ]
                )
            )
            + ". The corresponding masked-key cosine is "
            + format_number(
                float(
                    learned_softmax_final[
                        "actual_update_cosine_with_negative_masked_key_gradient_median"
                    ]
                )
            )
            + ". The final learned symmetry is therefore not explained only by ",
            "masked-key terms; the visible-context component becomes the dominant ",
            "aligned direction.",
            "",
            "In the no-position softmax control, masked-key gradients are exactly ",
            "symmetric, but final prediction accuracy is only "
            + format_number(
                float(no_position_softmax_final["accuracy_median"])
            )
            + " and actual update symmetry is "
            + format_number(
                float(
                    no_position_softmax_final[
                        "actual_wqk_update_symmetry_median"
                    ]
                )
            )
            + ". Literal `[MASK][MASK]^T` terms are therefore not sufficient for ",
            "the strong trained symmetry seen in the position-aware model.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    if args.dimension <= 0 or args.repeats <= 0 or args.steps <= 0:
        raise ValueError("dimension, repeats, and steps must be positive")
    if args.checkpoint_every <= 0:
        raise ValueError("checkpoint interval must be positive")
    config = ExperimentConfig(
        steps=args.steps,
        batch_size=32,
        learning_rate=1e-3,
        warmup_steps=0,
        learning_rate_schedule="constant",
        curve_every=args.checkpoint_every,
        architecture="direct_wqk",
    )
    reciprocal_mapping = build_reciprocal_two_cycles(
        config.vocabulary_size, args.seed + 991
    )
    repeat_seeds = np.random.SeedSequence(args.seed).spawn(args.repeats)

    histories: list[dict[str, Any]] = []
    finals: list[dict[str, Any]] = []
    for repeat, sequence in enumerate(repeat_seeds):
        seed = int(sequence.generate_state(1)[0])
        for position in POSITION_VARIANTS:
            for attention in ATTENTION_VARIANTS:
                history, final = run_condition(
                    args.dimension,
                    seed,
                    repeat,
                    attention,
                    position,
                    config,
                    reciprocal_mapping,
                )
                histories.extend(history)
                finals.append(final)
                print(
                    f"finished repeat={repeat} position={position} "
                    f"attention={attention}"
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = median_summary(finals)
    checkpoints = checkpoint_summary(histories)
    write_csv(histories, args.output_dir / "history.csv")
    write_csv(finals, args.output_dir / "final_metrics.csv")
    write_csv(summary, args.output_dir / "summary.csv")
    write_csv(checkpoints, args.output_dir / "checkpoint_summary.csv")
    write_analysis(summary, checkpoints, args.output_dir / "analysis.md")
    print(f"Wrote {len(finals)} runs to {args.output_dir}")


if __name__ == "__main__":
    main()
