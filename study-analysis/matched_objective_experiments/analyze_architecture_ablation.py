#!/usr/bin/env python3
"""Compare constant-LR attention-only and attention-plus-MLP sweeps."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable


METRICS = (
    "native_forward_accuracy",
    "native_backward_accuracy",
    "diagnostic_mlm_accuracy",
    "wqk_final_symmetry",
    "wqk_update_symmetry",
    "relative_update_energy_lambda",
    "wqk_final_directionality_score",
    "final_training_loss",
    "parameter_count",
)

DISPLAY_METRICS = (
    "native_forward_accuracy",
    "native_backward_accuracy",
    "wqk_final_symmetry",
    "wqk_update_symmetry",
    "relative_update_energy_lambda",
)


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attention-only-dir",
        type=Path,
        default=directory / "results_lr_schedule_ablation" / "constant_lr",
    )
    parser.add_argument(
        "--attention-mlp-dir",
        type=Path,
        default=directory / "results_architecture_ablation" / "attention_mlp",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=directory / "results_architecture_ablation",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_key(row: dict[str, str]) -> tuple[str, str, int, int]:
    return (
        row["objective"],
        row["dataset"],
        int(float(row["dimension"])),
        int(float(row["repeat"])),
    )


def value(row: dict[str, str], metric: str) -> float:
    if metric == "native_forward_accuracy":
        source = (
            "causal_target_accuracy"
            if row["objective"] == "target_only_ar"
            else "diagnostic_target_accuracy"
        )
    elif metric == "native_backward_accuracy":
        source = (
            "causal_backward_source_accuracy"
            if row["objective"] == "target_only_ar"
            else "diagnostic_source_accuracy"
        )
    else:
        source = metric
    return float(row[source])


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def paired_stats(values: list[float]) -> dict[str, float]:
    average = mean(values)
    if len(values) > 1:
        standard_deviation = statistics.stdev(values)
        standard_error = standard_deviation / math.sqrt(len(values))
    else:
        standard_deviation = 0.0
        standard_error = 0.0
    return {
        "mean": average,
        "std": standard_deviation,
        "sem": standard_error,
        "ci95_low": average - 1.96 * standard_error,
        "ci95_high": average + 1.96 * standard_error,
        "positive_fraction": sum(item > 0.0 for item in values) / len(values),
    }


def fmt(number: float) -> str:
    return f"{number:.3f}"


def validate_configs(
    attention_only_config: dict[str, Any], attention_mlp_config: dict[str, Any]
) -> None:
    shared_fields = (
        "steps",
        "batch_size",
        "sequence_length",
        "vocabulary_size",
        "hidden_bits",
        "uniform_mask_probability",
        "target_ar_probability",
        "learning_rate",
        "learning_rate_schedule",
        "validation_batches",
        "curve_validation_batches",
        "curve_every",
        "dimensions",
        "repeats",
        "seed",
        "datasets",
        "objectives",
    )
    mismatches = {
        field: (attention_only_config.get(field), attention_mlp_config.get(field))
        for field in shared_fields
        if attention_only_config.get(field) != attention_mlp_config.get(field)
    }
    if mismatches:
        raise ValueError(f"non-architecture configuration mismatch: {mismatches}")
    if attention_only_config.get("learning_rate_schedule") != "constant":
        raise ValueError("attention-only comparison must use constant LR")
    if attention_mlp_config.get("learning_rate_schedule") != "constant":
        raise ValueError("attention-plus-MLP comparison must use constant LR")
    if attention_mlp_config.get("architecture") != "attention_mlp":
        raise ValueError("new comparison condition is not attention_mlp")


def main() -> None:
    args = parse_args()
    attention_only_config = read_json(args.attention_only_dir / "run_config.json")
    attention_mlp_config = read_json(args.attention_mlp_dir / "run_config.json")
    validate_configs(attention_only_config, attention_mlp_config)

    attention_only_rows = read_csv(args.attention_only_dir / "metrics.csv")
    attention_mlp_rows = read_csv(args.attention_mlp_dir / "metrics.csv")
    attention_only = {run_key(row): row for row in attention_only_rows}
    attention_mlp = {run_key(row): row for row in attention_mlp_rows}
    if attention_only.keys() != attention_mlp.keys():
        missing_mlp = sorted(attention_only.keys() - attention_mlp.keys())
        missing_attention_only = sorted(
            attention_mlp.keys() - attention_only.keys()
        )
        raise ValueError(
            f"unpaired runs: missing MLP={missing_mlp}; "
            f"missing attention-only={missing_attention_only}"
        )

    paired_rows: list[dict[str, Any]] = []
    for key in sorted(attention_only):
        attention_only_row = attention_only[key]
        attention_mlp_row = attention_mlp[key]
        if attention_only_row["seed"] != attention_mlp_row["seed"]:
            raise ValueError(f"seed mismatch for {key}")
        record: dict[str, Any] = {
            "objective": key[0],
            "dataset": key[1],
            "dimension": key[2],
            "repeat": key[3],
            "seed": attention_only_row["seed"],
        }
        for metric in METRICS:
            attention_only_value = value(attention_only_row, metric)
            attention_mlp_value = value(attention_mlp_row, metric)
            record[f"attention_only_{metric}"] = attention_only_value
            record[f"attention_mlp_{metric}"] = attention_mlp_value
            record[f"delta_{metric}"] = (
                attention_mlp_value - attention_only_value
            )
        paired_rows.append(record)

    objectives = ("uniform_mlm", "target_only_ar")
    datasets = ("reciprocal_two_cycle", "irreversible")
    group_rows: list[dict[str, Any]] = []
    for objective in objectives:
        for dataset in datasets:
            selected = [
                row
                for row in paired_rows
                if row["objective"] == objective and row["dataset"] == dataset
            ]
            for metric in METRICS:
                differences = [float(row[f"delta_{metric}"]) for row in selected]
                stats = paired_stats(differences)
                group_rows.append(
                    {
                        "objective": objective,
                        "dataset": dataset,
                        "metric": metric,
                        "n": len(selected),
                        "attention_only_mean": mean(
                            [
                                float(row[f"attention_only_{metric}"])
                                for row in selected
                            ]
                        ),
                        "attention_mlp_mean": mean(
                            [
                                float(row[f"attention_mlp_{metric}"])
                                for row in selected
                            ]
                        ),
                        "paired_delta_mean": stats["mean"],
                        "paired_delta_std": stats["std"],
                        "paired_delta_sem": stats["sem"],
                        "paired_delta_ci95_low": stats["ci95_low"],
                        "paired_delta_ci95_high": stats["ci95_high"],
                        "paired_delta_positive_fraction": stats[
                            "positive_fraction"
                        ],
                    }
                )

    width_rows: list[dict[str, Any]] = []
    for objective in objectives:
        for dataset in datasets:
            selected_dimensions = sorted(
                {
                    int(row["dimension"])
                    for row in paired_rows
                    if row["objective"] == objective
                    and row["dataset"] == dataset
                }
            )
            for dimension in selected_dimensions:
                selected = [
                    row
                    for row in paired_rows
                    if row["objective"] == objective
                    and row["dataset"] == dataset
                    and int(row["dimension"]) == dimension
                ]
                for metric in METRICS:
                    differences = [
                        float(row[f"delta_{metric}"]) for row in selected
                    ]
                    stats = paired_stats(differences)
                    width_rows.append(
                        {
                            "objective": objective,
                            "dataset": dataset,
                            "dimension": dimension,
                            "metric": metric,
                            "n": len(selected),
                            "attention_only_mean": mean(
                                [
                                    float(row[f"attention_only_{metric}"])
                                    for row in selected
                                ]
                            ),
                            "attention_mlp_mean": mean(
                                [
                                    float(row[f"attention_mlp_{metric}"])
                                    for row in selected
                                ]
                            ),
                            "paired_delta_mean": stats["mean"],
                            "paired_delta_std": stats["std"],
                            "paired_delta_sem": stats["sem"],
                            "paired_delta_ci95_low": stats["ci95_low"],
                            "paired_delta_ci95_high": stats["ci95_high"],
                            "paired_delta_positive_fraction": stats[
                                "positive_fraction"
                            ],
                        }
                    )

    def architecture_value(
        architecture: str, key: tuple[str, str, int, int], metric: str
    ) -> float:
        source = attention_only if architecture == "attention_only" else attention_mlp
        return value(source[key], metric)

    contrast_rows: list[dict[str, Any]] = []

    def add_contrast(
        name: str,
        left_keys: list[tuple[str, str, int, int]],
        right_key: Callable[
            [tuple[str, str, int, int]], tuple[str, str, int, int]
        ],
    ) -> None:
        for architecture in ("attention_only", "attention_mlp"):
            for metric in METRICS:
                differences = [
                    architecture_value(architecture, key, metric)
                    - architecture_value(architecture, right_key(key), metric)
                    for key in left_keys
                ]
                stats = paired_stats(differences)
                contrast_rows.append(
                    {
                        "contrast": name,
                        "architecture": architecture,
                        "metric": metric,
                        "n": len(differences),
                        "mean_difference": stats["mean"],
                        "std": stats["std"],
                        "sem": stats["sem"],
                        "ci95_low": stats["ci95_low"],
                        "ci95_high": stats["ci95_high"],
                        "positive_fraction": stats["positive_fraction"],
                    }
                )

    for objective in objectives:
        left = [
            key
            for key in attention_only
            if key[0] == objective and key[1] == "reciprocal_two_cycle"
        ]
        add_contrast(
            f"reciprocal_minus_irreversible__{objective}",
            left,
            lambda key: (key[0], "irreversible", key[2], key[3]),
        )
    for dataset in datasets:
        left = [
            key
            for key in attention_only
            if key[0] == "uniform_mlm" and key[1] == dataset
        ]
        add_contrast(
            f"uniform_mlm_minus_target_only_ar__{dataset}",
            left,
            lambda key: ("target_only_ar", key[1], key[2], key[3]),
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(paired_rows, args.output_dir / "paired_differences.csv")
    write_csv(group_rows, args.output_dir / "group_summary.csv")
    write_csv(width_rows, args.output_dir / "width_summary.csv")
    write_csv(contrast_rows, args.output_dir / "contrast_summary.csv")

    group_lookup = {
        (row["objective"], row["dataset"], row["metric"]): row
        for row in group_rows
    }
    width_lookup = {
        (row["objective"], row["dataset"], row["dimension"], row["metric"]): row
        for row in width_rows
    }
    contrast_lookup = {
        (row["contrast"], row["architecture"], row["metric"]): row
        for row in contrast_rows
    }
    dimensions = attention_only_config["dimensions"]
    repeats = int(attention_only_config["repeats"])
    mlp_expansion = int(attention_mlp_config.get("mlp_expansion", 4))
    lines = [
        "# One-layer MLP architecture ablation (no warm-up)",
        "",
        f"The comparison contains {len(paired_rows)} exactly paired runs: "
        f"{len(dimensions)} widths, {repeats} seeds, two datasets, and two "
        "objectives. Both architectures use a constant learning rate of "
        f"{float(attention_only_config['learning_rate']):g} for "
        f"{int(attention_only_config['steps']):,} steps, with no warm-up or "
        "decay.",
        "",
        "The baseline is the one-layer, one-head attention-only model. The "
        f"new model adds one pre-normalized {mlp_expansion}x GELU feed-forward "
        "block with a residual connection after self-attention. All baseline "
        "parameters are initialized identically before the MLP-specific "
        "parameters are drawn.",
        "",
        "## Mean endpoint results",
        "",
        "Each cell is `attention only -> attention + MLP` and averages all "
        "widths and seeds in that condition.",
        "",
        "| Objective / data | Native forward | Native backward | Final WQK "
        "symmetry | Update symmetry | Relative update energy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        ("uniform_mlm", "reciprocal_two_cycle"): "MLM / reciprocal",
        ("uniform_mlm", "irreversible"): "MLM / irreversible",
        ("target_only_ar", "reciprocal_two_cycle"): "AR / reciprocal",
        ("target_only_ar", "irreversible"): "AR / irreversible",
    }
    for objective in objectives:
        for dataset in datasets:
            cells = []
            for metric in DISPLAY_METRICS:
                row = group_lookup[(objective, dataset, metric)]
                cells.append(
                    f"{fmt(float(row['attention_only_mean']))} -> "
                    f"{fmt(float(row['attention_mlp_mean']))}"
                )
            lines.append(
                f"| {labels[(objective, dataset)]} | " + " | ".join(cells) + " |"
            )

    lines.extend(
        [
            "",
            "## Paired MLP effects",
            "",
            "Deltas are `attention + MLP - attention only`; intervals are "
            "normal-approximation 95% confidence intervals over the 55 paired "
            "width/seed runs in each row.",
            "",
            "| Objective / data | Metric | Mean delta | 95% CI | Positive pairs |",
            "|---|---|---:|---:|---:|",
        ]
    )
    effect_metrics = (
        ("native_forward_accuracy", "Native forward accuracy"),
        ("native_backward_accuracy", "Native backward accuracy"),
        ("wqk_final_symmetry", "Final WQK symmetry"),
        ("wqk_update_symmetry", "WQK update symmetry"),
        ("relative_update_energy_lambda", "Relative update energy"),
    )
    for objective in objectives:
        for dataset in datasets:
            first = True
            for metric, metric_label in effect_metrics:
                row = group_lookup[(objective, dataset, metric)]
                condition = labels[(objective, dataset)] if first else ""
                first = False
                lines.append(
                    f"| {condition} | {metric_label} | "
                    f"{fmt(float(row['paired_delta_mean']))} | "
                    f"[{fmt(float(row['paired_delta_ci95_low']))}, "
                    f"{fmt(float(row['paired_delta_ci95_high']))}] | "
                    f"{float(row['paired_delta_positive_fraction']):.0%} |"
                )

    lines.extend(
        [
            "",
            "## Qualitative contrast check",
            "",
            "All values below are paired mean differences. Matching signs "
            "across architectures indicate that the qualitative contrast "
            "survived adding the MLP.",
            "",
            "| Contrast | Metric | Attention only | Attention + MLP |",
            "|---|---|---:|---:|",
        ]
    )
    reported_contrasts = (
        (
            "reciprocal_minus_irreversible__uniform_mlm",
            "MLM: reciprocal - irreversible",
            "native_backward_accuracy",
            "Native backward accuracy",
        ),
        (
            "reciprocal_minus_irreversible__target_only_ar",
            "AR: reciprocal - irreversible",
            "native_backward_accuracy",
            "Native backward accuracy",
        ),
        (
            "uniform_mlm_minus_target_only_ar__reciprocal_two_cycle",
            "Reciprocal: MLM - AR",
            "wqk_final_symmetry",
            "Final WQK symmetry",
        ),
        (
            "uniform_mlm_minus_target_only_ar__irreversible",
            "Irreversible: MLM - AR",
            "wqk_final_symmetry",
            "Final WQK symmetry",
        ),
    )
    for contrast, label, metric, metric_label in reported_contrasts:
        attention_only_contrast = contrast_lookup[
            (contrast, "attention_only", metric)
        ]
        attention_mlp_contrast = contrast_lookup[
            (contrast, "attention_mlp", metric)
        ]
        lines.append(
            f"| {label} | {metric_label} | "
            f"{fmt(float(attention_only_contrast['mean_difference']))} | "
            f"{fmt(float(attention_mlp_contrast['mean_difference']))} |"
        )

    def width_delta(
        objective: str, dataset: str, dimension: int, metric: str
    ) -> float:
        return float(
            width_lookup[(objective, dataset, dimension, metric)][
                "paired_delta_mean"
            ]
        )

    reciprocal_mlm_later_max = max(
        abs(
            width_delta(
                "uniform_mlm",
                "reciprocal_two_cycle",
                int(dimension),
                "native_forward_accuracy",
            )
        )
        for dimension in dimensions
        if int(dimension) >= 16
    )
    reciprocal_ar_later_max = max(
        abs(
            width_delta(
                "target_only_ar",
                "reciprocal_two_cycle",
                int(dimension),
                "native_forward_accuracy",
            )
        )
        for dimension in dimensions
        if int(dimension) >= 12
    )
    irreversible_mlm_wide_mean = mean(
        [
            width_delta(
                "uniform_mlm",
                "irreversible",
                int(dimension),
                "native_forward_accuracy",
            )
            for dimension in dimensions
            if int(dimension) >= 48
        ]
    )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Adding the MLP most consistently improves the irreversible tasks. "
            f"Pooled native accuracy rises by "
            f"{float(group_lookup[('uniform_mlm', 'irreversible', 'native_forward_accuracy')]['paired_delta_mean']):+.3f} "
            "forward and "
            f"{float(group_lookup[('uniform_mlm', 'irreversible', 'native_backward_accuracy')]['paired_delta_mean']):+.3f} "
            "backward for MLM, and irreversible AR forward accuracy rises by "
            f"{float(group_lookup[('target_only_ar', 'irreversible', 'native_forward_accuracy')]['paired_delta_mean']):+.3f}. "
            "The MLP does not change irreversible AR backward accuracy, which "
            "remains near zero as expected from the information-losing mapping.",
            "",
            "The reciprocal accuracy gains are almost entirely narrow-width "
            "convergence effects. Reciprocal MLM forward accuracy changes by "
            f"{width_delta('uniform_mlm', 'reciprocal_two_cycle', 8, 'native_forward_accuracy'):+.3f} "
            f"at d=8 and {width_delta('uniform_mlm', 'reciprocal_two_cycle', 12, 'native_forward_accuracy'):+.3f} "
            f"at d=12, but by at most {reciprocal_mlm_later_max:.3f} from d=16 "
            "upward. Reciprocal AR changes by "
            f"{width_delta('target_only_ar', 'reciprocal_two_cycle', 8, 'native_forward_accuracy'):+.3f} "
            f"at d=8 and by at most {reciprocal_ar_later_max:.3f} from d=12 "
            "upward because the attention-only model is already saturated. "
            "In contrast, the irreversible MLM forward gain averages "
            f"{irreversible_mlm_wide_mean:+.3f} even across d>=48.",
            "",
            "The WQK geometry changes are smaller and width-dependent. Pooled "
            "final WQK symmetry increases for irreversible MLM by "
            f"{float(group_lookup[('uniform_mlm', 'irreversible', 'wqk_final_symmetry')]['paired_delta_mean']):+.3f}, "
            "decreases for reciprocal AR by "
            f"{float(group_lookup[('target_only_ar', 'reciprocal_two_cycle', 'wqk_final_symmetry')]['paired_delta_mean']):+.3f}, "
            "and has intervals spanning zero in the other two conditions. "
            "Relative WQK update energy is lower in all four pooled conditions. "
            "The main reciprocal-versus-irreversible behavioral contrasts and "
            "the higher MLM-versus-AR WQK symmetry both retain their signs.",
        ]
    )

    baseline_parameters = mean(
        [value(row, "parameter_count") for row in attention_only_rows]
    )
    mlp_parameters = mean(
        [value(row, "parameter_count") for row in attention_mlp_rows]
    )
    lines.extend(
        [
            "",
            "## Scope notes",
            "",
            f"Across the width grid, mean parameter count changes from "
            f"{baseline_parameters:,.0f} to {mlp_parameters:,.0f} "
            f"({mlp_parameters / baseline_parameters:.2f}x). Consequently, "
            "this is an architectural-capacity ablation: any changes include "
            "both the MLP computation and its added parameters.",
            "",
            "The confidence intervals summarize paired variation over widths "
            "and seeds; they are descriptive because widths are deliberately "
            "heterogeneous experimental conditions rather than exchangeable "
            "samples from a population.",
            "",
        ]
    )
    (args.output_dir / "analysis.md").write_text("\n".join(lines))
    print(f"Wrote paired analysis for {len(paired_rows)} runs to {args.output_dir}")


if __name__ == "__main__":
    main()
