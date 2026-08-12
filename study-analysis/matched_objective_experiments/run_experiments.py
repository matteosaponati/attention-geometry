#!/usr/bin/env python3
"""Run the complete reciprocal/irreversible x MLM/AR width experiment."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from experiment import (
    DATASETS,
    OBJECTIVES,
    ExperimentConfig,
    build_reciprocal_two_cycles,
    train_run,
)
from plot_results import make_all_figures


DEFAULT_DIMENSIONS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    identifiers = {
        "objective",
        "dataset",
        "dimension",
        "repeat",
        "seed",
    }
    metric_names = [name for name in rows[0] if name not in identifiers]
    summary: list[dict[str, Any]] = []
    for objective in OBJECTIVES:
        for dataset in DATASETS:
            dimensions = sorted(
                {
                    int(float(row["dimension"]))
                    for row in rows
                    if row["objective"] == objective and row["dataset"] == dataset
                }
            )
            for dimension in dimensions:
                selected = [
                    row
                    for row in rows
                    if row["objective"] == objective
                    and row["dataset"] == dataset
                    and int(float(row["dimension"])) == dimension
                ]
                record: dict[str, Any] = {
                    "objective": objective,
                    "dataset": dataset,
                    "dimension": dimension,
                    "repeats": len(selected),
                }
                for metric in metric_names:
                    raw_values = [
                        row.get(metric, "") for row in selected
                    ]
                    values = np.asarray(
                        [float(value) for value in raw_values if value != ""],
                        dtype=float,
                    )
                    if len(values):
                        record[f"{metric}_mean"] = float(values.mean())
                        record[f"{metric}_std"] = (
                            float(values.std(ddof=1)) if len(values) > 1 else 0.0
                        )
                    else:
                        record[f"{metric}_mean"] = float("nan")
                        record[f"{metric}_std"] = float("nan")
                summary.append(record)
    return summary


def run_key(row: dict[str, Any]) -> tuple[str, str, int, int]:
    return (
        str(row["objective"]),
        str(row["dataset"]),
        int(float(row["dimension"])),
        int(float(row["repeat"])),
    )


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dimensions", type=int, nargs="+", default=list(DEFAULT_DIMENSIONS)
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument(
        "--learning-rate-schedule",
        choices=("warmup_linear_decay", "warmup_constant", "constant"),
        default="warmup_linear_decay",
        help=(
            "optimizer schedule; warmup_constant isolates warmup without "
            "decay, and constant disables both warmup and decay"
        ),
    )
    parser.add_argument("--validation-batches", type=int, default=64)
    parser.add_argument("--curve-validation-batches", type=int, default=16)
    parser.add_argument("--curve-every", type=int, default=50)
    parser.add_argument("--uniform-mask-probability", type=float, default=0.15)
    parser.add_argument("--target-ar-probability", type=float, default=0.30)
    parser.add_argument(
        "--architecture",
        choices=(
            "attention_only",
            "attention_mlp",
            "direct_wqk",
            "direct_wqk_no_softmax",
            "direct_wqk_multihead",
            "direct_wqk_multihead_wv_wo",
            "direct_wqk_multihead_wv_wo_no_softmax",
            "standard_multihead",
            "standard_multihead_mlp",
            "standard_multihead_2layer_mlp",
        ),
        default="attention_only",
        help=(
            "factorized attention, factorized attention plus a GELU MLP, or "
            "direct-WQK attention with no WV or attention-output projection; "
            "the no-softmax variant uses raw scores, and the multi-head "
            "variant partitions one parameter-matched WQK across heads"
            "; the WV/WO variant retains that score parameterization while "
            "adding learned value and output projections, with an optional "
            "raw-score no-softmax ablation"
            "; standard_multihead uses factorized WQ/WK/WV, learned WO, "
            "and per-head softmax, while standard_multihead_mlp adds a "
            "pre-normalized GELU feed-forward block; "
            "standard_multihead_2layer_mlp stacks two such blocks"
        ),
    )
    parser.add_argument(
        "--mlp-expansion",
        type=int,
        default=4,
        help="MLP hidden width as a multiple of embedding width",
    )
    parser.add_argument("--target-head-dimension", type=int, default=16)
    parser.add_argument("--minimum-head-dimension", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument(
        "--output-dir", type=Path, default=directory / "results"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore any existing metrics and rerun every condition",
    )
    parser.add_argument(
        "--refresh-target-ar-history",
        action="store_true",
        help=(
            "rerun only width-128 target-only AR conditions to refresh "
            "native causal checkpoint metrics"
        ),
    )
    parser.add_argument(
        "--refresh-target-ar-all",
        action="store_true",
        help=(
            "rerun every target-only AR condition to refresh native causal "
            "forward and backward metrics"
        ),
    )
    parser.add_argument(
        "--refresh-d128-history-all",
        action="store_true",
        help=(
            "rerun all width-128 conditions to refresh symmetry and "
            "directionality checkpoint metrics"
        ),
    )
    parser.add_argument(
        "--refresh-missing-final-directionality",
        action="store_true",
        help=(
            "rerun only conditions whose final WQK directionality metric is "
            "missing"
        ),
    )
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(set(args.dimensions)) != len(args.dimensions):
        raise ValueError("dimensions must not contain duplicates")
    if 128 not in args.dimensions:
        raise ValueError("dimension 128 is required for Figure 3")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    config = ExperimentConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        uniform_mask_probability=args.uniform_mask_probability,
        target_ar_probability=args.target_ar_probability,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        learning_rate_schedule=args.learning_rate_schedule,
        validation_batches=args.validation_batches,
        curve_validation_batches=args.curve_validation_batches,
        curve_every=args.curve_every,
        architecture=args.architecture,
        mlp_expansion=args.mlp_expansion,
        target_head_dimension=args.target_head_dimension,
        minimum_head_dimension=args.minimum_head_dimension,
    )
    config.validate()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.csv"
    history_path = args.output_dir / "history_d128.csv"
    run_config_path = args.output_dir / "run_config.json"
    run_config = {
        **asdict(config),
        "dimensions": args.dimensions,
        "repeats": args.repeats,
        "seed": args.seed,
        "datasets": list(DATASETS),
        "objectives": list(OBJECTIVES),
    }
    if not args.no_resume and metrics_path.exists() and run_config_path.exists():
        existing_config = json.loads(run_config_path.read_text())
        # Older attention-only outputs predate these explicit fields.
        existing_config.setdefault("architecture", "attention_only")
        existing_config.setdefault("mlp_expansion", 4)
        existing_config.setdefault("target_head_dimension", 16)
        existing_config.setdefault("minimum_head_dimension", 8)
        mismatches = {
            key: (existing_config.get(key), expected)
            for key, expected in run_config.items()
            if existing_config.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                "cannot resume an output directory with a different experiment "
                f"configuration: {mismatches}. Use a new --output-dir or pass "
                "--no-resume to replace the existing run."
            )
    metrics: list[dict[str, Any]] = [] if args.no_resume else read_csv(metrics_path)
    history: list[dict[str, Any]] = [] if args.no_resume else read_csv(history_path)
    if args.refresh_missing_final_directionality:
        refresh_keys = {
            run_key(row)
            for row in metrics
            if row.get("wqk_final_directionality_score", "") == ""
        }
        metrics = [row for row in metrics if run_key(row) not in refresh_keys]
        history = [row for row in history if run_key(row) not in refresh_keys]
    if args.refresh_d128_history_all:
        refresh_keys = {
            (objective, dataset, 128, repeat)
            for objective in OBJECTIVES
            for dataset in DATASETS
            for repeat in range(args.repeats)
        }
        metrics = [row for row in metrics if run_key(row) not in refresh_keys]
        history = [row for row in history if run_key(row) not in refresh_keys]
    if args.refresh_target_ar_all:
        refresh_keys = {
            ("target_only_ar", dataset, dimension, repeat)
            for dataset in DATASETS
            for dimension in args.dimensions
            for repeat in range(args.repeats)
        }
        metrics = [row for row in metrics if run_key(row) not in refresh_keys]
        history = [row for row in history if run_key(row) not in refresh_keys]
    if args.refresh_target_ar_history:
        refresh_keys = {
            ("target_only_ar", dataset, 128, repeat)
            for dataset in DATASETS
            for repeat in range(args.repeats)
        }
        metrics = [row for row in metrics if run_key(row) not in refresh_keys]
        history = [row for row in history if run_key(row) not in refresh_keys]
    completed = {run_key(row) for row in metrics}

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

    total_runs = len(specifications) * len(OBJECTIVES) * len(DATASETS)
    started = time.perf_counter()
    completed_this_call = 0
    for dimension, repeat, seed in specifications:
        for objective in OBJECTIVES:
            for dataset in DATASETS:
                key = (objective, dataset, dimension, repeat)
                if key in completed:
                    continue
                final_metrics, run_history = train_run(
                    dimension,
                    seed,
                    dataset,
                    objective,
                    config,
                    reciprocal_mapping,
                    collect_history=dimension == 128,
                )
                row: dict[str, Any] = dict(final_metrics)
                row.update(
                    objective=objective,
                    dataset=dataset,
                    dimension=dimension,
                    repeat=repeat,
                    seed=seed,
                )
                metrics.append(row)
                for checkpoint in run_history:
                    history_row: dict[str, Any] = dict(checkpoint)
                    history_row.update(
                        objective=objective,
                        dataset=dataset,
                        dimension=dimension,
                        repeat=repeat,
                        seed=seed,
                    )
                    history.append(history_row)
                completed.add(key)
                completed_this_call += 1
                write_csv(metrics, metrics_path)
                write_csv(history, history_path)
                native_forward_accuracy = (
                    final_metrics["causal_target_accuracy"]
                    if objective == "target_only_ar"
                    else final_metrics["diagnostic_target_accuracy"]
                )
                native_backward_accuracy = (
                    final_metrics["causal_backward_source_accuracy"]
                    if objective == "target_only_ar"
                    else final_metrics["diagnostic_source_accuracy"]
                )
                print(
                    f"[{len(completed):3d}/{total_runs}] "
                    f"{objective:14s} {dataset:22s} d={dimension:3d} "
                    f"rep={repeat + 1}/{args.repeats} "
                    f"diag={final_metrics['diagnostic_mlm_accuracy']:.3f} "
                    f"back={native_backward_accuracy:.3f} "
                    f"fwd={native_forward_accuracy:.3f} "
                    f"sWQK={final_metrics['wqk_final_symmetry']:+.3f} "
                    f"tokens={final_metrics['selected_tokens_per_sequence']:.3f}",
                    flush=True,
                )

    metrics.sort(key=lambda row: run_key(row))
    history.sort(
        key=lambda row: (
            str(row["objective"]),
            str(row["dataset"]),
            int(float(row["repeat"])),
            int(float(row["step"])),
        )
    )
    write_csv(metrics, metrics_path)
    write_csv(history, history_path)
    write_csv(summarize(metrics), args.output_dir / "summary.csv")
    run_config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    if not args.skip_plots:
        make_all_figures(metrics_path, history_path, args.output_dir)
    print(
        f"Completed {completed_this_call} new runs in "
        f"{time.perf_counter() - started:.1f}s. Outputs: {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
