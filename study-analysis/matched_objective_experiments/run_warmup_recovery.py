#!/usr/bin/env python3
"""Rerun unstable large widths with warm-up and paired seeds."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from experiment import (
    DATASETS,
    OBJECTIVES,
    ExperimentConfig,
    build_reciprocal_two_cycles,
)
from run_embedding_extension import execute_run
from run_experiments import read_csv, run_key, summarize, write_csv


DEFAULT_DIMENSIONS = (640, 768, 1024, 1280, 1536, 1792, 2048)


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "constant_lr_extended_to_2048"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "warmup_constant_recovery_640_to_2048"
        ),
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        nargs="+",
        default=list(DEFAULT_DIMENSIONS),
    )
    parser.add_argument(
        "--repeat-indices",
        type=int,
        nargs="+",
        default=list(range(5)),
    )
    parser.add_argument(
        "--schedule",
        choices=("warmup_constant", "warmup_linear_decay"),
        default="warmup_constant",
    )
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="optional peak learning-rate override",
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    dimensions = list(args.dimensions)
    repeat_indices = list(args.repeat_indices)
    if len(set(dimensions)) != len(dimensions):
        raise ValueError("dimensions must not contain duplicates")
    if len(set(repeat_indices)) != len(repeat_indices):
        raise ValueError("repeat indices must not contain duplicates")

    reference_config_path = args.reference_dir / "run_config.json"
    if not reference_config_path.exists():
        raise FileNotFoundError("reference run configuration is missing")
    reference = json.loads(reference_config_path.read_text())
    reference_dimensions = [int(value) for value in reference["dimensions"]]
    repeats = int(reference["repeats"])
    if not set(dimensions).issubset(reference_dimensions):
        raise ValueError("recovery dimensions must exist in the reference grid")
    if any(repeat < 0 or repeat >= repeats for repeat in repeat_indices):
        raise ValueError("repeat index is outside the reference range")

    config_fields = {field.name for field in fields(ExperimentConfig)}
    base_values = {
        key: value for key, value in reference.items() if key in config_fields
    }
    base_values.update(
        warmup_steps=args.warmup_steps,
        learning_rate_schedule=args.schedule,
    )
    if args.learning_rate is not None:
        base_values["learning_rate"] = args.learning_rate
    config = ExperimentConfig(**base_values)
    config.validate()
    if config.architecture != "attention_only":
        raise ValueError("recovery requires factorized attention-only")

    run_config = {
        **asdict(config),
        "dimensions": dimensions,
        "repeats": repeats,
        "repeat_indices": repeat_indices,
        "seed": int(reference["seed"]),
        "datasets": list(DATASETS),
        "objectives": list(OBJECTIVES),
        "paired_seed_reference_dimensions": reference_dimensions,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.csv"
    summary_path = args.output_dir / "summary.csv"
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != run_config:
        raise ValueError("cannot resume with a different recovery configuration")
    config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    metrics = read_csv(metrics_path)
    completed = {run_key(row) for row in metrics}

    seed = int(reference["seed"])
    paired_seeds = np.random.SeedSequence(seed).spawn(
        len(reference_dimensions) * repeats
    )
    seed_lookup: dict[tuple[int, int], int] = {}
    seed_index = 0
    for dimension in reference_dimensions:
        for repeat in range(repeats):
            seed_lookup[(dimension, repeat)] = int(
                paired_seeds[seed_index].generate_state(1)[0]
            )
            seed_index += 1

    specifications: list[tuple[int, int, int, str, str]] = []
    for dimension in dimensions:
        for repeat in repeat_indices:
            paired_seed = seed_lookup[(dimension, repeat)]
            for objective in OBJECTIVES:
                for dataset in DATASETS:
                    key = (objective, dataset, dimension, repeat)
                    if key not in completed:
                        specifications.append(
                            (dimension, repeat, paired_seed, objective, dataset)
                        )

    reciprocal_mapping = build_reciprocal_two_cycles(
        config.vocabulary_size, seed + 991
    )
    total_runs = (
        len(dimensions)
        * len(repeat_indices)
        * len(OBJECTIVES)
        * len(DATASETS)
    )
    started = time.perf_counter()
    completed_this_call = 0
    if specifications:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    execute_run,
                    specification,
                    config,
                    reciprocal_mapping,
                ): specification
                for specification in specifications
            }
            for future in as_completed(futures):
                row: dict[str, Any] = future.result()
                metrics.append(row)
                completed.add(run_key(row))
                completed_this_call += 1
                metrics.sort(key=run_key)
                write_csv(metrics, metrics_path)
                write_csv(summarize(metrics), summary_path)
                objective = str(row["objective"])
                native_accuracy = (
                    float(row["diagnostic_mlm_accuracy"])
                    if objective == "uniform_mlm"
                    else float(row["causal_target_accuracy"])
                )
                print(
                    f"[{len(completed):3d}/{total_runs}] "
                    f"{objective:14s} {str(row['dataset']):22s} "
                    f"d={int(row['dimension']):4d} "
                    f"rep={int(row['repeat']) + 1}/{repeats} "
                    f"native_accuracy={native_accuracy:.3f} "
                    f"lambda={float(row['relative_update_energy_lambda']):.3f}",
                    flush=True,
                )

    metrics.sort(key=run_key)
    write_csv(metrics, metrics_path)
    write_csv(summarize(metrics), summary_path)
    config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    print(
        f"Completed {completed_this_call} new runs in "
        f"{time.perf_counter() - started:.1f}s. Outputs: {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
