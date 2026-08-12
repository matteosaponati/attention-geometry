#!/usr/bin/env python3
"""Extend the original constant-LR width sweep through dimension 2048."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import fields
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
from run_experiments import read_csv, run_key, summarize, write_csv


DEFAULT_NEW_DIMENSIONS = (
    320,
    384,
    512,
    640,
    768,
    1024,
    1280,
    1536,
    1792,
    2048,
)


def execute_run(
    specification: tuple[int, int, int, str, str],
    config: ExperimentConfig,
    reciprocal_mapping: np.ndarray,
) -> dict[str, Any]:
    dimension, repeat, seed, objective, dataset = specification
    final_metrics, _ = train_run(
        dimension,
        seed,
        dataset,
        objective,
        config,
        reciprocal_mapping,
        collect_history=False,
    )
    row: dict[str, Any] = dict(final_metrics)
    row.update(
        objective=objective,
        dataset=dataset,
        dimension=dimension,
        repeat=repeat,
        seed=seed,
    )
    return row


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "constant_lr_matrix_symmetries"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            directory
            / "results_lr_schedule_ablation"
            / "constant_lr_extended_to_2048"
        ),
    )
    parser.add_argument(
        "--new-dimensions",
        type=int,
        nargs="+",
        default=list(DEFAULT_NEW_DIMENSIONS),
    )
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    new_dimensions = list(args.new_dimensions)
    if len(set(new_dimensions)) != len(new_dimensions):
        raise ValueError("new dimensions must not contain duplicates")
    if any(dimension <= 256 for dimension in new_dimensions):
        raise ValueError("every extension dimension must be greater than 256")

    base_config_path = args.base_dir / "run_config.json"
    base_metrics_path = args.base_dir / "metrics.csv"
    if not base_config_path.exists() or not base_metrics_path.exists():
        raise FileNotFoundError("base metrics or run configuration is missing")
    base_run_config = json.loads(base_config_path.read_text())
    base_dimensions = [int(value) for value in base_run_config["dimensions"]]
    if set(base_dimensions) & set(new_dimensions):
        raise ValueError("new dimensions overlap the base sweep")
    all_dimensions = base_dimensions + new_dimensions
    if all_dimensions != sorted(all_dimensions):
        raise ValueError("combined dimensions must be strictly increasing")

    config_fields = {field.name for field in fields(ExperimentConfig)}
    config = ExperimentConfig(
        **{
            key: value
            for key, value in base_run_config.items()
            if key in config_fields
        }
    )
    config.validate()
    if config.architecture != "attention_only":
        raise ValueError("the base sweep must use factorized attention-only")
    if config.learning_rate_schedule != "constant" or config.warmup_steps != 0:
        raise ValueError("the base sweep must use constant LR with zero warm-up")

    run_config = dict(base_run_config)
    run_config["dimensions"] = all_dimensions
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.csv"
    history_path = args.output_dir / "history_d128.csv"
    summary_path = args.output_dir / "summary.csv"
    output_config_path = args.output_dir / "run_config.json"
    if not metrics_path.exists():
        shutil.copy2(base_metrics_path, metrics_path)
    base_history_path = args.base_dir / "history_d128.csv"
    if not history_path.exists() and base_history_path.exists():
        shutil.copy2(base_history_path, history_path)
    if output_config_path.exists():
        existing_config = json.loads(output_config_path.read_text())
        if existing_config != run_config:
            raise ValueError("cannot resume with a different configuration")
    output_config_path.write_text(json.dumps(run_config, indent=2) + "\n")

    metrics = read_csv(metrics_path)
    completed = {run_key(row) for row in metrics}
    seed = int(base_run_config["seed"])
    repeats = int(base_run_config["repeats"])
    paired_seeds = np.random.SeedSequence(seed).spawn(
        len(all_dimensions) * repeats
    )
    specifications: list[tuple[int, int, int, str, str]] = []
    expected_base_seeds: dict[tuple[int, int], int] = {}
    seed_index = 0
    for dimension in all_dimensions:
        for repeat in range(repeats):
            paired_seed = int(paired_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            if dimension in base_dimensions:
                expected_base_seeds[(dimension, repeat)] = paired_seed
            else:
                for objective in OBJECTIVES:
                    for dataset in DATASETS:
                        key = (objective, dataset, dimension, repeat)
                        if key not in completed:
                            specifications.append(
                                (
                                    dimension,
                                    repeat,
                                    paired_seed,
                                    objective,
                                    dataset,
                                )
                            )

    for row in metrics:
        dimension = int(float(row["dimension"]))
        repeat = int(float(row["repeat"]))
        if dimension in base_dimensions:
            expected_seed = expected_base_seeds[(dimension, repeat)]
            if int(float(row["seed"])) != expected_seed:
                raise ValueError(
                    f"base seed mismatch at dimension {dimension}, repeat {repeat}"
                )

    reciprocal_mapping = build_reciprocal_two_cycles(
        config.vocabulary_size, seed + 991
    )
    total_runs = len(all_dimensions) * repeats * len(OBJECTIVES) * len(DATASETS)
    started = time.perf_counter()
    completed_this_call = 0
    if specifications:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_specification = {
                executor.submit(
                    execute_run,
                    specification,
                    config,
                    reciprocal_mapping,
                ): specification
                for specification in specifications
            }
            for future in as_completed(future_to_specification):
                row = future.result()
                metrics.append(row)
                completed.add(run_key(row))
                completed_this_call += 1
                metrics.sort(key=run_key)
                write_csv(metrics, metrics_path)
                write_csv(summarize(metrics), summary_path)
                dimension = int(row["dimension"])
                repeat = int(row["repeat"])
                objective = str(row["objective"])
                dataset = str(row["dataset"])
                print(
                    f"[{len(completed):3d}/{total_runs}] "
                    f"{objective:14s} {dataset:22s} d={dimension:4d} "
                    f"rep={repeat + 1}/{repeats} "
                    f"accuracy={float(row['diagnostic_mlm_accuracy']):.3f} "
                    f"sWQK={float(row['wqk_final_symmetry']):+.3f} "
                    f"sU={float(row['wqk_update_symmetry']):+.3f} "
                    f"lambda={float(row['relative_update_energy_lambda']):.3f}",
                    flush=True,
                )

    metrics.sort(key=run_key)
    write_csv(metrics, metrics_path)
    write_csv(summarize(metrics), summary_path)
    output_config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    print(
        f"Completed {completed_this_call} new runs in "
        f"{time.perf_counter() - started:.1f}s. Outputs: {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
