#!/usr/bin/env python3
"""Regenerate checkpoint histories for one embedding dimension."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from experiment import ExperimentConfig, build_reciprocal_two_cycles, train_run


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    results = directory / "results_lr_schedule_ablation" / "constant_lr"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=results / "metrics.csv")
    parser.add_argument(
        "--run-config", type=Path, default=results / "run_config.json"
    )
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument(
        "--output", type=Path, default=results / "history_d256.csv"
    )
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    metrics = [
        row
        for row in read_csv(args.metrics)
        if int(float(row["dimension"])) == args.dimension
    ]
    if not metrics:
        raise ValueError(f"no metrics found for dimension {args.dimension}")

    run_config = json.loads(args.run_config.read_text())
    config_fields = {field.name for field in fields(ExperimentConfig)}
    config = ExperimentConfig(
        **{name: run_config[name] for name in config_fields if name in run_config}
    )
    config.validate()
    reciprocal_mapping = build_reciprocal_two_cycles(
        config.vocabulary_size, int(run_config["seed"]) + 991
    )

    history: list[dict[str, Any]] = [] if args.no_resume else read_csv(args.output)
    completed = {
        (
            row["objective"],
            row["dataset"],
            int(float(row["repeat"])),
        )
        for row in history
        if int(float(row["step"])) == config.steps
    }
    metrics.sort(
        key=lambda row: (
            row["objective"],
            row["dataset"],
            int(float(row["repeat"])),
        )
    )
    total = len(metrics)
    for index, row in enumerate(metrics, start=1):
        objective = row["objective"]
        dataset = row["dataset"]
        repeat = int(float(row["repeat"]))
        seed = int(float(row["seed"]))
        key = (objective, dataset, repeat)
        if key in completed:
            continue
        final_metrics, checkpoints = train_run(
            args.dimension,
            seed,
            dataset,
            objective,
            config,
            reciprocal_mapping,
            collect_history=True,
        )
        if not np.isclose(
            final_metrics["wqk_final_symmetry"],
            float(row["wqk_final_symmetry"]),
            rtol=1e-7,
            atol=1e-9,
        ):
            raise AssertionError(f"regenerated final symmetry differs for {key}")
        history = [
            item
            for item in history
            if (
                item["objective"],
                item["dataset"],
                int(float(item["repeat"])),
            )
            != key
        ]
        for checkpoint in checkpoints:
            checkpoint_row: dict[str, Any] = dict(checkpoint)
            checkpoint_row.update(
                objective=objective,
                dataset=dataset,
                dimension=args.dimension,
                repeat=repeat,
                seed=seed,
            )
            history.append(checkpoint_row)
        history.sort(
            key=lambda item: (
                item["objective"],
                item["dataset"],
                int(float(item["repeat"])),
                int(float(item["step"])),
            )
        )
        write_csv(history, args.output)
        completed.add(key)
        print(
            f"[{len(completed):2d}/{total}] {objective:14s} {dataset:22s} "
            f"repeat={repeat + 1} checkpoints={len(checkpoints)}",
            flush=True,
        )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
