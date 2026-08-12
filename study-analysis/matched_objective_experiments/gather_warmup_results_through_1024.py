#!/usr/bin/env python3
"""Gather the completed width sweep, replacing unstable widths with warm-up runs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from run_experiments import read_csv, run_key, summarize, write_csv


DIMENSIONS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512, 640, 768, 1024)
REPLACEMENTS = {
    640: ("full_warmup_decay50_d640", 50),
    1024: ("full_warmup_decay400_d1024", 400),
}


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    root = directory / "results_lr_schedule_ablation"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=root / "constant_lr_extended_to_2048",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "warmup_recovered_through_1024",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_rows = read_csv(args.source_dir / "metrics.csv")
    source_by_key = {run_key(row): row for row in source_rows}
    rows = [
        row
        for row in source_rows
        if int(float(row["dimension"])) in DIMENSIONS
        and int(float(row["dimension"])) not in REPLACEMENTS
    ]

    schedule_by_dimension: dict[str, dict[str, object]] = {
        str(dimension): {
            "learning_rate_schedule": "constant",
            "warmup_steps": 0,
        }
        for dimension in DIMENSIONS
    }
    for dimension, (directory_name, warmup_steps) in REPLACEMENTS.items():
        recovery_dir = args.source_dir.parent / directory_name
        recovery_rows = read_csv(recovery_dir / "metrics.csv")
        if len(recovery_rows) != 20:
            raise ValueError(
                f"expected 20 completed recovery runs at width {dimension}; "
                f"found {len(recovery_rows)}"
            )
        for row in recovery_rows:
            if int(float(row["dimension"])) != dimension:
                raise ValueError(f"unexpected width in {recovery_dir}")
            key = run_key(row)
            reference = source_by_key.get(key)
            if reference is None or int(float(reference["seed"])) != int(
                float(row["seed"])
            ):
                raise ValueError(f"paired-seed mismatch for {key}")
        rows.extend(recovery_rows)
        schedule_by_dimension[str(dimension)] = {
            "learning_rate_schedule": "warmup_linear_decay",
            "warmup_steps": warmup_steps,
        }

    rows.sort(key=run_key)
    expected_runs = len(DIMENSIONS) * 2 * 2 * 5
    if len(rows) != expected_runs:
        raise ValueError(f"expected {expected_runs} gathered runs; found {len(rows)}")
    counts: dict[tuple[str, str, int], int] = {}
    for row in rows:
        group = (
            str(row["objective"]),
            str(row["dataset"]),
            int(float(row["dimension"])),
        )
        counts[group] = counts.get(group, 0) + 1
    if set(counts.values()) != {5}:
        raise ValueError("every objective/dataset/width group must contain five seeds")

    source_config = json.loads((args.source_dir / "run_config.json").read_text())
    gathered_config = {
        **source_config,
        "dimensions": list(DIMENSIONS),
        "learning_rate_schedule": "mixed_by_dimension",
        "warmup_steps": None,
        "schedule_by_dimension": schedule_by_dimension,
        "replacement_sources": {
            str(dimension): directory_name
            for dimension, (directory_name, _) in REPLACEMENTS.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "metrics.csv")
    write_csv(summarize(rows), args.output_dir / "summary.csv")
    (args.output_dir / "run_config.json").write_text(
        json.dumps(gathered_config, indent=2) + "\n"
    )
    source_history = args.source_dir / "history_d128.csv"
    if source_history.exists():
        shutil.copy2(source_history, args.output_dir / source_history.name)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
