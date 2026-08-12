#!/usr/bin/env python3
"""Combine the earlier small-width sweep with the stable large-width reruns."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from run_experiments import read_csv, run_key, summarize, write_csv


EARLIER_DIMENSIONS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384)
NEW_DIMENSIONS = (512, 640, 768, 1024)
ALL_DIMENSIONS = EARLIER_DIMENSIONS + NEW_DIMENSIONS


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    root = directory / "results_lr_schedule_ablation"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--earlier-dir",
        type=Path,
        default=root / "constant_lr_extended_to_2048",
    )
    parser.add_argument(
        "--new-dir",
        type=Path,
        default=root / "common_lr5e-4_warmup400_d512_1024",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "combined_common_schedule_through_1024",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    earlier_rows = read_csv(args.earlier_dir / "metrics.csv")
    new_rows = read_csv(args.new_dir / "metrics.csv")
    earlier_by_key = {run_key(row): row for row in earlier_rows}
    rows = [
        row
        for row in earlier_rows
        if int(float(row["dimension"])) in EARLIER_DIMENSIONS
    ]
    for row in new_rows:
        dimension = int(float(row["dimension"]))
        if dimension not in NEW_DIMENSIONS:
            raise ValueError(f"unexpected width {dimension} in {args.new_dir}")
        key = run_key(row)
        reference = earlier_by_key.get(key)
        if reference is None or int(float(reference["seed"])) != int(
            float(row["seed"])
        ):
            raise ValueError(f"paired-seed mismatch for {key}")
    rows.extend(new_rows)
    rows.sort(key=run_key)

    expected_runs = len(ALL_DIMENSIONS) * 2 * 2 * 5
    if len(rows) != expected_runs:
        raise ValueError(f"expected {expected_runs} runs; found {len(rows)}")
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

    earlier_config = json.loads((args.earlier_dir / "run_config.json").read_text())
    new_config = json.loads((args.new_dir / "run_config.json").read_text())
    combined_config = {
        **earlier_config,
        "dimensions": list(ALL_DIMENSIONS),
        "learning_rate": "mixed_by_dimension",
        "warmup_steps": "mixed_by_dimension",
        "learning_rate_schedule": "mixed_by_dimension",
        "schedule_by_dimension": {
            **{
                str(dimension): {
                    "learning_rate": 1e-3,
                    "warmup_steps": 0,
                    "learning_rate_schedule": "constant",
                }
                for dimension in EARLIER_DIMENSIONS
            },
            **{
                str(dimension): {
                    "learning_rate": float(new_config["learning_rate"]),
                    "warmup_steps": int(new_config["warmup_steps"]),
                    "learning_rate_schedule": new_config[
                        "learning_rate_schedule"
                    ],
                }
                for dimension in NEW_DIMENSIONS
            },
        },
        "sources": {
            "earlier_widths": str(args.earlier_dir.resolve()),
            "new_large_widths": str(args.new_dir.resolve()),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "metrics.csv")
    write_csv(summarize(rows), args.output_dir / "summary.csv")
    (args.output_dir / "run_config.json").write_text(
        json.dumps(combined_config, indent=2) + "\n"
    )
    earlier_history = args.earlier_dir / "history_d128.csv"
    if earlier_history.exists():
        shutil.copy2(earlier_history, args.output_dir / earlier_history.name)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
