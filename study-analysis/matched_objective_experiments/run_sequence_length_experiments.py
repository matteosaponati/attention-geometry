#!/usr/bin/env python3
"""Run the MLM-only sequence-length sweep at fixed embedding dimension 256."""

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
    ExperimentConfig,
    build_reciprocal_two_cycles,
    train_run,
)


DEFAULT_SEQUENCE_LENGTHS = (
    16,
    32,
    48,
    64,
    80,
    96,
    112,
    128,
    160,
    192,
    224,
    256,
)
OBJECTIVE = "uniform_mlm"
DIMENSION = 256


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


def run_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (
        str(row["dataset"]),
        int(float(row["sequence_length"])),
        int(float(row["repeat"])),
    )


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    identifiers = {
        "objective",
        "dataset",
        "dimension",
        "sequence_length",
        "repeat",
        "seed",
    }
    metric_names = [name for name in rows[0] if name not in identifiers]
    summary: list[dict[str, Any]] = []
    for dataset in DATASETS:
        lengths = sorted(
            {
                int(float(row["sequence_length"]))
                for row in rows
                if row["dataset"] == dataset
            }
        )
        for sequence_length in lengths:
            selected = [
                row
                for row in rows
                if row["dataset"] == dataset
                and int(float(row["sequence_length"])) == sequence_length
            ]
            record: dict[str, Any] = {
                "objective": OBJECTIVE,
                "dataset": dataset,
                "dimension": DIMENSION,
                "sequence_length": sequence_length,
                "repeats": len(selected),
            }
            for metric in metric_names:
                values = np.asarray(
                    [
                        float(row[metric])
                        for row in selected
                        if row.get(metric, "") != ""
                    ],
                    dtype=float,
                )
                record[f"{metric}_mean"] = float(values.mean())
                record[f"{metric}_std"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                )
                record[f"{metric}_q1"] = float(np.quantile(values, 0.25))
                record[f"{metric}_median"] = float(np.median(values))
                record[f"{metric}_q3"] = float(np.quantile(values, 0.75))
            summary.append(record)
    return summary


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence-lengths",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEQUENCE_LENGTHS),
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-batches", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument(
        "--architecture",
        choices=(
            "attention_only",
            "direct_wqk",
            "direct_wqk_no_softmax",
            "direct_wqk_multihead",
            "direct_wqk_multihead_wv_wo",
            "direct_wqk_multihead_wv_wo_no_softmax",
            "standard_multihead",
        ),
        default="attention_only",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=directory / "results_sequence_length_sweep" / "mlm_attention_only",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore existing metrics and rerun every condition",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lengths = list(args.sequence_lengths)
    if len(set(lengths)) != len(lengths):
        raise ValueError("sequence lengths must not contain duplicates")
    if any(length <= 0 or length % 16 for length in lengths):
        raise ValueError("every sequence length must be a positive multiple of 16")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")

    base_config = ExperimentConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=lengths[0],
        learning_rate=args.learning_rate,
        warmup_steps=0,
        learning_rate_schedule="constant",
        validation_batches=args.validation_batches,
        architecture=args.architecture,
    )
    base_config.validate()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.csv"
    summary_path = args.output_dir / "summary.csv"
    config_path = args.output_dir / "run_config.json"
    run_config = {
        **asdict(base_config),
        "sequence_length": "varied",
        "sequence_lengths": lengths,
        "dimension": DIMENSION,
        "repeats": args.repeats,
        "seed": args.seed,
        "datasets": list(DATASETS),
        "objectives": [OBJECTIVE],
    }
    if not args.no_resume and config_path.exists():
        existing_config = json.loads(config_path.read_text())
        if existing_config != run_config:
            raise ValueError(
                "cannot resume an output directory with a different configuration"
            )

    metrics = [] if args.no_resume else read_csv(metrics_path)
    completed = {run_key(row) for row in metrics}
    reciprocal_mapping = build_reciprocal_two_cycles(
        base_config.vocabulary_size, args.seed + 991
    )
    paired_seeds = np.random.SeedSequence(args.seed).spawn(
        len(lengths) * args.repeats
    )
    specifications: list[tuple[int, int, int]] = []
    seed_index = 0
    for sequence_length in lengths:
        for repeat in range(args.repeats):
            seed = int(paired_seeds[seed_index].generate_state(1)[0])
            seed_index += 1
            specifications.append((sequence_length, repeat, seed))

    total_runs = len(specifications) * len(DATASETS)
    started = time.perf_counter()
    completed_this_call = 0
    for sequence_length, repeat, seed in specifications:
        config = ExperimentConfig(
            **{
                **asdict(base_config),
                "sequence_length": sequence_length,
            }
        )
        config.validate()
        for dataset in DATASETS:
            key = (dataset, sequence_length, repeat)
            if key in completed:
                continue
            final_metrics, _ = train_run(
                DIMENSION,
                seed,
                dataset,
                OBJECTIVE,
                config,
                reciprocal_mapping,
                collect_history=False,
            )
            row: dict[str, Any] = dict(final_metrics)
            row.update(
                objective=OBJECTIVE,
                dataset=dataset,
                dimension=DIMENSION,
                sequence_length=sequence_length,
                repeat=repeat,
                seed=seed,
            )
            metrics.append(row)
            completed.add(key)
            completed_this_call += 1
            metrics.sort(key=run_key)
            write_csv(metrics, metrics_path)
            write_csv(summarize(metrics), summary_path)
            config_path.write_text(json.dumps(run_config, indent=2) + "\n")
            print(
                f"[{len(completed):3d}/{total_runs}] "
                f"{dataset:22s} length={sequence_length:3d} "
                f"rep={repeat + 1}/{args.repeats} "
                f"accuracy={final_metrics['diagnostic_mlm_accuracy']:.3f} "
                f"sWQK={final_metrics['wqk_final_symmetry']:+.3f} "
                f"sU={final_metrics['wqk_update_symmetry']:+.3f} "
                f"lambda={final_metrics['relative_update_energy_lambda']:.3f}",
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
