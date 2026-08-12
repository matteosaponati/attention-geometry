#!/usr/bin/env python3
"""Controls for the size dependence and training evolution of symmetry.

The bounded score used here is

    s(M) = (||M_s||_F^2 - ||M_n||_F^2) / ||M||_F^2,

where M_s=(M+M.T)/2 and M_n=(M-M.T)/2.  This is the normalization
consistent with the stated [-1, 1] range in Definition 3.1.  Equation (22)
in the supplied PDF displays an extra leading factor 2; applying that factor
literally would instead produce a score in [-2, 2].

For i.i.d. Gaussian matrices, the Monte Carlo size control is sampled from
the exact finite-size distribution of the score.  This avoids allocating
hundreds of dense matrices as large as 4992 x 4992 while remaining exactly
equivalent in distribution to Xavier-normal matrix initialization.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def symmetry_score(matrix: np.ndarray) -> float:
    """Return the bounded symmetry score in [-1, 1]."""
    matrix = np.asarray(matrix)
    denominator = float(np.sum(matrix * matrix, dtype=np.float64))
    if denominator == 0.0:
        raise ValueError("The symmetry score is undefined for the zero matrix.")

    # This equals ||M_s||_F^2 - ||M_n||_F^2, but avoids two allocations.
    numerator = float(np.sum(matrix * matrix.T, dtype=np.float64))
    return float(np.clip(numerator / denominator, -1.0, 1.0))


def xavier_normal_matrix(
    rng: np.random.Generator, size: int, dtype: np.dtype = np.float32
) -> np.ndarray:
    """Initialize a square W_QK-like matrix with Xavier-normal entries.

    For a square linear map, Xavier normal has std=sqrt(2/(n+n))=1/sqrt(n).
    The symmetry score is scale invariant, but retaining this scale makes the
    training-update experiment easier to interpret.
    """
    return rng.standard_normal((size, size), dtype=dtype) / math.sqrt(size)


def exact_gaussian_score_samples(
    rng: np.random.Generator, size: int, trials: int
) -> np.ndarray:
    """Sample exact symmetry scores for i.i.d. Gaussian square matrices.

    The squared symmetric and skew-symmetric projection norms are independent
    chi-square variables with dimensions n(n+1)/2 and n(n-1)/2.  Therefore,
    the symmetric energy fraction is beta distributed and s=2*fraction-1.
    """
    symmetric_dimension = size * (size + 1) // 2
    skew_dimension = size * (size - 1) // 2
    symmetric_fraction = rng.beta(
        symmetric_dimension / 2.0, skew_dimension / 2.0, size=trials
    )
    return 2.0 * symmetric_fraction - 1.0


def partially_symmetric_update(
    rng: np.random.Generator,
    size: int,
    target_score: float,
    target_norm: float,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Generate a random dense update with a prescribed symmetry score.

    A Gaussian draw is decomposed into orthogonal symmetric and skew-symmetric
    parts.  Their energies are mixed so that the resulting update has exactly
    ``target_score`` (up to floating-point error) and Frobenius norm
    ``target_norm``.
    """
    if not -1.0 <= target_score <= 1.0:
        raise ValueError("target_score must lie in [-1, 1].")
    if target_norm <= 0.0:
        raise ValueError("target_norm must be positive.")

    random_matrix = rng.standard_normal((size, size), dtype=dtype)
    symmetric = 0.5 * (random_matrix + random_matrix.T)
    skew = random_matrix - symmetric

    symmetric_norm = float(np.linalg.norm(symmetric))
    skew_norm = float(np.linalg.norm(skew))
    symmetric_weight = math.sqrt((1.0 + target_score) / 2.0)
    skew_weight = math.sqrt((1.0 - target_score) / 2.0)

    update = (
        symmetric_weight * symmetric / symmetric_norm
        + skew_weight * skew / skew_norm
    )
    update *= target_norm
    return update.astype(dtype, copy=False)


def run_size_control(
    rng: np.random.Generator,
    sizes: np.ndarray,
    trials: int,
) -> dict[str, np.ndarray]:
    means = np.empty(len(sizes), dtype=np.float64)
    lower = np.empty(len(sizes), dtype=np.float64)
    upper = np.empty(len(sizes), dtype=np.float64)

    for index, size in enumerate(sizes):
        samples = exact_gaussian_score_samples(rng, int(size), trials)
        means[index] = samples.mean()
        lower[index], upper[index] = np.quantile(samples, [0.05, 0.95])

    return {
        "sizes": sizes,
        "mean": means,
        "q05": lower,
        "q95": upper,
        "theory": 1.0 / sizes.astype(np.float64),
    }


def run_dense_validation(
    rng: np.random.Generator, sizes: np.ndarray
) -> dict[str, np.ndarray]:
    """Instantiate literal Xavier matrices at representative sweep sizes."""
    means = np.empty(len(sizes), dtype=np.float64)
    trials_used = np.empty(len(sizes), dtype=np.int64)
    for index, size_value in enumerate(sizes):
        size = int(size_value)
        # More repeats where matrices are cheap and naturally more variable.
        trials = max(1, min(64, 2048 // size))
        scores = [
            symmetry_score(xavier_normal_matrix(rng, size)) for _ in range(trials)
        ]
        means[index] = np.mean(scores)
        trials_used[index] = trials
    return {"sizes": sizes, "mean": means, "trials": trials_used}


def run_training_control(
    rng: np.random.Generator,
    size: int,
    steps: int,
    learning_rate: float,
    update_score: float,
    update_relative_norm: float,
) -> dict[str, np.ndarray | float]:
    weights = xavier_normal_matrix(rng, size)
    initial_norm = float(np.linalg.norm(weights))
    update_norm = update_relative_norm * initial_norm

    scores = np.empty(steps + 1, dtype=np.float64)
    update_scores = np.empty(steps, dtype=np.float64)
    scores[0] = symmetry_score(weights)

    for step in range(steps):
        update = partially_symmetric_update(
            rng, size, update_score, update_norm, weights.dtype
        )
        update_scores[step] = symmetry_score(update)
        weights += learning_rate * update
        scores[step + 1] = symmetry_score(weights)

    step_axis = np.arange(steps + 1)
    relative_energy = step_axis * (learning_rate * update_relative_norm) ** 2
    expected = (scores[0] + update_score * relative_energy) / (
        1.0 + relative_energy
    )
    return {
        "steps": step_axis,
        "scores": scores,
        "expected": expected,
        "initial_score": float(scores[0]),
        "final_score": float(scores[-1]),
        "mean_update_score": float(update_scores.mean()),
        "initial_norm": initial_norm,
        "raw_update_norm": update_norm,
    }


def run_final_score_size_control(
    rng: np.random.Generator,
    sizes: np.ndarray,
    trials: int,
    steps: int,
    learning_rate: float,
    update_score: float,
    update_relative_norm: float,
) -> dict[str, np.ndarray]:
    """Simulate final training scores for every size without dense allocation.

    The symmetric and skew-symmetric parts live in orthogonal subspaces of
    dimensions n(n+1)/2 and n(n-1)/2.  Each dense update generated by
    ``partially_symmetric_update`` has an independently uniform direction in
    each subspace.  Tracking the two random-walk radii is therefore exactly
    equivalent to tracking the full matrices for the symmetry score.
    """
    sizes_float = sizes.astype(np.float64)
    symmetric_dimension = sizes * (sizes + 1) // 2
    skew_dimension = sizes * (sizes - 1) // 2
    shape = (trials, len(sizes))

    # Xavier-normal variance is 1/n.  Projection energies are scaled chi-square
    # variables with degrees of freedom equal to the subspace dimensions.
    symmetric_energy = rng.chisquare(
        symmetric_dimension[np.newaxis, :], size=shape
    ) / sizes_float[np.newaxis, :]
    skew_energy = rng.chisquare(
        skew_dimension[np.newaxis, :], size=shape
    ) / sizes_float[np.newaxis, :]
    initial_energy = symmetric_energy + skew_energy

    applied_update_norm = (
        learning_rate * update_relative_norm * np.sqrt(initial_energy)
    )
    symmetric_step = applied_update_norm * math.sqrt((1.0 + update_score) / 2.0)
    skew_step = applied_update_norm * math.sqrt((1.0 - update_score) / 2.0)

    symmetric_radius = np.sqrt(symmetric_energy)
    skew_radius = np.sqrt(skew_energy)
    symmetric_beta_shape = (symmetric_dimension - 1.0) / 2.0
    skew_beta_shape = (skew_dimension - 1.0) / 2.0

    for _ in range(steps):
        # The cosine between a fixed vector and a random unit vector in d
        # dimensions is 2*Beta((d-1)/2, (d-1)/2)-1.
        symmetric_cosine = 2.0 * rng.beta(
            symmetric_beta_shape[np.newaxis, :],
            symmetric_beta_shape[np.newaxis, :],
            size=shape,
        ) - 1.0
        skew_cosine = 2.0 * rng.beta(
            skew_beta_shape[np.newaxis, :],
            skew_beta_shape[np.newaxis, :],
            size=shape,
        ) - 1.0
        symmetric_radius = np.sqrt(
            np.maximum(
                0.0,
                symmetric_radius**2
                + symmetric_step**2
                + 2.0 * symmetric_radius * symmetric_step * symmetric_cosine,
            )
        )
        skew_radius = np.sqrt(
            np.maximum(
                0.0,
                skew_radius**2
                + skew_step**2
                + 2.0 * skew_radius * skew_step * skew_cosine,
            )
        )

    final_symmetric_energy = symmetric_radius**2
    final_skew_energy = skew_radius**2
    final_scores = (final_symmetric_energy - final_skew_energy) / (
        final_symmetric_energy + final_skew_energy
    )
    relative_update_energy = steps * (
        learning_rate * update_relative_norm
    ) ** 2
    expected = (1.0 / sizes_float + update_score * relative_update_energy) / (
        1.0 + relative_update_energy
    )
    return {
        "sizes": sizes,
        "mean": final_scores.mean(axis=0),
        "q05": np.quantile(final_scores, 0.05, axis=0),
        "q95": np.quantile(final_scores, 0.95, axis=0),
        "expected": expected,
    }


def _zoom_limits(*series: np.ndarray, padding_fraction: float = 0.15) -> tuple[float, float]:
    values = np.concatenate([np.asarray(item).ravel() for item in series])
    low, high = float(values.min()), float(values.max())
    span = max(high - low, 0.02)
    padding = padding_fraction * span
    return max(-1.0, low - padding), min(1.0, high + padding)


def plot_size_control(
    results: dict[str, np.ndarray],
    dense_validation: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    sizes = results["sizes"]
    mean = results["mean"]
    q05 = results["q05"]
    q95 = results["q95"]
    theory = results["theory"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
    for axis in axes:
        axis.axhline(0.0, color="#64748b", linewidth=0.9, zorder=0)
        axis.fill_between(
            sizes, q05, q95, color="#38bdf8", alpha=0.20, label="5-95% interval"
        )
        axis.plot(sizes, mean, color="#0369a1", linewidth=1.8, label="Monte Carlo mean")
        axis.plot(
            sizes,
            theory,
            color="#e11d48",
            linewidth=1.5,
            linestyle="--",
            label=r"Exact mean $1/n$",
        )
        axis.scatter(
            dense_validation["sizes"],
            dense_validation["mean"],
            s=25,
            color="#0f172a",
            marker="o",
            zorder=4,
            label="Literal dense-matrix check",
        )
        axis.set_xlabel("Square matrix size, n")
        axis.grid(alpha=0.22)

    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_ylabel("Symmetry score")
    axes[0].set_title("Required full score range")
    axes[1].set_ylim(*_zoom_limits(q05, q95, theory))
    axes[1].set_title("Zoom near zero")
    axes[1].legend(frameon=False, loc="best")
    fig.suptitle("Symmetry score of Xavier-normal random square matrices", fontsize=14)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_training_control(
    results: dict[str, np.ndarray | float],
    update_score: float,
    learning_rate: float,
    output_path: Path,
) -> None:
    steps = np.asarray(results["steps"])
    scores = np.asarray(results["scores"])
    expected = np.asarray(results["expected"])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
    for axis in axes:
        axis.axhline(0.0, color="#64748b", linewidth=0.9, zorder=0)
        axis.plot(steps, scores, color="#0369a1", linewidth=1.6, label="Simulation")
        axis.plot(
            steps,
            expected,
            color="#e11d48",
            linewidth=1.5,
            linestyle="--",
            label="Random-walk expectation",
        )
        axis.set_xlabel("Weight-update step")
        axis.grid(alpha=0.22)

    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_ylabel("Symmetry score of current weight matrix")
    axes[0].set_title("Required full score range")
    axes[1].set_ylim(*_zoom_limits(scores, expected))
    axes[1].set_title("Zoom on training trajectory")
    axes[1].legend(frameon=False, loc="best")
    fig.suptitle(
        f"Accumulation of partially symmetric updates "
        f"(update score={update_score:.2f}, learning rate={learning_rate:g})",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_final_score_size_control(
    results: dict[str, np.ndarray],
    dense_size: int,
    dense_final_score: float,
    steps: int,
    update_score: float,
    learning_rate: float,
    output_path: Path,
) -> None:
    sizes = results["sizes"]
    mean = results["mean"]
    q05 = results["q05"]
    q95 = results["q95"]
    expected = results["expected"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
    for axis in axes:
        axis.axhline(0.0, color="#64748b", linewidth=0.9, zorder=0)
        axis.fill_between(
            sizes, q05, q95, color="#38bdf8", alpha=0.20, label="5-95% interval"
        )
        axis.plot(
            sizes,
            mean,
            color="#0369a1",
            linewidth=1.8,
            label="Random-walk simulation mean",
        )
        axis.plot(
            sizes,
            expected,
            color="#e11d48",
            linewidth=1.5,
            linestyle="--",
            label="Analytical expectation",
        )
        axis.scatter(
            [dense_size],
            [dense_final_score],
            s=42,
            color="#0f172a",
            marker="o",
            zorder=4,
            label=f"Literal dense run (n={dense_size})",
        )
        axis.set_xlabel("Square matrix size, n")
        axis.grid(alpha=0.22)

    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_ylabel(f"Symmetry score after {steps} updates")
    axes[0].set_title("Required full score range")
    axes[1].set_ylim(*_zoom_limits(q05, q95, expected, np.array([dense_final_score])))
    axes[1].set_title("Zoom on final scores")
    axes[1].legend(frameon=False, loc="best")
    fig.suptitle(
        f"Final symmetry after {steps} partially symmetric updates "
        f"(update score={update_score:.2f}, learning rate={learning_rate:g})",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_size_csv(results: dict[str, np.ndarray], output_path: Path) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["matrix_size", "mean_score", "q05", "q95", "exact_mean_1_over_n"])
        for row in zip(
            results["sizes"],
            results["mean"],
            results["q05"],
            results["q95"],
            results["theory"],
        ):
            writer.writerow(row)


def write_dense_validation_csv(
    results: dict[str, np.ndarray], output_path: Path
) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["matrix_size", "mean_dense_score", "number_of_matrices"])
        writer.writerows(zip(results["sizes"], results["mean"], results["trials"]))


def write_training_csv(
    results: dict[str, np.ndarray | float], output_path: Path
) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "symmetry_score", "random_walk_expectation"])
        writer.writerows(
            zip(results["steps"], results["scores"], results["expected"])
        )


def write_final_score_size_csv(
    results: dict[str, np.ndarray], output_path: Path
) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "matrix_size",
                "mean_final_score",
                "q05",
                "q95",
                "analytical_expectation",
            ]
        )
        writer.writerows(
            zip(
                results["sizes"],
                results["mean"],
                results["q05"],
                results["q95"],
                results["expected"],
            )
        )


def run_self_checks() -> None:
    identity = np.eye(8)
    assert np.isclose(symmetry_score(identity), 1.0)
    random_matrix = np.arange(64, dtype=np.float64).reshape(8, 8)
    skew = random_matrix - random_matrix.T
    assert np.isclose(symmetry_score(skew), -1.0)

    rng = np.random.default_rng(123)
    matrix = rng.normal(size=(12, 12))
    symmetric = 0.5 * (matrix + matrix.T)
    antisymmetric = 0.5 * (matrix - matrix.T)
    explicit = (
        np.sum(symmetric**2) - np.sum(antisymmetric**2)
    ) / np.sum(matrix**2)
    assert np.isclose(symmetry_score(matrix), explicit)

    update = partially_symmetric_update(rng, 32, 0.3, 1.0)
    assert np.isclose(symmetry_score(update), 0.3, atol=2e-6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--size-min", type=int, default=32)
    parser.add_argument("--size-max", type=int, default=4992)
    parser.add_argument("--size-step", type=int, default=8)
    parser.add_argument("--size-trials", type=int, default=512)
    parser.add_argument("--final-size-trials", type=int, default=64)
    parser.add_argument("--matrix-size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--update-score", type=float, default=0.30)
    parser.add_argument("--update-relative-norm", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.size_min <= 1 or args.size_max < args.size_min:
        raise ValueError("Invalid size range.")
    if args.size_step <= 0 or args.size_step % 8 != 0:
        raise ValueError("size-step must be a positive multiple of 8.")
    if args.size_min % 8 != 0 or args.size_max % 8 != 0:
        raise ValueError("size-min and size-max must be multiples of 8.")
    if args.steps <= 0 or args.size_trials <= 0 or args.final_size_trials <= 0:
        raise ValueError("steps and trial counts must be positive.")

    run_self_checks()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    size_rng, dense_rng, training_rng, final_size_rng = [
        np.random.default_rng(seed) for seed in np.random.SeedSequence(args.seed).spawn(4)
    ]

    sizes = np.arange(
        args.size_min, args.size_max + args.size_step, args.size_step, dtype=np.int64
    )
    sizes = sizes[sizes <= args.size_max]
    size_results = run_size_control(size_rng, sizes, args.size_trials)
    representative_sizes = np.array(
        sorted(
            {
                size
                for size in [32, 64, 128, 256, 512, 1024, 2048, 4096, args.size_max]
                if args.size_min <= size <= args.size_max and size % 8 == 0
            }
        ),
        dtype=np.int64,
    )
    dense_validation = run_dense_validation(dense_rng, representative_sizes)
    training_results = run_training_control(
        training_rng,
        args.matrix_size,
        args.steps,
        args.learning_rate,
        args.update_score,
        args.update_relative_norm,
    )
    final_size_results = run_final_score_size_control(
        final_size_rng,
        sizes,
        args.final_size_trials,
        args.steps,
        args.learning_rate,
        args.update_score,
        args.update_relative_norm,
    )

    plot_size_control(
        size_results,
        dense_validation,
        args.output_dir / "symmetry_vs_matrix_size.png",
    )
    plot_training_control(
        training_results,
        args.update_score,
        args.learning_rate,
        args.output_dir / "symmetry_during_updates.png",
    )
    plot_final_score_size_control(
        final_size_results,
        args.matrix_size,
        float(training_results["final_score"]),
        args.steps,
        args.update_score,
        args.learning_rate,
        args.output_dir / "final_symmetry_vs_matrix_size.png",
    )
    write_size_csv(size_results, args.output_dir / "symmetry_vs_matrix_size.csv")
    write_dense_validation_csv(
        dense_validation, args.output_dir / "dense_matrix_validation.csv"
    )
    write_training_csv(training_results, args.output_dir / "symmetry_during_updates.csv")
    write_final_score_size_csv(
        final_size_results,
        args.output_dir / "final_symmetry_vs_matrix_size.csv",
    )

    print(f"Initial matrix score: {training_results['initial_score']:.8f}")
    print(f"Mean update score:   {training_results['mean_update_score']:.8f}")
    print(f"Final matrix score:  {training_results['final_score']:.8f}")
    print(f"Outputs written to:  {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
