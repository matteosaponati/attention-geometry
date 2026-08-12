#!/usr/bin/env python3
"""Render concrete sequence-construction diagrams for the two datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


BLACK = "#000000"
WHITE = "#FFFFFF"


def _canvas(height: float) -> tuple[plt.Figure, plt.Axes]:
    figure, axis = plt.subplots(figsize=(13.2, height), dpi=200)
    figure.patch.set_alpha(0.0)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")
    return figure, axis


def _token_row(
    axis: plt.Axes,
    y: float,
    values: Sequence[int],
    *,
    label: str,
    start_x: float = 0.285,
    end_x: float = 0.955,
    height: float = 0.085,
    dashed: bool = False,
    divider_after: int | None = None,
) -> tuple[list[float], float]:
    count = len(values)
    gap = 0.006
    divider_gap = 0.026 if divider_after is not None else 0.0
    width = (end_x - start_x - gap * (count - 1) - divider_gap) / count
    centers: list[float] = []
    x = start_x
    for index, value in enumerate(values):
        if divider_after is not None and index == divider_after:
            x += divider_gap
        axis.add_patch(
            Rectangle(
                (x, y - height / 2),
                width,
                height,
                facecolor=WHITE,
                edgecolor=BLACK,
                linewidth=1.8,
                linestyle=(0, (4, 3)) if dashed else "solid",
            )
        )
        axis.text(
            x + width / 2,
            y,
            str(value),
            ha="center",
            va="center",
            color=BLACK,
            fontsize=15 if count <= 8 else 12,
        )
        centers.append(x + width / 2)
        x += width + gap
    axis.text(
        start_x - 0.025,
        y,
        label,
        ha="right",
        va="center",
        color=BLACK,
        fontsize=15,
    )
    if divider_after is not None:
        split_x = (centers[divider_after - 1] + centers[divider_after]) / 2
        axis.plot(
            [split_x, split_x],
            [y - height * 0.72, y + height * 0.72],
            color=BLACK,
            linewidth=2.2,
        )
    return centers, width


def _down_arrow(axis: plt.Axes, y_top: float, y_bottom: float, label: str) -> None:
    axis.add_patch(
        FancyArrowPatch(
            (0.52, y_top),
            (0.52, y_bottom),
            arrowstyle="-|>",
            mutation_scale=18,
            color=BLACK,
            linewidth=1.8,
        )
    )
    axis.text(
        0.54,
        (y_top + y_bottom) / 2,
        label,
        ha="left",
        va="center",
        color=BLACK,
        fontsize=13,
    )


def _half_labels(
    axis: plt.Axes,
    centers: Sequence[float],
    y: float,
) -> None:
    axis.text(
        sum(centers[:8]) / 8,
        y,
        "SAMPLED SOURCE HALF",
        ha="center",
        va="center",
        color=BLACK,
        fontsize=11,
    )
    axis.text(
        sum(centers[8:]) / 8,
        y,
        "REVERSED TARGET HALF",
        ha="center",
        va="center",
        color=BLACK,
        fontsize=11,
    )


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path,
        dpi=200,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(figure)


def reciprocal_sequence_example(path: Path) -> None:
    """Show a full 8+8 example using the experiment's fixed involution."""
    sources = [187, 57, 140, 23, 166, 162, 98, 57]
    mapped = [234, 252, 137, 162, 196, 23, 155, 252]
    sequence = sources + list(reversed(mapped))

    figure, axis = _canvas(6.8)
    axis.text(
        0.5,
        0.94,
        "RECIPROCAL DIRECTED TWO-CYCLE",
        ha="center",
        va="center",
        color=BLACK,
        fontsize=21,
    )
    _token_row(axis, 0.78, sources, label="sample  a")
    _down_arrow(axis, 0.715, 0.635, "apply the fixed pairing P token by token")
    _token_row(axis, 0.56, mapped, label="P(a)")
    _down_arrow(axis, 0.495, 0.405, "reverse P(a), then append it to a")
    centers, _ = _token_row(
        axis,
        0.30,
        sequence,
        label="stored sequence",
        start_x=0.105,
        end_x=0.955,
        divider_after=8,
    )
    _half_labels(axis, centers, 0.205)
    axis.text(
        0.5,
        0.095,
        "Example pair:  P(23) = 162  and  P(162) = 23    ·    P(P(x)) = x",
        ha="center",
        va="center",
        color=BLACK,
        fontsize=13,
    )
    _save(figure, path)


def irreversible_sequence_example(path: Path) -> None:
    """Show a full 8+8 example and the one-bit information bottleneck."""
    sources = [187, 57, 140, 23, 166, 162, 98, 57]
    retained = [value // 2 for value in sources]
    discarded = [value % 2 for value in sources]
    targets = [
        retained[index] + 128 * (retained[(index + 1) % 8] % 2)
        for index in range(8)
    ]
    sequence = sources + list(reversed(targets))

    figure, axis = _canvas(8.4)
    axis.text(
        0.5,
        0.955,
        "IRREVERSIBLE LEFT-TO-RIGHT WITH INFORMATION LOSS",
        ha="center",
        va="center",
        color=BLACK,
        fontsize=21,
    )
    _token_row(axis, 0.835, sources, label="sample  a")
    axis.text(
        0.62,
        0.755,
        "split each token:  aᵢ = 2rᵢ + bᵢ",
        ha="center",
        va="center",
        color=BLACK,
        fontsize=13,
    )
    _token_row(axis, 0.665, retained, label="retain  r = ⌊a / 2⌋")
    _token_row(
        axis,
        0.555,
        discarded,
        label="discard  b = a mod 2",
        dashed=True,
    )
    axis.text(
        0.975,
        0.555,
        "not used",
        ha="left",
        va="center",
        color=BLACK,
        fontsize=12,
    )
    _down_arrow(
        axis,
        0.49,
        0.42,
        "cᵢ = rᵢ + 128(rᵢ₊₁ mod 2), with cyclic next index",
    )
    _token_row(axis, 0.355, targets, label="targets  c")
    _down_arrow(axis, 0.295, 0.245, "reverse c, then append it to a")
    centers, _ = _token_row(
        axis,
        0.175,
        sequence,
        label="stored sequence",
        start_x=0.105,
        end_x=0.955,
        divider_after=8,
    )
    _half_labels(axis, centers, 0.105)
    axis.text(
        0.5,
        0.035,
        "The discarded bᵢ bit cannot be recovered from the target half.",
        ha="center",
        va="center",
        color=BLACK,
        fontsize=13,
    )
    _save(figure, path)


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "assets"
    reciprocal_sequence_example(
        output_dir / "dataset_reciprocal_sequence_structure.png"
    )
    irreversible_sequence_example(
        output_dir / "dataset_irreversible_sequence_structure.png"
    )
    print(f"Dataset sequence diagrams written to {output_dir}")


if __name__ == "__main__":
    main()
