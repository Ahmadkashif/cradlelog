"""Every figure in the report and the deck, on P1's plot style.

What it is: one function per figure. Each takes finished numbers and returns
the saved file's path, so nothing is computed inside a plot. No figure shows a
picture of an ESC-50 clip: its licence is non-commercial.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.plots import SERIES_COLORS, SPECTRO_CMAP, setup_style
from p07_wakeword import COMMAND_LABELS, OUTPUT_DIR

BLUE, ORANGE, GREEN, PURPLE = SERIES_COLORS


def figure(cols: int = 1, size: tuple[float, float] = (10.0, 3.6)):
    import matplotlib.pyplot as plt

    setup_style()
    fig, axes = plt.subplots(1, cols, figsize=size, squeeze=False)
    return fig, axes[0]


def save(fig, name: str) -> Path:
    import matplotlib.pyplot as plt

    path = OUTPUT_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def confusion(matrix: np.ndarray, title: str, name: str) -> Path:
    fig, (ax,) = figure(1, (7.2, 6.4))
    ax.imshow(matrix / matrix.sum(1, keepdims=True), cmap=SPECTRO_CMAP, vmin=0, vmax=1)
    labels = [label.strip("_") for label in COMMAND_LABELS]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for row, column in zip(*np.nonzero(matrix)):
        share = matrix[row, column] / matrix[row].sum()
        ax.text(column, row, matrix[row, column], ha="center", va="center", fontsize=8,
                color="white" if share > 0.5 else "#0b1f45")
    ax.set(xlabel="predicted", ylabel="truth")
    ax.set_title(title, loc="left")
    ax.grid(False)
    return save(fig, name)


def histories(runs: dict[str, list[dict]], name: str = "ablation_curves") -> Path:
    fig, (left, right) = figure(2, (11, 3.8))
    for color, (label, history) in zip(SERIES_COLORS, runs.items()):
        epochs = [h["epoch"] for h in history]
        left.plot(epochs, [h["loss"] for h in history], color=color, marker=".", label=label)
        right.plot(epochs, [100 * h["val"] for h in history], color=color, marker=".", label=label)
    left.set(xlabel="epoch", ylabel="training loss")
    right.set(xlabel="epoch", ylabel="validation top-1 (%)")
    right.legend()
    return save(fig, name)


def det_curves(false_per_hour: dict[str, np.ndarray], misses: dict[str, np.ndarray], thresholds: np.ndarray,
               chosen: float, name: str = "wake_det") -> Path:
    """Left: misses against false accepts per hour. Right: both against the threshold."""
    fig, (left, right) = figure(2, (11.5, 4.2))
    noise = list(misses)[-2] if len(misses) > 1 else list(misses)[0]
    at = int(np.argmin(np.abs(thresholds - chosen)))
    for color, (stream, rate) in zip(SERIES_COLORS, false_per_hour.items()):
        left.plot(np.maximum(rate, 0.1), 100 * misses[noise], color=color, label=stream)
        left.plot(max(rate[at], 0.1), 100 * misses[noise][at], "o", color=color)
        right.plot(range(len(thresholds)), np.maximum(rate, 0.1), color=color, label=stream)
    left.set(xscale="log", xlabel="false accepts per hour (0 drawn at 0.1)", ylabel=f"missed 'marvin' (%), {noise}")
    ticks = [int(np.argmin(np.abs(thresholds - t))) for t in (0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999)]
    right.set_xticks(ticks, ["0.01", "0.1", "0.5", "0.9", "0.99", "0.999", "0.9999"])
    right.axvline(at, color="#0b1f45", linestyle="--", linewidth=1)
    right.set(yscale="log", xlabel="threshold (dashed: chosen)", ylabel="false accepts per hour")
    left.legend()
    return save(fig, name)


def timeline(times_s: np.ndarray, scores: dict[str, np.ndarray], threshold: float, marks: list[tuple[float, float]],
             triggers: list[float], title: str, name: str) -> Path:
    fig, (ax,) = figure(1, (10.5, 3.2))
    for start, end in marks:
        ax.axvspan(start, end, color=GREEN, alpha=0.15, linewidth=0)
    for color, (label, values) in zip((BLUE, ORANGE), scores.items()):
        ax.plot(times_s, values, color=color, label=label, linewidth=1.4)
    ax.axhline(threshold, color="#0b1f45", linestyle="--", linewidth=1)
    ax.plot(triggers, [1.04] * len(triggers), "v", color="#b3261e", label="trigger")
    ax.set(xlabel="time (s)", ylabel="wake score", ylim=(-0.03, 1.1))
    ax.set_title(title, loc="left")
    ax.legend(loc="center right")
    return save(fig, name)
