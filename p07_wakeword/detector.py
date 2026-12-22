"""Turn a stream of one-second scores into single, clean triggers.

What it is: every 100 ms the last second of sound gets a score from 0 to 1.
Three scores are averaged (smoothing), compared with a threshold, and after a
trigger the detector ignores everything for one second (refractory period).

Why it exists: the network answers "does this second contain the word?". A
spoken word fills many overlapping seconds, so without this file one "marvin"
would log ten feeds.
Deck slide: "From scores to one trigger".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from p07_wakeword import RATE_HZ, WINDOW_SAMPLES

STRIDE_MS = 100
SMOOTH = 3
REFRACTORY_MS = 1_000


@dataclass(frozen=True)
class DetectorConfig:
    threshold: float = 0.5
    smooth: int = SMOOTH
    refractory_ms: int = REFRACTORY_MS
    stride_ms: int = STRIDE_MS

    @property
    def stride_samples(self) -> int:
        return RATE_HZ * self.stride_ms // 1000

    @property
    def refractory_steps(self) -> int:
        return self.refractory_ms // self.stride_ms


class RingBuffer:
    """The last second of sound, in a fixed block of memory that is overwritten in a circle."""

    def __init__(self, size: int = WINDOW_SAMPLES):
        self.memory, self.size, self.write_at, self.total = np.zeros(size, np.float32), size, 0, 0

    def push(self, x: np.ndarray) -> None:
        self.total += len(x)
        x = x[-self.size:]
        first = min(len(x), self.size - self.write_at)
        self.memory[self.write_at:self.write_at + first] = x[:first]
        self.memory[:len(x) - first] = x[first:]
        self.write_at = (self.write_at + len(x)) % self.size

    def last_second(self) -> np.ndarray:
        """Oldest sample first."""
        return np.concatenate([self.memory[self.write_at:], self.memory[:self.write_at]])


# [S15] average the last few scores
def smooth_scores(scores: np.ndarray, width: int) -> np.ndarray:
    """Mean of the current score and the width - 1 before it (fewer at the start)."""
    if width <= 1:
        return np.asarray(scores, dtype=np.float64)
    total = np.concatenate([np.zeros(1), np.cumsum(scores, dtype=np.float64)])
    end = np.arange(1, len(total))
    start = np.maximum(end - width, 0)
    return (total[end] - total[start]) / (end - start)


# [S15] over the threshold, then deaf for a moment
def find_triggers(smoothed: np.ndarray, threshold: float, refractory_steps: int) -> np.ndarray:
    """Step numbers that fire. A step fires if it is over the threshold and not in a refractory period."""
    fired, free_from = [], 0
    for step in np.flatnonzero(smoothed >= threshold):
        if step >= free_from:
            fired.append(step)
            free_from = step + max(refractory_steps, 1)
    return np.array(fired, dtype=int)


class StreamingDetector:
    """The live version: push microphone blocks of any size, get trigger times in seconds."""

    def __init__(self, score_window: Callable[[np.ndarray], float], config: DetectorConfig):
        self.score_window, self.config, self.buffer = score_window, config, RingBuffer()
        self.pending, self.recent, self.free_from, self.step = np.zeros(0, np.float32), [], 0, 0
        self.scores: list[float] = []

    def push(self, block: np.ndarray) -> list[float]:
        self.pending = np.concatenate([self.pending, np.asarray(block, np.float32)])
        fired, stride = [], self.config.stride_samples
        while len(self.pending) >= stride:
            self.buffer.push(self.pending[:stride])
            self.pending = self.pending[stride:]
            if self.buffer.total >= WINDOW_SAMPLES and self._advance():
                fired.append(self.buffer.total / RATE_HZ)
        return fired

    def _advance(self) -> bool:
        self.recent = (self.recent + [self.score_window(self.buffer.last_second())])[-max(self.config.smooth, 1):]
        value, step = float(np.mean(self.recent)), self.step
        self.scores.append(value)
        self.step += 1
        if value < self.config.threshold or step < self.free_from:
            return False
        self.free_from = step + max(self.config.refractory_steps, 1)
        return True


def step_time_s(step: np.ndarray | int, config: DetectorConfig) -> np.ndarray | float:
    """When the window of this step ends, in seconds from the start of the stream."""
    return (WINDOW_SAMPLES + np.asarray(step) * config.stride_samples) / RATE_HZ
