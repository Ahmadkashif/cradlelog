"""False accepts per hour, miss rate, and the rule that picks the threshold.

What it is: a false accept is a trigger where nobody said the word. A miss is a
"marvin" with no trigger within a second of its end. Lower the threshold and
misses fall while false accepts rise. The DET curve draws that trade.

Why it exists: these two numbers decide whether a teacher keeps the device on.
The rule is fixed in PLAN.md before any result: on the development nursery
streams, take the lowest threshold with at most one false accept per hour.
Deck slides: "Pick the threshold", "DET curve", "What an hour can prove".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from p07_wakeword import WINDOW_SAMPLES, RATE_HZ
from p07_wakeword.detector import DetectorConfig, find_triggers, smooth_scores, step_time_s
from p07_wakeword.runtime import WAKE_MODEL, score_stream
from p07_wakeword.streams import Stream

HIT_MARGIN_S = 1.0
MAX_FALSE_PER_HOUR = 1.0
CLIP_S = WINDOW_SAMPLES / RATE_HZ
# thresholds evenly spaced in log-odds, because good scores crowd near 0 and 1
THRESHOLD_GRID = 1 / (1 + np.exp(-np.linspace(-6, 12, 181)))


# [S19] how sure is a count? exact Poisson limits
def poisson_interval(count: int, hours: float, level: float = 0.95) -> tuple[float, float]:
    """95% interval for a rate per hour. Zero events in one hour gives 0 to 3.7."""
    tail = (1 - level) / 2
    low = chi2.ppf(tail, 2 * count) / 2 if count else 0.0
    return float(low / hours), float(chi2.ppf(1 - tail, 2 * count + 2) / 2 / hours)


@dataclass
class Outcome:
    hits: int
    misses: int
    false_accepts: int
    delays_s: list[float]             # trigger time minus the start of the word's clip
    false_times_s: list[float]
    missed: list[str]


def judge(trigger_times_s: np.ndarray, words: list[tuple[float, str]]) -> Outcome:
    """Match triggers to wake words. A second trigger on the same word counts as a false accept."""
    free = sorted(float(t) for t in trigger_times_s)
    delays, missed = [], []
    for start, name in words:
        match = next((t for t in free if start < t <= start + CLIP_S + HIT_MARGIN_S), None)
        if match is None:
            missed.append(name)
        else:
            free.remove(match)
            delays.append(match - start)
    return Outcome(len(delays), len(missed), len(free), delays, free, missed)


def triggers_at(scores: np.ndarray, config: DetectorConfig) -> np.ndarray:
    steps = find_triggers(smooth_scores(scores, config.smooth), config.threshold, config.refractory_steps)
    return step_time_s(steps, config)


def stream_scores(stream: Stream, config: DetectorConfig, model: str = WAKE_MODEL,
                  engine: str = "onnx", fault: str = "none") -> np.ndarray:
    return score_stream(model, stream.x, config.stride_samples, engine, fault)


def false_accept_counts(scores: np.ndarray, config: DetectorConfig, thresholds=THRESHOLD_GRID) -> np.ndarray:
    smoothed = smooth_scores(scores, config.smooth)
    return np.array([len(find_triggers(smoothed, t, config.refractory_steps)) for t in thresholds])


def miss_rates(scores: np.ndarray, words: list, config: DetectorConfig, thresholds=THRESHOLD_GRID) -> np.ndarray:
    smoothed = smooth_scores(scores, config.smooth)
    return np.array([judge(step_time_s(find_triggers(smoothed, t, config.refractory_steps), config), words).misses
                     for t in thresholds]) / len(words)


# [S16] the lowest threshold that keeps the promise
def choose_threshold(counts: np.ndarray, hours: float, limit: float = MAX_FALSE_PER_HOUR,
                     thresholds=THRESHOLD_GRID) -> tuple[float, bool]:
    """Lowest threshold that keeps the limit there and at every higher one. False if none does."""
    fine = counts / hours <= limit
    if not fine[-1]:
        return float(thresholds[-1]), False
    broken = np.flatnonzero(~fine)
    return float(thresholds[broken[-1] + 1 if len(broken) else 0]), True
