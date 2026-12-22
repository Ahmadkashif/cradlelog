"""Every deliberate mistake, in one table. Each is one --inject flag.

What it is: the names, what each one does, and which commands accept it.
Why it exists: none of these bugs raises an error. You learn to spot them by
switching them on and watching which number moves.
Deck slide: "Break it on purpose".
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.resample import resample_to
from p07_wakeword import RATE_HZ, WINDOW_SAMPLES
from p07_wakeword.detector import DetectorConfig
from p07_wakeword.frontend import fit_window

MICROPHONE_RATE_HZ = 48_000
FAULTS = {
    "none": "everything as built",
    "skew-scale": "serving uses HTK mel bands, training used Slaney",
    "skew-norm": "serving forgets the training mean and spread",
    "wrong-rate": "48 kHz microphone audio read as 16 kHz",
    "no-refractory": "the detector never goes deaf after a trigger",
    "no-smoothing": "one high score is enough to trigger",
    "bad-calibration": "int8 ranges measured on silence only",
}
FEATURE_FAULTS = ("none", "skew-scale", "skew-norm")
EVAL_FAULTS = (*FEATURE_FAULTS, "wrong-rate")
WAKE_FAULTS = (*FEATURE_FAULTS, "no-refractory", "no-smoothing")
EXPORT_FAULTS = ("none", "bad-calibration")


def read_at_wrong_rate(x: np.ndarray) -> np.ndarray:
    """What a 16 kHz model hears if 48 kHz samples arrive unconverted: a third of the word, three times slower."""
    return fit_window(resample_to(x, RATE_HZ, MICROPHONE_RATE_HZ)[:WINDOW_SAMPLES])


def broken_detector(config: DetectorConfig, fault: str) -> DetectorConfig:
    smooth = 1 if fault == "no-smoothing" else config.smooth
    refractory = 0 if fault == "no-refractory" else config.refractory_ms
    return DetectorConfig(config.threshold, smooth, refractory, config.stride_ms)


def feature_fault(fault: str) -> str:
    return fault if fault in FEATURE_FAULTS else "none"
