"""One second of sound to the picture the network reads. Every caller uses this file.

What it is: P2's log-mel (40 bands, 25 ms window, 20 ms hop, float32), then
"subtract the training mean, divide by the training spread" for each band.

Why it exists: if training and serving build this picture in two places, they
drift apart, and the model gets worse with no error message. That bug is called
train/serve skew. So there is one function, and a test that the three callers
(training cache, web service, microphone loop) produce identical numbers.
Deck slides: "One path", "Skew".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p02_features.logmel import log_mel
from p07_wakeword import HOP, N_BANDS, N_FFT, RATE_HZ, WINDOW_SAMPLES

MIN_SPREAD_DB = 1e-3


def fit_window(x: np.ndarray) -> np.ndarray:
    """Exactly 1 s: cut longer clips, add zeros after shorter ones."""
    x = np.asarray(x, dtype=np.float32)[:WINDOW_SAMPLES]
    return np.pad(x, (0, WINDOW_SAMPLES - len(x)))


# [S5] the only feature function in the project
def features_db(window: np.ndarray, fault: str = "none") -> np.ndarray:
    """1 s of 16 kHz sound -> 40 bands x 51 frames of log-mel, in dB."""
    return log_mel(window, RATE_HZ, N_FFT, HOP, N_BANDS, dtype="float32",
                   fault="wrong-scale" if fault == "skew-scale" else "none").astype(np.float32)


@dataclass
class Normalizer:
    """Per-band mean and spread, measured on training clips only."""
    mean: np.ndarray
    std: np.ndarray

    def __call__(self, db: np.ndarray, fault: str = "none") -> np.ndarray:
        if fault == "skew-norm":               # the server forgot this step
            return db
        return ((db - self.mean[:, None]) / self.std[:, None]).astype(np.float32)

    @classmethod
    def fit(cls, db_batch: np.ndarray) -> "Normalizer":
        """db_batch: clips x bands x frames."""
        x = db_batch.astype(np.float64)
        return cls(x.mean(axis=(0, 2)).astype(np.float32),
                   np.maximum(x.std(axis=(0, 2)), MIN_SPREAD_DB).astype(np.float32))

    def to_json(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_json(cls, data: dict) -> "Normalizer":
        return cls(np.array(data["mean"], np.float32), np.array(data["std"], np.float32))


def model_input(x: np.ndarray, normalizer: Normalizer, fault: str = "none") -> np.ndarray:
    """Any clip -> the exact array a network reads, 1 x 40 x 51."""
    return normalizer(features_db(fit_window(x), fault), fault)[None]
