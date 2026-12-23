"""Make one recording sound like many: shift it, add noise, hide parts of the picture.

What it is: three changes used only in training.
  - shift: move the word up to 100 ms earlier or later.
  - noise: mix in background sound at a random signal-to-noise ratio.
  - SpecAugment: blank out random strips of time and of frequency.

Why it exists: in a room nobody says the word centred in the window, in
silence. The ablation measures what each step buys.
Deck slide: "Augmentation".
"""
from __future__ import annotations

import numpy as np
import torch

from p07_wakeword.data import random_noise

AUGMENTS = ("none", "shift-noise", "all")
MAX_SHIFT_SAMPLES = 1_600            # 100 ms at 16 kHz
NOISE_PROBABILITY = 0.8
SNR_RANGE_DB = (0.0, 25.0)
QUIET_RMS = 1e-4
N_MASKS, MAX_TIME_MASK, MAX_BAND_MASK = 2, 10, 6     # frames of 20 ms; mel bands


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def shift(x: np.ndarray, samples: int) -> np.ndarray:
    """Positive = later. The gap is filled with zeros."""
    out = np.zeros_like(x)
    if samples >= 0:
        out[samples:] = x[:len(x) - samples]
    else:
        out[:samples] = x[-samples:]
    return out


# [S10] noise at a chosen SNR: scale the noise, never the word
def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    gain = max(rms(speech), QUIET_RMS) / max(rms(noise), 1e-9) * 10 ** (-snr_db / 20)
    return np.clip(speech + gain * noise, -1.0, 1.0).astype(np.float32)


def shift_and_noise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = shift(x, int(rng.integers(-MAX_SHIFT_SAMPLES, MAX_SHIFT_SAMPLES + 1)))
    if rng.random() < NOISE_PROBABILITY:
        x = mix_at_snr(x, random_noise(rng), rng.uniform(*SNR_RANGE_DB))
    return x


# [S10] SpecAugment: blank strips. 0 is the training average after normalizing
def spec_augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """batch: clips x 1 x bands x frames. Returns a masked copy; every clip gets its own strips."""
    n, _, bands, frames = batch.shape
    keep = torch.ones(n, 1, bands, frames, dtype=torch.bool)
    for size, widest, shape in ((bands, MAX_BAND_MASK, (n, 1, bands, 1)), (frames, MAX_TIME_MASK, (n, 1, 1, frames))):
        position = torch.arange(size)[None]
        for _ in range(N_MASKS):
            width = torch.randint(0, widest + 1, (n, 1), generator=generator)
            start = (torch.rand(n, 1, generator=generator) * (size - width + 1)).long()
            keep &= ~((position >= start) & (position < start + width)).view(shape)
    return batch * keep
