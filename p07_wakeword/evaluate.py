"""Score the 12-class model on the official test set, class by class.

What it is: top-1 accuracy with a 95% interval, precision, recall and F1 per
class, the confusion matrix, and the errors the model was most sure about.

Why it exists: one accuracy number hides which words fail. "go" heard as "no"
matters if "go" logs a feed. The test set is read once, at the end.
Deck slides: "Confusion matrix", "Listen to the errors".
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from p01_phoneline.io import read_wav
from p07_wakeword import COMMAND_LABELS, SEED, SILENCE, WINDOW_SAMPLES
from p07_wakeword.augment import mix_at_snr
from p07_wakeword.cache import VAL_SEED
from p07_wakeword.data import command_items, nursery_clips, official_test, read_speech
from p07_wakeword.faults import feature_fault, read_at_wrong_rate
from p07_wakeword.frontend import features_db, fit_window
from p07_wakeword.runtime import Scorer, softmax

CRYING_SNR_DB = 5.0


@lru_cache(maxsize=4)
def test_pictures(fault: str = "none") -> np.ndarray:
    """Log-mel in dB of all 4,890 clips."""
    pictures = []
    for file in official_test()[0]:
        x = fit_window(read_wav(file)[0])
        x = read_at_wrong_rate(x) if fault == "wrong-rate" else x
        pictures.append(features_db(x, feature_fault(fault)))
    return np.stack(pictures)


# [S11] the same clips with a crying baby 5 dB below the word
@lru_cache(maxsize=4)
def crying_set(split: str, snr_db: float = CRYING_SNR_DB) -> tuple[np.ndarray, np.ndarray]:
    """Pictures and labels of the ten commands and unknown words over nursery sound.

    "val" uses validation clips and ESC-50 folds 1-2, so it may be used to choose
    a model. "test" uses the published test clips and folds 3-5.
    """
    if split == "val":
        names, labels = command_items("val", VAL_SEED)
        clips = [(read_speech(n), c) for n, c in zip(names, labels) if n]
    else:
        clips = [(read_wav(f)[0], c) for f, c in zip(*official_test()) if c != COMMAND_LABELS.index(SILENCE)]
    babies, rng = [c for c in nursery_clips("dev" if split == "val" else "test") if len(c) >= WINDOW_SAMPLES], np.random.default_rng(SEED)
    pictures = []
    for x, _ in clips:
        baby = babies[rng.integers(len(babies))]
        start = rng.integers(len(baby) - WINDOW_SAMPLES + 1)
        pictures.append(features_db(mix_at_snr(fit_window(x), baby[start:start + WINDOW_SAMPLES], snr_db)))
    return np.stack(pictures), np.array([c for _, c in clips])


def top1(scorer: Scorer, pictures: np.ndarray, labels: np.ndarray) -> float:
    return float((scorer.from_db(pictures).argmax(1) == labels).mean())


def test_probabilities(scorer: Scorer, fault: str = "none") -> np.ndarray:
    return softmax(scorer.from_db(test_pictures(fault), feature_fault(fault)))


def confusion_matrix(truth: np.ndarray, guess: np.ndarray, n: int = len(COMMAND_LABELS)) -> np.ndarray:
    """Rows are the truth, columns the prediction."""
    return np.bincount(truth * n + guess, minlength=n * n).reshape(n, n)


# [S13] precision: of what I called "go", how much was? recall: of all "go", how much did I find?
def per_class(matrix: np.ndarray) -> np.ndarray:
    """Precision, recall and F1 per class (columns), in that order."""
    right = np.diag(matrix).astype(float)
    precision = right / np.maximum(matrix.sum(0), 1)
    recall = right / np.maximum(matrix.sum(1), 1)
    return np.stack([precision, recall, 2 * precision * recall / np.maximum(precision + recall, 1e-12)], axis=1)


def wilson_interval(right: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share, safe near 0% and 100%."""
    p, d = right / total, 1 + z * z / total
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    middle = (p + z * z / (2 * total)) / d
    return float(middle - half), float(middle + half)


def surest_errors(probabilities: np.ndarray, truth: np.ndarray, count: int = 10) -> list[dict]:
    """The wrong answers given with the most confidence. Silence is skipped: there is no word to hear."""
    files, guess = official_test()[0], probabilities.argmax(1)
    silence = len(COMMAND_LABELS) - 1
    wrong = np.flatnonzero((guess != truth) & (truth != silence))
    wrong = wrong[np.argsort(-probabilities[wrong, guess[wrong]], kind="stable")][:count]
    return [{"file": f"{files[i].parent.name}/{files[i].name}", "truth": spoken_word(files[i]),
             "guess": COMMAND_LABELS[guess[i]], "confidence": float(probabilities[i, guess[i]])} for i in wrong]


def spoken_word(file) -> str:
    """Unknown clips are named after their word: '_unknown_/bird_0a7c...wav' -> 'bird'."""
    return file.name.split("_")[0] if file.parent.name == "_unknown_" else file.parent.name
