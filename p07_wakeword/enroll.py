"""Teach the wake model a new word from a few dozen recordings.

What it is: the wake model's body stays frozen and only its last layer is
trained, on many noisy copies of a few recordings against thousands of other
words. --simulate uses one word from Speech Commands in place of recordings.

Why it exists: "bottle" is not in Speech Commands. The owner can record it with
`record`. Until then the real result is "not measured", and the simulation only
shows how few examples behave. It flatters the result: the body has already
heard that word as a negative, and the speakers are many instead of one.
Deck slide: "Your own word".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline import player
from p01_phoneline.io import load_audio
from p07_wakeword import RATE_HZ, SEED, WORK_DIR
from p07_wakeword.augment import shift_and_noise
from p07_wakeword.data import read_speech, split_files
from p07_wakeword.frontend import features_db, fit_window
from p07_wakeword.runtime import WAKE_MODEL, Scorer

RECORDINGS_DIR = WORK_DIR / "recordings"
COPIES_PER_CLIP = 40
N_OTHER = 4_000
HOLDOUT_SHARE = 0.25


def record_word(word: str, count: int, seconds: float) -> Path:
    folder = RECORDINGS_DIR / word
    folder.mkdir(parents=True, exist_ok=True)
    first = len(list(folder.glob("*.wav")))
    for i in range(first, first + count):
        input(f"{i - first + 1} of {count}: press Enter, then say '{word}' ")
        if not player.record(folder / f"{i:03d}.wav", seconds, RATE_HZ):
            raise RuntimeError("no microphone recorder (arecord) found")
    return folder


def embeddings(clips: list[np.ndarray], wake: Scorer) -> np.ndarray:
    """What the frozen body says about each clip: the 64 numbers before the last layer."""
    import torch
    from p07_wakeword import MODEL_DIR
    from p07_wakeword.models import build_model
    from p07_wakeword.train import to_tensor

    config = wake.meta["config"]
    model = build_model(config["model"], len(wake.labels), config["width"])
    model.load_state_dict(torch.load(MODEL_DIR / wake.name / "model.pt", weights_only=True))
    with torch.inference_mode():
        x = to_tensor(np.stack([features_db(fit_window(c)) for c in clips]), wake.normalizer)
        return torch.cat([model.eval().body(b).mean(dim=(2, 3)) for b in x.split(512)]).numpy()


def enroll(word: str, simulate: int = 0) -> dict:
    """Train a one-layer detector for `word`. Returns hits and false alarms on clips held back from training."""
    from sklearn.linear_model import LogisticRegression

    rng, words, wake = np.random.default_rng(SEED), split_files(), Scorer(WAKE_MODEL, "torch")
    if simulate:
        train_names = rng.permutation(words["train"][word])[:simulate]
        mine, held = [read_speech(n) for n in train_names], [read_speech(n) for n in words["test"][word]]
    else:
        files = sorted((RECORDINGS_DIR / word).glob("*.wav"))
        if len(files) < 8:
            raise FileNotFoundError(f"need at least 8 recordings of '{word}'. Run: ./vl -m p07_wakeword record --word {word}")
        clips = [load_audio(files[i])[0] for i in rng.permutation(len(files))]
        cut = max(2, int(HOLDOUT_SHARE * len(clips)))
        held, mine = clips[:cut], clips[cut:]

    def others(split: str) -> list[np.ndarray]:
        pool = [n for w, files in words[split].items() if w != word for n in files]
        return [read_speech(n) for n in rng.choice(pool, N_OTHER, replace=False)]

    positive = [shift_and_noise(fit_window(c), rng) for c in mine for _ in range(COPIES_PER_CLIP)]
    negative = [shift_and_noise(fit_window(c), rng) for c in others("train")]
    x = embeddings(positive + negative, wake)
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    layer = LogisticRegression(max_iter=2_000, class_weight="balanced").fit(x, y)
    limit = np.quantile(layer.decision_function(embeddings(others("val"), wake)), 0.99)    # 1% of other words
    return {"recordings": len(mine), "held": len(held),
            "detected": int(np.sum(layer.decision_function(embeddings(held, wake)) > limit)),
            "false_share": float(np.mean(layer.decision_function(embeddings(others("test"), wake)) > limit))}
