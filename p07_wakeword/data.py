"""File lists for Speech Commands, ESC-50 and LibriSpeech, and who may use what.

What it is: the official Speech Commands split (no speaker is on two sides),
the sampling of "unknown" words and "silence", and the nursery clips.

Why it exists: a wake-word score is only worth something if the test sounds
were never heard before. Noise is split too: training and threshold setting use
the first 80% of each background file and ESC-50 folds 1 and 2. Tests use the
last 20% and folds 3 to 5. ESC-50 is never used for training.
Deck slides: "Twelve classes", "The nursery hour".
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio, read_wav
from p01_phoneline.resample import resample_to
from p07_wakeword import (COMMAND_LABELS, DATA_DIR, KEYWORDS, RATE_HZ, SEED, SILENCE, UNKNOWN,
                          WAKE_WORD, WINDOW_SAMPLES, WORK_DIR)

SPEECH_DIR = DATA_DIR / "speech_commands_v0.02"
OFFICIAL_TEST_DIR = DATA_DIR / "speech_commands_test_set_v0.02"
ESC50_DIR = DATA_DIR / "esc50"
LIBRISPEECH_DIR = DATA_DIR / "LibriSpeech" / "dev-clean"

SPLITS = ("train", "val", "test")
EXTRA_SHARE = 0.10                 # unknown and silence: each 10% of the keyword count, as in the paper
NOISE_DEV_SHARE = 0.80
NURSERY_CLASSES = ("crying_baby", "laughing")
NURSERY_FOLDS = {"dev": ("1", "2"), "test": ("3", "4", "5")}


def speaker_of(name: str) -> str:
    """'marvin/0a7c2a8d_nohash_0.wav' -> '0a7c2a8d'"""
    return Path(name).name.split("_")[0]


@lru_cache(maxsize=1)
def split_files() -> dict[str, dict[str, tuple[str, ...]]]:
    """{split: {word: ('word/file.wav', ...)}} from the official lists."""
    if not SPEECH_DIR.exists():
        raise FileNotFoundError("Speech Commands v0.02 is not in data/speech_commands_v0.02")
    listed = {split: set((SPEECH_DIR / file).read_text().split())
              for split, file in (("val", "validation_list.txt"), ("test", "testing_list.txt"))}
    out: dict[str, dict[str, list[str]]] = {split: {} for split in SPLITS}
    for folder in sorted(p for p in SPEECH_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for file in sorted(folder.glob("*.wav")):
            name = f"{folder.name}/{file.name}"
            split = next((s for s in ("val", "test") if name in listed[s]), "train")
            out[split].setdefault(folder.name, []).append(name)
    return {s: {w: tuple(files) for w, files in words.items()} for s, words in out.items()}


def read_speech(name: str) -> np.ndarray:
    return read_wav(SPEECH_DIR / name)[0]


# [S4] ten words, everything else, and nothing at all
def command_items(split: str, seed: int = SEED) -> tuple[list[str], np.ndarray]:
    """Clip names and class numbers. Silence items are named '' and filled from noise."""
    words, rng = split_files()[split], np.random.default_rng(seed)
    names = [n for word in KEYWORDS for n in words[word]]
    labels = [KEYWORDS.index(word) for word in KEYWORDS for _ in words[word]]
    extra = int(round(EXTRA_SHARE * len(names)))
    others = [n for word, files in words.items() if word not in KEYWORDS for n in files]
    names += [others[i] for i in rng.choice(len(others), extra, replace=False)] + [""] * extra
    labels += [COMMAND_LABELS.index(UNKNOWN)] * extra + [COMMAND_LABELS.index(SILENCE)] * extra
    return names, np.array(labels)


def wake_items(split: str, seed: int = SEED, others: int = 30_000, repeat: int = 3) -> tuple[list[str], np.ndarray]:
    """'marvin' clips (repeated in training), other words, and 10% silence."""
    words, rng = split_files()[split], np.random.default_rng(seed)
    positives = list(words[WAKE_WORD]) * (repeat if split == "train" else 1)
    pool = [n for word, files in words.items() if word != WAKE_WORD for n in files]
    negatives = [pool[i] for i in rng.choice(len(pool), min(others, len(pool)), replace=False)]
    silence = [""] * int(EXTRA_SHARE * len(negatives))
    names = positives + negatives + silence
    return names, np.array([1] * len(positives) + [0] * (len(names) - len(positives)))


def official_test() -> tuple[list[Path], np.ndarray]:
    """The published 12-class test set, 4,890 clips."""
    files = [(f, i) for i, label in enumerate(COMMAND_LABELS)
             for f in sorted((OFFICIAL_TEST_DIR / label).glob("*.wav"))]
    return [f for f, _ in files], np.array([i for _, i in files])


@lru_cache(maxsize=2)
def background_noise(part: str) -> dict[str, np.ndarray]:
    """Speech Commands background files: 'dev' is the first 80% of each, 'test' the last 20%."""
    out = {}
    for file in sorted((SPEECH_DIR / "_background_noise_").glob("*.wav")):
        x = read_wav(file)[0]
        cut = int(NOISE_DEV_SHARE * len(x))
        out[file.stem] = x[:cut] if part == "dev" else x[cut:]
    return out


def random_noise(rng: np.random.Generator, part: str = "dev", n: int = WINDOW_SAMPLES) -> np.ndarray:
    pool = background_noise(part)
    x = pool[sorted(pool)[rng.integers(len(pool))]]
    start = rng.integers(len(x) - n + 1)
    return x[start:start + n]


def nursery_files(part: str) -> list[dict]:
    """ESC-50 rows for crying and laughing. Licence CC BY-NC: local use only, never committed."""
    with open(ESC50_DIR / "meta" / "esc50.csv") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] in NURSERY_CLASSES and r["fold"] in NURSERY_FOLDS[part]]


@lru_cache(maxsize=2)
def nursery_clips(part: str) -> list[np.ndarray]:
    """Nursery clips at 16 kHz with the zero padding at the ends removed. Resampled once, then cached."""
    path = WORK_DIR / f"nursery_{part}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        clips = {}
        for row in nursery_files(part):
            x, rate = load_audio(ESC50_DIR / "audio" / row["filename"])
            loud = np.flatnonzero(np.abs(x) > 1e-4)
            clips[f"{row['category']}_{row['filename']}"] = resample_to(
                x[loud[0]:loud[-1] + 1], rate, RATE_HZ).astype(np.float32)
        np.savez(path, **clips)
    with np.load(path) as data:
        return [data[k] for k in sorted(data.files)]


def talk_files() -> list[Path]:
    """LibriSpeech dev-clean, adults reading aloud, in file order."""
    return sorted(LIBRISPEECH_DIR.rglob("*.flac"))
