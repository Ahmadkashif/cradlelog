"""Compute training pictures once and keep them, because training reads them many times.

What it is: one file per epoch-sized copy, clips x 40 x 51 in half precision.
Copy k holds the same clips in both versions, "clean" and "shift-noise", so an
ablation compares only the augmentation. Every copy draws new unknown words,
new silence and new noise.

Why it exists: features cost more time than one training step on them. Caching
trades disk space for time. The other choice is computing them on the fly.
"""
from __future__ import annotations

import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from p07_wakeword import N_BANDS, N_FRAMES, SEED, WORK_DIR
from p07_wakeword import data as datasets
from p07_wakeword.augment import shift_and_noise
from p07_wakeword.frontend import Normalizer, features_db, fit_window

CACHE_DIR = WORK_DIR / "cache"
VERSIONS = ("clean", "shift-noise")
WORKERS = 8
CHUNK = 256
VAL_SEED = 10_000
COPIES = {"commands": 6, "wake": 4}       # epochs reuse copies in turn: 6 copies serve 12 epochs twice
ITEMS = {"commands": datasets.command_items, "wake": datasets.wake_items}


def sound_for(name: str, rng: np.random.Generator) -> np.ndarray:
    """A speech clip, or for silence a piece of background noise at a random volume."""
    return fit_window(datasets.read_speech(name)) if name else random_silence(rng)


def random_silence(rng: np.random.Generator) -> np.ndarray:
    return (datasets.random_noise(rng) * rng.uniform(0.0, 1.0)).astype(np.float32)


def _chunk(job: tuple) -> np.ndarray:
    names, version, seeds = job
    out = np.empty((len(names), N_BANDS, N_FRAMES), np.float16)
    for i, (name, seed) in enumerate(zip(names, seeds)):
        rng = np.random.default_rng(seed)
        x = sound_for(name, rng)
        out[i] = features_db(shift_and_noise(x, rng) if version == "shift-noise" and name else x)
    return out


def compute(names: list[str], version: str, seed: int) -> np.ndarray:
    """Pictures for every clip, spread over the worker processes. Same seed, same numbers."""
    jobs = [(names[i:i + CHUNK], version, [(seed, j) for j in range(i, min(i + CHUNK, len(names)))])
            for i in range(0, len(names), CHUNK)]
    with get_context("fork").Pool(WORKERS) as pool:
        return np.concatenate(pool.map(_chunk, jobs))


def copy_path(task: str, version: str, copy: int | str) -> Path:
    return CACHE_DIR / f"{task}_{version}_{copy}.npy"


def build(task: str, version: str, copies: range) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for copy in copies:
        start = time.perf_counter()
        names, _ = ITEMS[task]("train", SEED + copy)
        path = copy_path(task, version, copy)
        np.save(path, compute(names, version, SEED + copy))
        print(f"{path.name:<32} {len(names):6d} clips  {path.stat().st_size / 1e6:6.1f} MB  "
              f"{time.perf_counter() - start:5.1f} s", flush=True)


def build_validation(task: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    names, _ = ITEMS[task]("val", VAL_SEED)
    np.save(copy_path(task, "clean", "val"), compute(names, "clean", VAL_SEED))
    print(f"{task} validation: {len(names)} clips")


def load_copy(task: str, version: str, copy: int) -> tuple[np.ndarray, np.ndarray]:
    path = copy_path(task, version, copy)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. Run: ./vl -m p07_wakeword cache --task {task}")
    return np.load(path), ITEMS[task]("train", SEED + copy)[1]


def load_validation(task: str) -> tuple[np.ndarray, np.ndarray]:
    path = copy_path(task, "clean", "val")
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. Run: ./vl -m p07_wakeword cache --task {task}")
    return np.load(path), ITEMS[task]("val", VAL_SEED)[1]


def training_normalizer(task: str) -> Normalizer:
    """Mean and spread per band from the first clean training copy. Saved, so every run shares it."""
    path = CACHE_DIR / f"{task}_normalizer.json"
    if not path.exists():
        path.write_text(json.dumps(Normalizer.fit(load_copy(task, "clean", 0)[0]).to_json()))
    return Normalizer.from_json(json.loads(path.read_text()))
