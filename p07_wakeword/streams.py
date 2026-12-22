"""Build long test recordings: a nursery hour, a noisy house, adults talking.

What it is: short clips laid out on a long timeline from a fixed seed, plus a
list of where every word is. Four streams, each in a "dev" version (to choose
the threshold) and a "test" version (to report). They share no source file.

Why it exists: accuracy on one-second clips says nothing about a day of
listening. False accepts per hour need hours. Be careful with the word "hour":
the nursery test hour remixes under four minutes of different crying and
laughing, and every report prints that number too.
Deck slides: "The nursery hour", "What an hour can prove".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from p01_phoneline.io import load_audio
from p07_wakeword import RATE_HZ, WAKE_WORD, WINDOW_SAMPLES
from p07_wakeword.augment import rms
from p07_wakeword.data import background_noise, nursery_clips, read_speech, split_files, talk_files
from p07_wakeword.frontend import fit_window

STREAMS = ("nursery", "nursery-words", "household", "talk")
DEV_STREAMS = ("nursery", "nursery-words")
STREAM_SEEDS = {"dev": 100, "test": 200}
SPLIT_FOR = {"dev": "val", "test": "test"}
ROOM_FLOOR_DBFS = -65.0                  # a microphone is never perfectly silent
NURSERY_LEVEL_DBFS = (-40.0, -15.0)
HOUSE_LEVEL_DBFS = (-45.0, -25.0)
NURSERY_GAP_S = (1.5, 5.0)               # clips are up to 5 s long, so they often overlap
WORD_GAP_S = (0.5, 3.0)
WORD_SNR_DB = (0.0, 20.0)
QUIET_WORD_DBFS = -35.0
LOUDEST_WORD_DBFS = -22.0                # louder than this and speech peaks start to clip
MARVIN_DBFS = -25.0                      # in the miss test the word stays put and the crying is turned up or down
MAX_BED_GAIN = 10.0                      # never turn a near-silent stretch of the bed up by more than 20 dB
MARVIN_GAP_S = 3.0
FADE_SAMPLES = 160                       # 10 ms, so a join does not click
PEAK = 0.95


@dataclass
class Stream:
    name: str
    x: np.ndarray
    unique_minutes: float                 # different source sound in it, before any repeat
    words: list[tuple[float, str]] = field(default_factory=list)      # start in seconds, clip name

    @property
    def hours(self) -> float:
        return len(self.x) / RATE_HZ / 3600


def amplitude(dbfs: float) -> float:
    return 10 ** (dbfs / 20)


def faded(x: np.ndarray) -> np.ndarray:
    out, ramp = x.astype(np.float32).copy(), np.linspace(0, 1, FADE_SAMPLES, dtype=np.float32)
    out[:FADE_SAMPLES] *= ramp
    out[-FADE_SAMPLES:] *= ramp[::-1]
    return out


def add(x: np.ndarray, clip: np.ndarray, start: int) -> None:
    part = clip[:len(x) - start]
    x[start:start + len(part)] += part


def room_floor(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, amplitude(ROOM_FLOOR_DBFS), n).astype(np.float32)


# [S18] crying and laughing at random volumes, often on top of each other
def nursery_bed(n: int, part: str, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    x, clips = room_floor(n, rng), nursery_clips(part)
    start = 0
    while start < n:
        clip = clips[rng.integers(len(clips))]
        gain = amplitude(rng.uniform(*NURSERY_LEVEL_DBFS)) / max(rms(clip), 1e-6)
        add(x, faded(clip * gain), start)
        start += int(rng.uniform(*NURSERY_GAP_S) * RATE_HZ)
    return x, sum(map(len, clips)) / RATE_HZ / 60


def house_bed(n: int, part: str, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """The Speech Commands background files, one after another, each at a random volume."""
    x, pool = room_floor(n, rng), background_noise(part)
    names, start = sorted(pool), 0
    while start < n:
        clip = pool[names[rng.integers(len(names))]]
        add(x, faded(clip * amplitude(rng.uniform(*HOUSE_LEVEL_DBFS)) / rms(clip)), start)
        start += len(clip)
    return x, sum(map(len, pool.values())) / RATE_HZ / 60


def place_word(x: np.ndarray, name: str, start: int, snr_db: float) -> None:
    """Add a word snr_db above the sound already there, but between a quiet and a normal speaking level."""
    level = rms(x[start:start + WINDOW_SAMPLES]) * 10 ** (snr_db / 20)
    say(x, name, start, float(np.clip(level, amplitude(QUIET_WORD_DBFS), amplitude(LOUDEST_WORD_DBFS))))


def say(x: np.ndarray, name: str, start: int, level: float) -> None:
    word = fit_window(read_speech(name))
    add(x, faded(word * level / max(rms(word), 1e-6)), start)


def add_other_words(x: np.ndarray, part: str, rng: np.random.Generator) -> list[tuple[float, str]]:
    """Words that are not the wake word, 0.5 to 3 s apart."""
    pool = [n for word, files in split_files()[SPLIT_FOR[part]].items() if word != WAKE_WORD for n in files]
    placed, start = [], RATE_HZ
    for index in rng.permutation(len(pool)):
        if start + WINDOW_SAMPLES > len(x):
            break
        place_word(x, pool[index], start, rng.uniform(*WORD_SNR_DB))
        placed.append((start / RATE_HZ, pool[index]))
        start += WINDOW_SAMPLES + int(rng.uniform(*WORD_GAP_S) * RATE_HZ)
    return placed


def limited(x: np.ndarray) -> np.ndarray:
    """A real converter clips at full scale, so loud overlaps are clipped here too."""
    return np.clip(x, -PEAK, PEAK, out=x)


def build_stream(name: str, part: str = "test", minutes: float = 60.0, hour: int = 0) -> Stream:
    """`hour` picks another stretch: a new seed, or for talk the next files."""
    rng = np.random.default_rng([STREAM_SEEDS[part], STREAMS.index(name), hour])
    n = int(minutes * 60 * RATE_HZ)
    if name == "talk":
        return talk_stream(n, hour)
    bed, unique = (house_bed if name == "household" else nursery_bed)(n, part, rng)
    words = [] if name == "nursery" else add_other_words(bed, part, rng)
    return Stream(name, limited(bed), unique, words)


def talk_stream(n: int, hour: int) -> Stream:
    """LibriSpeech readers back to back with 0.3 s gaps. Test only; every minute is different."""
    parts, total, skip = [], 0, n * hour
    gap = np.zeros(int(0.3 * RATE_HZ), np.float32)
    for file in talk_files():
        x = np.concatenate([load_audio(file)[0], gap])
        total += len(x)
        if total > skip:
            parts.append(x[max(0, len(x) - (total - skip)):] if total - len(x) < skip else x)
        if total >= skip + n:
            break
    x = np.concatenate(parts)[:n] if parts else np.zeros(0, np.float32)
    return Stream("talk", x, len(x) / RATE_HZ / 60)


def marvin_stream(part: str, snr_db: float | None) -> Stream:
    """Every 'marvin' of the split, 3 s apart, in a quiet room (None) or snr_db above nursery noise.

    The word always has the same level. The noise around it is scaled instead,
    because raising the word over a loud baby would clip it.
    """
    rng = np.random.default_rng([STREAM_SEEDS[part], 50])
    names = split_files()[SPLIT_FOR[part]][WAKE_WORD]
    step = WINDOW_SAMPLES + int(MARVIN_GAP_S * RATE_HZ)
    n = RATE_HZ + step * len(names)
    x, unique = (room_floor(n, rng), 0.0) if snr_db is None else nursery_bed(n, part, rng)
    words = []
    for i, name in enumerate(names):
        start = RATE_HZ + i * step + int(rng.integers(0, RATE_HZ // 10))      # not aligned with the 100 ms steps
        if snr_db is not None:
            slot = slice(i * step, (i + 1) * step)
            under = rms(x[start:start + WINDOW_SAMPLES])
            x[slot] = faded(x[slot] * min(amplitude(MARVIN_DBFS - snr_db) / under, MAX_BED_GAIN))
        say(x, name, start, amplitude(MARVIN_DBFS))
        words.append((start / RATE_HZ, name))
    return Stream("marvin", limited(x), unique, words)
