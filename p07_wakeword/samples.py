"""Copy the few short clips that ship with the repo and play in the deck.

What it is: at most six Speech Commands test clips (CC BY 4.0), chosen by rule:
the middle-scoring wake word and commands, one missed wake word, the word that
fools the detector most, and the surest 12-class mistake.
Why it exists: hearing a miss explains more than a percentage. ESC-50 clips are
CC BY-NC, so none are copied here.
Deck slides: "Watch it run", "Listen to the errors".
"""
from __future__ import annotations

import json
import shutil

import numpy as np

from p02_features.console import heading, print_table
from p07_wakeword import OUTPUT_DIR, SAMPLES_DIR, WAKE_WORD
from p07_wakeword.data import SPEECH_DIR, read_speech, split_files
from p07_wakeword.frontend import fit_window
from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL, Scorer

FOOL_CLIPS_PER_WORD = 60


def middle_clip(names: list[str], score) -> str:
    """The clip whose score is the middle one of its group."""
    return sorted(names, key=score)[(len(names) - 1) // 2]


def missed_marvin() -> str | None:
    """The first miss of the saved `miss` run, from the quietest condition that has one."""
    results = json.loads((OUTPUT_DIR / "miss_test.json").read_text())
    return next((level["missed"][0] for level in results.values() if level["missed"]), None)


def most_like_marvin(wake: Scorer) -> str:
    names = [n for w, files in split_files()["test"].items() if w != WAKE_WORD for n in files[:FOOL_CLIPS_PER_WORD]]
    return max(names, key=lambda n: wake.wake_score(fit_window(read_speech(n))))


def choose() -> dict[str, str]:
    from p07_wakeword.data import official_test
    from p07_wakeword.evaluate import surest_errors, test_probabilities

    wake, commands, words = Scorer(WAKE_MODEL), Scorer(COMMAND_MODEL), split_files()["test"]
    chosen = {"marvin": middle_clip(list(words[WAKE_WORD]), lambda n: wake.wake_score(fit_window(read_speech(n))))}
    for word in ("go", "down"):
        at = commands.labels.index(word)
        chosen[word] = middle_clip(list(words[word]), lambda n: commands.probabilities(fit_window(read_speech(n)))[at])
    if missed_marvin():
        chosen["missed_marvin"] = missed_marvin()
    chosen["fools_the_detector"] = most_like_marvin(wake)
    error = surest_errors(test_probabilities(commands), np.asarray(official_test()[1]), 1)[0]
    chosen["surest_mistake"] = error["file"].replace("_unknown_/" + error["truth"] + "_", error["truth"] + "/").replace(".wav.wav", ".wav")
    return chosen


def run_samples(args) -> None:
    heading("Clips that ship with the repo (Speech Commands v0.02, CC BY 4.0, unchanged)")
    SAMPLES_DIR.mkdir(exist_ok=True)
    wake, commands, rows = Scorer(WAKE_MODEL), Scorer(COMMAND_MODEL), []
    for label, name in choose().items():
        shutil.copyfile(SPEECH_DIR / name, SAMPLES_DIR / f"{label}.wav")
        x = fit_window(read_speech(name))
        word, probability = commands.classify(x)
        rows.append((f"{label}.wav", name, f"{wake.wake_score(x):.4f}", word.strip("_"), f"{probability:.3f}"))
    with open(SAMPLES_DIR / "SOURCES.txt", "w") as out:
        out.write("\n".join(" | ".join(map(str, r)) for r in [("file", "source clip", "wake score", "12-class answer", "confidence"), *rows]) + "\n")
    print_table(["file", "source clip", "wake score", "12-class answer", "confidence"], rows)
