"""CLI handlers: cache, models, train, ablation-train, choose, ablation, eval, errors.

What it is: each handler runs one experiment from the training half of the
project and prints its table. The maths lives in the library files.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from p01_phoneline import player
from p02_features.console import heading, kv, print_table, short_path
from p07_wakeword import COMMAND_LABELS, LABELS, MODEL_DIR, OUTPUT_DIR, SEED, cache, plots
from p07_wakeword.data import OFFICIAL_TEST_DIR, official_test
from p07_wakeword.evaluate import (CRYING_SNR_DB, confusion_matrix, crying_set, per_class, surest_errors,
                                   test_probabilities, top1, wilson_interval)
from p07_wakeword.models import MODELS, build_model, count_multiplies, count_parameters, receptive_field
from p07_wakeword.runtime import Scorer
from p07_wakeword.train import TrainConfig, train

# Keep freed memory for the next step. Without this, every step asks the system for the same big blocks again.
KEEP_MEMORY = {"MALLOC_MMAP_THRESHOLD_": "1000000000", "MALLOC_TRIM_THRESHOLD_": "4000000000"}
ABLATION = {"commands_cnn": "baseline CNN, all augmentation", "commands_none": "DS-CNN, none",
            "commands_shift-noise": "DS-CNN, shift + noise", "commands_all": "DS-CNN, shift + noise + SpecAugment"}


def run_cache(args) -> None:
    heading("Log-mel copies for training")
    for task in args.task:
        copies = range(args.copies or cache.COPIES[task])
        for version in args.version:
            cache.build(task, version, copies)
        cache.build_validation(task)


def run_models(args) -> None:
    heading(f"Network sizes, width {args.width}, input 40 bands x 51 frames")
    rows = []
    for name in MODELS:
        model = build_model(name, len(COMMAND_LABELS), args.width)
        bands, frames = receptive_field(model)
        rows.append((name, f"{count_parameters(model):,}", f"{count_multiplies(model) / 1e6:.1f}", bands, frames * 20))
    print_table(["model", "parameters", "M multiply-adds", "sees bands", "sees ms"], rows)
    ordinary, split = 9 * args.width ** 2, 9 * args.width + args.width ** 2
    kv(f"one 3 x 3 layer, {args.width} to {args.width} channels, ordinary", f"{ordinary:,}", "weights")
    kv("the same layer, depthwise separable", f"{split:,}", f"weights ({ordinary / split:.1f}x fewer)")


def run_train(args) -> None:
    name = args.name or (f"commands_{'cnn' if args.model == 'cnn' else args.augment}" if args.task == "commands" else "wake")
    heading(f"Training {name}")
    train(TrainConfig(name, args.task, args.model, args.width, args.augment, args.balance, args.epochs,
                      args.minutes, args.lr, args.batch, args.init, args.seed, args.threads))


def run_ablation_train(args) -> None:
    """Train the four 12-class networks side by side. Same clock, same busy machine, so the comparison stays fair.

    Two threads each beats eight threads one after another: this small network
    spends about twice the CPU time per clip when it is split over eight cores.
    """
    heading(f"Training side by side, {args.threads} threads each, {args.epochs} epochs")
    runs = {"commands_cnn": ["--model", "cnn"], "commands_none": ["--augment", "none"],
            "commands_shift-noise": ["--augment", "shift-noise"], "commands_all": []}
    todo = [name for name in runs if not finished(name, args.epochs)]
    jobs = [subprocess.Popen([sys.executable, "-u", "-m", "p07_wakeword", "train", "--name", name, *runs[name],
                              "--epochs", str(args.epochs), "--minutes", str(args.minutes), "--threads", str(args.threads)],
                             env={**os.environ, **KEEP_MEMORY})
            for name in todo]
    if any([job.wait() for job in jobs]):
        raise RuntimeError("a training run failed, see above")


def finished(name: str, epochs: int) -> bool:
    file = OUTPUT_DIR / f"history_{name}.json"
    return file.exists() and json.loads(file.read_text())["config"]["epochs"] == epochs


def run_choose(args) -> None:
    """Pick the 12-class model on validation sound only. The rule: best average of clean and crying."""
    heading(f"Choosing the command model on validation clips, clean and with crying {CRYING_SNR_DB:.0f} dB below the word")
    rows = []
    for name, label in ABLATION.items():
        scorer = Scorer(name, "torch", args.threads)
        clean, crying = (100 * top1(scorer, *data) for data in (cache.load_validation("commands"), crying_set("val")))
        rows.append((name, label, f"{clean:.2f}", f"{crying:.2f}", f"{(clean + crying) / 2:.2f}"))
    print_table(["model", "training", "clean %", "over crying %", "average %"], rows)
    print(f"best average: {max(rows, key=lambda r: float(r[4]))[0]}")


def run_ablation(args) -> None:
    """The four 12-class runs side by side on the official test set."""
    heading("Ablation: official 12-class test set, 4,890 clips")
    truth, rows, curves = official_test()[1], [], {}
    for name, label in ABLATION.items():
        guess = test_probabilities(Scorer(name, "torch", 8)).argmax(1)
        right = int((guess == truth).sum())
        low, high = wilson_interval(right, len(truth))
        history = json.loads((OUTPUT_DIR / f"history_{name}.json").read_text())["history"]
        curves[label] = history
        crying = 100 * top1(Scorer(name, "torch", 8), *crying_set("test"))
        rows.append((label, len(history), f"{history[-1]['minutes']:.1f}", f"{100 * max(h['val'] for h in history):.2f}",
                     f"{100 * right / len(truth):.2f}", f"{100 * low:.1f} to {100 * high:.1f}", f"{crying:.2f}"))
    print_table(["run", "epochs", "minutes", "validation %", "test %", "95% interval", "test over crying %"], rows)
    print(f"Over crying: the 4,482 test clips that hold a word, with ESC-50 crying or laughing {CRYING_SNR_DB:.0f} dB below the word.")
    print("Minutes are wall time while four networks trained side by side on a shared machine, not a clean timing.")
    print("Published, not reproduced here: 88.2% (Warden 2018), 95.4% (DS-CNN, Hello Edge 2017).")
    print(f"plot: {short_path(plots.histories(curves))}")


def run_eval(args) -> None:
    scorer, truth = Scorer(args.model, args.engine, 8), official_test()[1]
    probabilities = test_probabilities(scorer, args.inject)
    guess = probabilities.argmax(1)
    matrix = confusion_matrix(truth, guess)
    heading(f"{args.model} ({args.engine}) on the official test set, fault: {args.inject}")
    low, high = wilson_interval(int(np.trace(matrix)), len(truth))
    kv("top-1 accuracy", f"{100 * np.trace(matrix) / len(truth):.2f} %", f"(95% interval {100 * low:.1f} to {100 * high:.1f})")
    if args.per_class:
        table = 100 * per_class(matrix)
        print_table(["class", "clips", "precision %", "recall %", "F1 %"],
                    [(label, int(matrix[i].sum()), *(f"{v:.1f}" for v in table[i])) for i, label in enumerate(COMMAND_LABELS)])
        kv("macro F1", f"{table[:, 2].mean():.2f} %")
    pairs = [(matrix[i, j], COMMAND_LABELS[i], COMMAND_LABELS[j]) for i in range(12) for j in range(12) if i != j]
    print("most common mix-ups: " + ", ".join(f"{a.strip('_')} heard as {b.strip('_')} ({n})" for n, a, b in sorted(pairs, reverse=True)[:5]))
    suffix = "" if args.inject == "none" else f"_{args.inject}"
    print(f"plot: {short_path(plots.confusion(matrix, f'{args.model}, fault: {args.inject}', f'confusion_{args.model}{suffix}'))}")


def run_errors(args) -> None:
    """The ten surest mistakes, to listen to. What a person hears in them is for the owner to fill in."""
    errors = surest_errors(test_probabilities(Scorer(args.model, "torch", 8)), official_test()[1], args.count)
    heading(f"The {len(errors)} surest mistakes of {args.model}")
    print_table(["#", "said", "heard as", "confidence", "clip", "what I hear"],
                [(i, e["truth"], e["guess"].strip("_"), f"{e['confidence']:.3f}", e["file"], "(not yet listened to)")
                 for i, e in enumerate(errors, 1)])
    for error in errors if args.play and player.can_play() else []:
        input(f"Enter plays: said '{error['truth']}', heard as '{error['guess'].strip('_')}' ")
        player.play(OFFICIAL_TEST_DIR / error["file"])
