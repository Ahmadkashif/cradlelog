"""Live demo: "marvin, go" becomes "feed logged", then an hour of crying tries to fool it.

    ./vl -m p07_wakeword demo                         pause after each step, play audio
    ./vl -m p07_wakeword demo --no-pause --no-play    print everything in one go
    ./vl -m p07_wakeword demo --no-noise-audio        never play the ESC-50 crying
    ./vl -m p07_wakeword demo --threshold 0.5         see what a careless threshold does
    ./vl -m p07_wakeword demo --input my.wav          your own "marvin, go"

What it is: the whole project in eight steps, without a microphone. The clips
are not cherry-picked: each is the test clip with the middle score of its group.

Why it exists: a teacher holding a baby cannot type. This shows what they would
get, and how often a crying baby would write in the log by mistake.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from p01_phoneline import player
from p01_phoneline.io import load_audio, write_wav
from p02_features.console import kv, print_table, short_path
from p07_wakeword import OUTPUT_DIR, RATE_HZ, WAKE_WORD, plots
from p07_wakeword.data import nursery_clips, read_speech, split_files
from p07_wakeword.detector import find_triggers, smooth_scores, step_time_s
from p07_wakeword.frontend import features_db, fit_window
from p07_wakeword.latency import measure
from p07_wakeword.listen import show
from p07_wakeword.logbook import Assistant, parse_map
from p07_wakeword.run_wake import MISS_LEVELS, detector_config
from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL, WORKERS, Scorer, score_stream
from p07_wakeword.samples import middle_clip, missed_marvin, most_like_marvin
from p07_wakeword.streams import amplitude, build_stream, room_floor
from p07_wakeword.wake_eval import poisson_interval

DEMO_DIR = OUTPUT_DIR / "demo"
TOTAL_STEPS = 8
MARVIN_AT_S, COMMAND_AT_S, SCENE_S = 1.0, 2.4, 6.0
CRYING_SNR_DB = 10.0
ESC50_CREDIT = ("crying: ESC-50 dataset (K. J. Piczak, 2015), licence CC BY-NC 3.0, "
                "played here for non-commercial study only")


class Stepper:
    def __init__(self, pause: bool, play: bool):
        self.pause, self.play, self.number = pause and sys.stdin.isatty(), play and player.can_play(), 0

    def start(self, title: str, what: str) -> None:
        if self.number and self.pause:
            input("\n  press Enter for the next step ")
        self.number += 1
        print(f"\n{'=' * 78}\n STEP {self.number} of {TOTAL_STEPS}  {title}\n{'=' * 78}\n{what}")

    def listen(self, name: str, x: np.ndarray, allowed: bool = True) -> None:
        path = write_wav(DEMO_DIR / f"{name}.wav", x, RATE_HZ)
        print(f"  audio: {short_path(path)}")
        if self.play and allowed:
            print("  playing ...")
            player.play(path)


def scene(marvin: np.ndarray, command: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
    """A quiet room, 'marvin', a short pause, a command. Optionally with sound underneath."""
    x = room_floor(int(SCENE_S * RATE_HZ), np.random.default_rng(0))
    for at_s, clip in ((MARVIN_AT_S, marvin), (COMMAND_AT_S, command)):
        start = int(at_s * RATE_HZ)
        x[start:start + len(clip)] += clip
    if noise is not None:
        speech_level = np.sqrt(np.mean(marvin ** 2))
        x += np.resize(noise, len(x)) * speech_level * amplitude(-CRYING_SNR_DB) / np.sqrt(np.mean(noise ** 2))
    return np.clip(x, -1, 1)


def run_scene(args, config, x: np.ndarray) -> Assistant:
    assistant = Assistant(Scorer(WAKE_MODEL), Scorer(COMMAND_MODEL), config, parse_map(args.map), log_path=None)
    show(assistant.push(x))
    return assistant


def run_demo(args) -> None:
    config, step = detector_config(args), Stepper(not args.no_pause, not args.no_play)
    wake, commands, words = Scorer(WAKE_MODEL), Scorer(COMMAND_MODEL), split_files()["test"]
    word = next(iter(parse_map(args.map)))
    marvins = list(words[WAKE_WORD])
    marvin_name = middle_clip(marvins, lambda n: wake.wake_score(fit_window(read_speech(n))))
    label = commands.labels.index(word)
    command_name = middle_clip(list(words[word]), lambda n: commands.probabilities(fit_window(read_speech(n)))[label])
    marvin, command = fit_window(read_speech(marvin_name)), fit_window(read_speech(command_name))

    step.start("The problem", "A teacher is holding a baby. The feed must go in the log, and both hands are busy.")
    print_table(["say", "log line"], [(f"{WAKE_WORD}, {w}", text) for w, text in parse_map(args.map).items()])
    print("The command words are stand-ins: 'feeding', 'nap' and 'diaper' are not in the training data.")

    step.start(f"'{WAKE_WORD}, {word}'", "Two test clips by speakers the models never heard.")
    x = load_audio(args.input)[0] if args.input else scene(marvin, command)
    step.listen("quiet_room", x)
    quiet = run_scene(args, config, x)

    step.start("Sound to answer", "What happens to every second of sound, ten times a second.")
    window = quiet.detector.buffer.last_second()
    kv("samples in", len(window))
    kv("log-mel picture", " x ".join(map(str, features_db(window).shape)), "(bands x frames)")
    kv("numbers out", "2", "(other, marvin)")
    kv("score of the 'marvin' clip alone", f"{wake.wake_score(marvin):.4f}", f"(threshold {config.threshold:.4f})")

    step.start("One word, one log line", "The word fills many overlapping seconds. Count the triggers without the 1 s pause.")
    raw = score_stream(WAKE_MODEL, np.concatenate([np.zeros(RATE_HZ, np.float32), x.astype(np.float32)]), config.stride_samples, workers=2)
    smoothed = smooth_scores(raw, config.smooth)
    kv("with the refractory period", len(find_triggers(smoothed, config.threshold, config.refractory_steps)), "trigger(s)")
    kv("without it", len(find_triggers(smoothed, config.threshold, 0)), "trigger(s)")

    step.start("The same words over a crying baby", f"The word is {CRYING_SNR_DB:.0f} dB louder than the crying.")
    crying = nursery_clips("test")[args.crying]
    print(f"  {ESC50_CREDIT}")
    noisy_x = scene(marvin, command, crying)
    step.listen("over_crying", noisy_x, allowed=not args.no_noise_audio)
    noisy = run_scene(args, config, noisy_x)
    times = step_time_s(np.arange(len(noisy.detector.scores)), config)
    path = plots.timeline(times, {"quiet room": np.array(quiet.detector.scores)[:len(times)] if len(quiet.detector.scores) >= len(times) else np.full(len(times), np.nan),
                                  "over crying": np.array(noisy.detector.scores)}, config.threshold,
                          [(MARVIN_AT_S, MARVIN_AT_S + 1)], [t for t, kind, _ in noisy.events if kind == "wake"],
                          "Wake score while 'marvin' (green) is said", "demo_timeline")
    print(f"  plot: {short_path(path)}")

    step.start(f"{args.stream_minutes:g} minutes of crying and laughing", "Nobody says the word. Every trigger is a false entry in the log.")
    hour = build_stream("nursery", "test", args.stream_minutes)
    started, found, piece = time.perf_counter(), [], len(hour.x) // 6
    scores = []
    for i in range(6):
        scores.append(score_stream(WAKE_MODEL, hour.x[max(0, i * piece - RATE_HZ + config.stride_samples):(i + 1) * piece], config.stride_samples, workers=WORKERS))
        found = find_triggers(smooth_scores(np.concatenate(scores), config.smooth), config.threshold, config.refractory_steps)
        print(f"  {(i + 1) * piece / RATE_HZ / 60:5.0f} min listened, false accepts so far: {len(found)}", flush=True)
    low, high = poisson_interval(len(found), hour.hours)
    kv("false accepts per hour", f"{len(found) / hour.hours:.1f}", f"(95% interval {low:.1f} to {high:.1f})")
    kv("different crying and laughing in it", f"{hour.unique_minutes:.1f}", "minutes, remixed")
    kv("time to listen", f"{time.perf_counter() - started:.0f}", "s")

    step.start("Where it fails", "A missed 'marvin', and the word that fools it.")
    misses = json.loads((OUTPUT_DIR / "miss_test.json").read_text())
    missed = missed_marvin()
    if missed:
        kv("missed", missed, f"(score alone, in silence: {wake.wake_score(fit_window(read_speech(missed))):.4f})")
        step.listen("missed_marvin", read_speech(missed))
    fooled = most_like_marvin(wake)
    kv("most like 'marvin' (first 60 clips of each other word)", fooled, f"(score {wake.wake_score(fit_window(read_speech(fooled))):.4f})")
    step.listen("fooled_by", read_speech(fooled))

    step.start("The score", "From the saved test runs.")
    streams = json.loads((OUTPUT_DIR / "wake_test.json").read_text())["streams"]
    print_table(["nobody says 'marvin'", "hours", "false accepts per hour", "95% interval"],
                [(n, f"{s['hours']:.1f}", f"{s['per_hour']:.1f}", f"{s['low']:.1f} to {s['high']:.1f}") for n, s in streams.items()])
    print_table(["somebody says 'marvin'", "missed %"], [(k, f"{100 * misses[k]['misses'] / misses[k]['of']:.1f}") for k in MISS_LEVELS])
    timing = measure(WAKE_MODEL, "int8", 1, runs=200)
    kv("int8, one window, sound to answer, p95 right now", f"{timing['p95_ms']:.2f}", f"ms (load average {timing['load']:.0f})")
