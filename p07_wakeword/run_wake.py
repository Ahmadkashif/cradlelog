"""CLI handlers: threshold, wake, det, miss, enroll, record, listen, selftest.

What it is: the false-accept and miss experiments. `threshold` reads only
development sound and saves its choice. `wake` and `miss` then read test sound
with that choice.
"""
from __future__ import annotations

import json

import numpy as np

from p02_features.console import heading, kv, print_table, short_path
from p07_wakeword import OUTPUT_DIR, WAKE_WORD, plots
from p07_wakeword.data import speaker_of
from p07_wakeword.detector import DetectorConfig
from p07_wakeword.enroll import enroll, record_word
from p07_wakeword.faults import broken_detector, feature_fault
from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL, Scorer
from p07_wakeword.logbook import COMMAND_WINDOW_S, Assistant
from p07_wakeword.streams import DEV_STREAMS, STREAMS, build_stream, marvin_stream
from p07_wakeword.wake_eval import (MAX_FALSE_PER_HOUR, THRESHOLD_GRID, choose_threshold, false_accept_counts, judge,
                                    miss_rates, poisson_interval, stream_scores, triggers_at)

THRESHOLD_FILE = OUTPUT_DIR / "threshold.json"
MISS_LEVELS = {"quiet room": None, "20 dB over nursery": 20.0, "10 dB over nursery": 10.0, "0 dB over nursery": 0.0}
SCORES_DIR = OUTPUT_DIR / "demo"          # large score arrays, rebuilt on demand, not committed


def chosen_threshold() -> float:
    if not THRESHOLD_FILE.exists():
        raise FileNotFoundError("no threshold yet. Run: ./vl -m p07_wakeword threshold")
    return json.loads(THRESHOLD_FILE.read_text())["threshold"]


def detector_config(args) -> DetectorConfig:
    threshold = args.threshold if args.threshold is not None else chosen_threshold()
    return DetectorConfig(threshold, args.smooth, args.refractory_ms, args.stride_ms)


def run_threshold(args) -> None:
    """Fixed rule, development sound only."""
    config = DetectorConfig(smooth=args.smooth, refractory_ms=args.refractory_ms, stride_ms=args.stride_ms)
    heading("Choosing the threshold on development sound (ESC-50 folds 1-2, validation words)")
    counts, hours = np.zeros(len(THRESHOLD_GRID), int), 0.0
    for name in DEV_STREAMS:
        stream = build_stream(name, "dev", args.minutes)
        counts += false_accept_counts(stream_scores(stream, config), config)
        hours += stream.hours
    threshold, kept = choose_threshold(counts, hours, args.limit)
    noisy = marvin_stream("dev", 10.0)
    misses = miss_rates(stream_scores(noisy, config), noisy.words, config)
    rows = [(f"{t:.4f}", counts[i], f"{counts[i] / hours:.1f}", f"{100 * misses[i]:.1f}", "<- chosen" if t == threshold else "")
            for i, t in enumerate(THRESHOLD_GRID) if i % 15 == 0 or t == threshold]
    print_table(["threshold", "false accepts", "per hour", "missed % at 10 dB", ""], rows)
    kv("rule", f"lowest threshold with at most {args.limit:g} false accept per hour, over {hours:.1f} h")
    kv("chosen threshold", f"{threshold:.4f}", "" if kept else "(NO threshold kept the limit; this is the highest tried)")
    if args.save:
        THRESHOLD_FILE.write_text(json.dumps({"threshold": threshold, "kept_limit": kept, "limit_per_hour": args.limit, "dev_hours": hours}))
    else:
        print("Not saved, so the detector still uses its old threshold. --save makes this one the default.")


def scored(name: str, config: DetectorConfig, minutes: float, hour: int, engine: str, fault: str):
    stream = build_stream(name, "test", minutes, hour)
    return stream, stream_scores(stream, config, engine=engine, fault=feature_fault(fault))


def blamed_words(false_times: list[float], words: list[tuple[float, str]]) -> list[str]:
    """The word being said when a false accept fired."""
    return [name.split("/")[0] for t in false_times for start, name in words if start < t <= start + 2.0]


def run_wake(args) -> None:
    config = broken_detector(detector_config(args), args.inject)
    heading(f"False accepts on test sound, threshold {config.threshold:.4f}, fault: {args.inject}")
    rows, results = [], {}
    for name in args.stream:
        hours, count, unique, blamed = 0.0, 0, 0.0, []
        for hour in range(args.hour, args.hour + (args.hours if name == "talk" else 1)):
            stream, scores = scored(name, config, args.minutes, hour, args.engine, args.inject)
            outcome = judge(triggers_at(scores, config), [])
            hours, count = hours + stream.hours, count + outcome.false_accepts
            unique = unique + stream.unique_minutes if name == "talk" else stream.unique_minutes
            blamed += blamed_words(outcome.false_times_s, stream.words)
        low, high = poisson_interval(count, hours)
        results[name] = {"hours": hours, "false_accepts": count, "per_hour": count / hours, "low": low, "high": high,
                         "unique_minutes": unique, "blamed": sorted(blamed)}
        rows.append((name, f"{hours:.2f}", f"{unique:.1f}", count, f"{count / hours:.2f}", f"{low:.2f} to {high:.2f}"))
        if blamed:
            print(f"{name}: set off by " + ", ".join(f"{w} ({blamed.count(w)})" for w in sorted(set(blamed), key=lambda w: (-blamed.count(w), w))[:6]))
    print_table(["stream", "hours", "different noise, min", "false accepts", "per hour", "95% interval"], rows)
    if args.save:
        (OUTPUT_DIR / f"wake_{args.save}.json").write_text(json.dumps({"threshold": config.threshold, "streams": results}, indent=1))


def run_logs(args) -> None:
    """The whole path on sound where nobody says the wake word: how many wrong lines end up in the log?"""
    config, rows = detector_config(args), []
    wake, commands = Scorer(WAKE_MODEL, args.engine), Scorer(COMMAND_MODEL, args.engine)
    heading(f"Wrong log lines: wake word, then a command within {COMMAND_WINDOW_S:g} s, threshold {config.threshold:.4f}")
    for name in args.stream:
        wakes = lines = hours = 0
        for hour in range(args.hours if name == "talk" else 1):
            assistant = Assistant(wake, commands, config, log_path=None)
            stream = build_stream(name, "test", args.minutes, hour)
            kinds = [kind for _, kind, _ in assistant.push(stream.x)]
            wakes, lines, hours = wakes + kinds.count("wake"), lines + kinds.count("log"), hours + stream.hours
        low, high = poisson_interval(lines, hours)
        rows.append((name, f"{hours:.2f}", wakes, lines, f"{lines / hours:.2f}", f"{low:.2f} to {high:.2f}"))
    print_table(["stream", "hours", "false wakes", "wrong log lines", "per hour", "95% interval"], rows)


def run_miss(args) -> None:
    config = broken_detector(detector_config(args), args.inject)
    heading(f"Missed '{WAKE_WORD}', 195 test clips from {_speakers()} speakers, threshold {config.threshold:.4f}, fault: {args.inject}")
    rows, results = [], {}
    for label, snr in MISS_LEVELS.items():
        stream = marvin_stream("test", snr)
        outcome = judge(triggers_at(stream_scores(stream, config, engine=args.engine, fault=feature_fault(args.inject)), config), stream.words)
        rows.append((label, outcome.hits, outcome.misses, f"{100 * outcome.misses / len(stream.words):.1f}",
                     f"{np.median(outcome.delays_s):.2f}" if outcome.delays_s else "-", outcome.false_accepts))
        results[label] = {"misses": outcome.misses, "of": len(stream.words), "median_delay_s": float(np.median(outcome.delays_s or [np.nan])),
                          "extra_triggers": outcome.false_accepts, "missed": outcome.missed}
    print_table(["sound", "heard", "missed", "missed %", "median s to trigger", "extra triggers"], rows)
    print("Seconds count from the start of the 1 s clip. Extra triggers: second fires on one word, or fires between words.")
    if args.save:
        (OUTPUT_DIR / f"miss_{args.save}.json").write_text(json.dumps(results, indent=1))


def _speakers() -> int:
    from p07_wakeword.data import split_files
    return len({speaker_of(n) for n in split_files()["test"][WAKE_WORD]})


def run_det(args) -> None:
    """Misses against false accepts at every threshold, on test sound. For the picture, not for choosing."""
    config = detector_config(args)
    rates, curves = {}, {}
    for name in STREAMS:
        stream, scores = scored(name, config, args.minutes, 0, "onnx", "none")
        rates[name] = false_accept_counts(scores, config) / stream.hours
    for label, snr in MISS_LEVELS.items():
        stream = marvin_stream("test", snr)
        curves[label] = miss_rates(stream_scores(stream, config), stream.words, config)
    heading("DET: what other thresholds would have done on test sound")
    rows = [(f"{THRESHOLD_GRID[i]:.4f}", *(f"{rates[n][i]:.1f}" for n in STREAMS), *(f"{100 * curves[m][i]:.1f}" for m in MISS_LEVELS))
            for i in range(0, len(THRESHOLD_GRID), 15)]
    print_table(["threshold", *(f"{n}/h" for n in STREAMS), *(f"miss% {m.split(' over')[0]}" for m in MISS_LEVELS)], rows)
    print(f"plot: {short_path(plots.det_curves(rates, curves, THRESHOLD_GRID, config.threshold))}")
    (OUTPUT_DIR / "det.json").write_text(json.dumps({
        "thresholds": THRESHOLD_GRID.round(5).tolist(), "chosen": config.threshold,
        "per_hour": {k: v.round(2).tolist() for k, v in rates.items()}, "miss": {k: v.round(4).tolist() for k, v in curves.items()}}))


def run_enroll(args) -> None:
    source = f"SIMULATED with {args.simulate} Speech Commands clips" if args.simulate else "your recordings"
    heading(f"A new wake word '{args.word}' from {source}")
    result = enroll(args.word, args.simulate)
    kv("clips used for training", result["recordings"])
    kv("held-back clips detected", f"{result['detected']} of {result['held']}", f"({100 * result['detected'] / result['held']:.1f} %)")
    kv("other test words that set it off", f"{100 * result['false_share']:.2f} %")
    if args.simulate:
        print("The wake model already heard this word as a negative, and the clips come from many speakers. 'bottle' itself: not measured.")


def run_record(args) -> None:
    print(f"saved in {short_path(record_word(args.word, args.count, args.seconds))}. Recordings are never committed.")


def make_assistant(args):
    from p07_wakeword.logbook import Assistant, parse_map

    return Assistant(Scorer(WAKE_MODEL, args.engine), Scorer(COMMAND_MODEL, args.engine), detector_config(args), parse_map(args.map))


def run_listen(args) -> None:
    from p07_wakeword.listen import listen_file, listen_microphone

    if args.input:
        listen_file(make_assistant(args), args.input)
    else:
        listen_microphone(make_assistant(args), args.minutes, args.device)


def run_selftest(args) -> None:
    from p07_wakeword.listen import selftest

    selftest(lambda: make_assistant(args), args.attempts, args.device)
