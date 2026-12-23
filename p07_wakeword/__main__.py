"""Command line for every experiment: ./vl -m p07_wakeword <subcommand> --help

What it is: argparse wiring only. Handlers live in run_train, run_wake,
run_ship and demo, and are imported when needed so --help stays fast.
"""
from __future__ import annotations

import argparse
import contextlib
import sys

from p07_wakeword import KEYWORDS, OUTPUT_DIR
from p07_wakeword.detector import REFRACTORY_MS, SMOOTH, STRIDE_MS

ENGINES = ("torch", "onnx", "int8")
STREAMS = ("nursery", "nursery-words", "household", "talk")
EVAL_FAULTS = ("none", "skew-scale", "skew-norm", "wrong-rate")
WAKE_FAULTS = ("none", "skew-scale", "skew-norm", "no-refractory", "no-smoothing")

# every command the report and the deck quote; `all --only PREFIX` reruns some and saves the text
ALL_RUNS = {
    "models": ["models"],
    "choose": ["choose"],
    "ablation": ["ablation"],
    "eval": ["eval", "--per-class"],
    "errors": ["errors"],
    "fault_scale": ["eval", "--inject", "skew-scale"],
    "fault_norm": ["eval", "--inject", "skew-norm"],
    "fault_rate": ["eval", "--inject", "wrong-rate"],
    "threshold": ["threshold", "--save"],
    "wake_test": ["wake", "--save", "test"],
    "miss_test": ["miss", "--save", "test"],
    "det": ["det"],
    "logs": ["logs"],
    "wake_int8": ["wake", "--stream", "nursery", "talk", "--engine", "int8"],
    "miss_int8": ["miss", "--engine", "int8"],
    "wake_no_smoothing": ["wake", "--stream", "nursery", "nursery-words", "--inject", "no-smoothing"],
    "miss_no_refractory": ["miss", "--inject", "no-refractory"],
    "wake_half": ["wake", "--threshold", "0.5", "--hours", "1"],
    "miss_half": ["miss", "--threshold", "0.5"],
    "wake_skew_norm": ["wake", "--stream", "nursery", "nursery-words", "--inject", "skew-norm"],
    "miss_skew_scale": ["miss", "--inject", "skew-scale"],
    "export": ["export"],
    "export_bad_calibration": ["export", "--model", "commands_shift-noise", "--inject", "bad-calibration"],
    "export_dynamic": ["export", "--model", "commands_shift-noise", "--method", "dynamic"],
    "latency": ["latency", "--save"],
    "roundtrip": ["roundtrip"],
    "enroll": ["enroll", "--word", "sheila", "--simulate", "30"],
    "demo": ["demo", "--no-play", "--no-pause"],
}


def detector_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--threshold", type=float, help="default: the one saved by `threshold`")
    p.add_argument("--smooth", type=int, default=SMOOTH, help="scores averaged")
    p.add_argument("--refractory-ms", type=int, default=REFRACTORY_MS)
    p.add_argument("--stride-ms", type=int, default=STRIDE_MS)


def live_flags(p: argparse.ArgumentParser) -> None:
    detector_flags(p)
    p.add_argument("--engine", choices=ENGINES, default="int8")
    p.add_argument("--map", nargs="+", metavar="WORD=TEXT", help=f"WORD is one of {', '.join(KEYWORDS)}")
    p.add_argument("--device", type=int, help="microphone number from `python -m sounddevice`")


def add_training(sub) -> None:
    p = sub.add_parser("cache", help="compute the training pictures")
    p.add_argument("--task", nargs="+", choices=("commands", "wake"), default=["commands", "wake"])
    p.add_argument("--version", nargs="+", choices=("clean", "shift-noise"), default=["clean", "shift-noise"])
    p.add_argument("--copies", type=int, help="default: 6 for commands, 4 for wake")
    p = sub.add_parser("models", help="parameters, multiplies and receptive field")
    p.add_argument("--width", type=int, default=64)
    p = sub.add_parser("train", help="train one network")
    p.add_argument("--task", choices=("commands", "wake"), default="commands")
    p.add_argument("--model", choices=("cnn", "dscnn"), default="dscnn")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--augment", choices=("none", "shift-noise", "all"), default="all")
    p.add_argument("--balance", choices=("none", "weighted", "sampler"), default="none")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minutes", type=float, default=18.0, help="pause before this; run again to carry on")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--init", default="", help="start from this trained model's body")
    p.add_argument("--name", default="", help="folder name for the model")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("ablation-train", help="train the four 12-class networks side by side")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minutes", type=float, default=18.0, help="pause before this; run again to carry on")
    p.add_argument("--threads", type=int, default=2, help="for each network")
    p = sub.add_parser("choose", help="pick the command model on validation sound")
    p.add_argument("--threads", type=int, default=8)
    sub.add_parser("ablation", help="compare the four 12-class runs on the test set")
    p = sub.add_parser("eval", help="accuracy, per class, confusion matrix")
    p.add_argument("--model", default="commands_shift-noise")
    p.add_argument("--engine", choices=ENGINES, default="torch")
    p.add_argument("--per-class", action="store_true")
    p.add_argument("--inject", choices=EVAL_FAULTS, default="none")
    p = sub.add_parser("errors", help="the surest mistakes, to listen to")
    p.add_argument("--model", default="commands_shift-noise")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--play", action="store_true")


def add_wake(sub) -> None:
    p = sub.add_parser("threshold", help="choose the threshold on development sound")
    detector_flags(p)
    p.add_argument("--minutes", type=float, default=60.0, help="length of each development stream")
    p.add_argument("--limit", type=float, default=1.0, help="false accepts allowed per hour")
    p.add_argument("--save", action="store_true", help="make the chosen threshold the default")
    p = sub.add_parser("wake", help="false accepts per hour on test sound")
    detector_flags(p)
    p.add_argument("--stream", nargs="+", choices=STREAMS, default=list(STREAMS))
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--hour", type=int, default=0, help="another stretch of sound")
    p.add_argument("--hours", type=int, default=5, help="hours of the talk stream")
    p.add_argument("--engine", choices=ENGINES, default="onnx")
    p.add_argument("--inject", choices=WAKE_FAULTS, default="none")
    p.add_argument("--save", default="", metavar="NAME")
    p = sub.add_parser("logs", help="wrong log lines per hour when nobody says the wake word")
    detector_flags(p)
    p.add_argument("--stream", nargs="+", choices=STREAMS, default=["nursery", "talk"])
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--hours", type=int, default=5, help="hours of the talk stream")
    p.add_argument("--engine", choices=ENGINES, default="onnx")
    p = sub.add_parser("miss", help="missed wake words, in quiet and over crying")
    detector_flags(p)
    p.add_argument("--engine", choices=ENGINES, default="onnx")
    p.add_argument("--inject", choices=WAKE_FAULTS, default="none")
    p.add_argument("--save", default="", metavar="NAME")
    p = sub.add_parser("det", help="the trade at every threshold")
    detector_flags(p)
    p.add_argument("--minutes", type=float, default=60.0)
    p = sub.add_parser("record", help="record your own wake word")
    p.add_argument("--word", default="bottle")
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--seconds", type=float, default=1.0)
    p = sub.add_parser("enroll", help="teach a new wake word from a few clips")
    p.add_argument("--word", default="bottle")
    p.add_argument("--simulate", type=int, default=0, metavar="N", help="use N Speech Commands clips instead of recordings")
    p = sub.add_parser("listen", help="live microphone, or --input WAV")
    live_flags(p)
    p.add_argument("--input")
    p.add_argument("--minutes", type=float, default=10.0)
    p = sub.add_parser("selftest", help="ten live attempts with your voice")
    live_flags(p)
    p.add_argument("--attempts", type=int, default=10)


def add_shipping(sub) -> None:
    p = sub.add_parser("export", help="ONNX and int8, with parity and accuracy")
    p.add_argument("--model", default="", help="default: both shipped models")
    p.add_argument("--method", choices=("static", "dynamic"), default="static")
    p.add_argument("--per-channel", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reduce-range", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--calibration", type=int, default=256, help="clips used to learn the ranges")
    p.add_argument("--inject", choices=("none", "bad-calibration"), default="none")
    p = sub.add_parser("latency", help="p50 and p95 per window")
    p.add_argument("--model", default="wake")
    p.add_argument("--engine", nargs="+", choices=ENGINES, default=list(ENGINES))
    p.add_argument("--threads", nargs="+", type=int, default=[1, 8])
    p.add_argument("--runs", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--save", action="store_true")
    p = sub.add_parser("serve", help="the web service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8007)
    p.add_argument("--int8", action="store_true")
    p.add_argument("--log-level", default="info")
    p = sub.add_parser("roundtrip", help="time a full HTTP request")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--port", type=int, default=8007)
    p.add_argument("--int8", action="store_true")
    p.add_argument("--running", action="store_true", help="use a server that is already up")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p07_wakeword", description="Cradlelog: a wake word on a CPU")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="the live demo")
    live_flags(p)
    p.add_argument("--input", help="your own WAV instead of the test clips")
    p.add_argument("--stream-minutes", type=float, default=60.0)
    p.add_argument("--crying", type=int, default=0, help="which test nursery clip to mix in")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--no-noise-audio", action="store_true", help="never play the ESC-50 crying")
    p.add_argument("--no-pause", action="store_true")
    add_training(sub)
    add_wake(sub)
    add_shipping(sub)
    sub.add_parser("samples", help="copy the short clips that ship with the repo")
    sub.add_parser("deck-data", help="write the numbers the deck's widgets use")
    p = sub.add_parser("all", help="rerun the quoted commands and save their text")
    p.add_argument("--only", nargs="+", metavar="PREFIX")
    return parser


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> None:
        for stream in self.streams:
            stream.write(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def run_all(args) -> None:
    for name, argv in ALL_RUNS.items():
        if args.only and not any(name.startswith(prefix) for prefix in args.only):
            continue
        with open(OUTPUT_DIR / f"log_{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print("$ ./vl -m p07_wakeword " + " ".join(argv))
            main(argv)


def handler_for(command: str):
    if command == "all":
        return run_all
    if command == "demo":
        from p07_wakeword.demo import run_demo
        return run_demo
    if command == "samples":
        from p07_wakeword.samples import run_samples
        return run_samples
    if command == "deck-data":
        from p07_wakeword.deck_data import run_deck_data
        return run_deck_data
    if command == "serve":                       # needs no PyTorch, so the Docker image has none
        from p07_wakeword.service import run_serve
        return run_serve
    from p07_wakeword import run_ship, run_train, run_wake

    name = f"run_{command.replace('-', '_')}"
    return next(getattr(module, name) for module in (run_train, run_wake, run_ship) if hasattr(module, name))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return handler_for(args.command)(args) or 0
    except (FileNotFoundError, ValueError) as error:
        print(f"cannot run: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
