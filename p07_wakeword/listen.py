"""The live loop: microphone in, log lines out. Or a WAV file played as if it were live.

What it is: sounddevice hands over 100 ms blocks at the microphone's own rate.
Each block is converted to 16 kHz and pushed into the Assistant.

Why it exists: this is the product. The test hour uses the same Assistant and
detector code, so what was measured is what runs here.
Deck slide: "Your day".
"""
from __future__ import annotations

import queue
import time
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio
from p01_phoneline.resample import resample_to
from p07_wakeword import RATE_HZ
from p07_wakeword.logbook import Assistant

BLOCK_MS = 100


def show(events: list[tuple[float, str, str]]) -> None:
    for at, kind, text in events:
        print(f"  {at:7.1f} s  {kind:<8} {text}", flush=True)


def listen_file(assistant: Assistant, path: str | Path) -> list[tuple[float, str, str]]:
    x, rate = load_audio(path)
    x = x if rate == RATE_HZ else resample_to(x, rate, RATE_HZ).astype(np.float32)
    events = assistant.push(np.concatenate([np.zeros(RATE_HZ, np.float32), x, np.zeros(4 * RATE_HZ, np.float32)]))
    show(events)
    return events


class BlockResampler:
    """Converts a live stream block by block. Keeps some old samples so the filter has no edge in the middle."""

    def __init__(self, rate_hz: int, context_blocks: int = 2):
        self.rate, self.block = rate_hz, rate_hz * BLOCK_MS // 1000
        self.history = np.zeros(self.block * (2 * context_blocks + 1), np.float32)
        self.keep = slice(context_blocks * RATE_HZ * BLOCK_MS // 1000, (context_blocks + 1) * RATE_HZ * BLOCK_MS // 1000)

    def __call__(self, block: np.ndarray) -> np.ndarray:
        """Returns the block from 200 ms ago, clean on both sides."""
        if self.rate == RATE_HZ:
            return block
        self.history = np.concatenate([self.history[self.block:], block])
        return resample_to(self.history, self.rate, RATE_HZ).astype(np.float32)[self.keep]


def listen_microphone(assistant: Assistant, minutes: float, device: int | None = None) -> list[tuple[float, str, str]]:
    """Ctrl-C stops early. Audio is scored in memory and never saved."""
    import sounddevice as sd

    blocks: queue.Queue = queue.Queue()
    rate = int(sd.query_devices(device, "input")["default_samplerate"])
    convert = BlockResampler(rate)
    print(f"listening at {rate} Hz for {minutes:g} min. Say 'marvin', then a command. Ctrl-C stops.")
    until = time.monotonic() + 60 * minutes
    with sd.InputStream(samplerate=rate, blocksize=convert.block, channels=1, dtype="float32", device=device,
                        callback=lambda data, *_: blocks.put(data[:, 0].copy())):
        try:
            while time.monotonic() < until:
                show(assistant.push(convert(blocks.get(timeout=2.0))))
        except KeyboardInterrupt:
            print("stopped")
    return assistant.events


def selftest(make_assistant, attempts: int, device: int | None = None) -> int:
    """The spec's live test: say the wake word on each prompt. Needs the owner's voice."""
    heard = 0
    for attempt in range(1, attempts + 1):
        input(f"attempt {attempt} of {attempts}: press Enter, then say 'marvin' within 4 s ")
        events = listen_microphone(make_assistant(), 4 / 60, device)
        heard += any(kind == "wake" for _, kind, _ in events)
    print(f"detected {heard} of {attempts} (target: at least 8 of 10)")
    return heard
