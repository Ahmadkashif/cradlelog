"""Wake word, then a command, then one line in the log.

What it is: Assistant listens for "marvin". After a trigger it gives the
12-class model three seconds to hear a command, and writes the line that
belongs to it.

Why it exists: this is what the teacher gets. "feeding", "diaper" and "nap" are
not in Speech Commands, so four stand-in words do their job. --map changes them.
Deck slide: "Watch it run".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from p07_wakeword import COMMAND_LABELS, KEYWORDS, RATE_HZ, WORK_DIR
from p07_wakeword.detector import DetectorConfig, StreamingDetector
from p07_wakeword.runtime import Scorer

LOG_PATH = WORK_DIR / "cradlelog.txt"
DEFAULT_MAP = {"go": "feed logged", "down": "nap started", "up": "nap ended", "yes": "diaper logged"}
COMMAND_WINDOW_S = 3.0
COMMAND_THRESHOLD = 0.7
COMMAND_SMOOTH = 3


def parse_map(pairs: list[str] | None) -> dict[str, str]:
    """['go=feed logged'] -> {'go': 'feed logged'}; nothing given means the default stand-ins."""
    if not pairs:
        return dict(DEFAULT_MAP)
    mapping = dict(pair.split("=", 1) for pair in pairs if "=" in pair)
    wrong = [w for w in mapping if w not in KEYWORDS]
    if wrong or len(mapping) != len(pairs):
        raise ValueError(f"--map needs WORD=TEXT, with WORD one of {', '.join(KEYWORDS)}")
    return mapping


@dataclass
class Assistant:
    wake: Scorer
    commands: Scorer
    config: DetectorConfig
    mapping: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MAP))
    clock: Callable[[], datetime] = datetime.now
    log_path: Path | None = LOG_PATH

    def __post_init__(self):
        self.detector = StreamingDetector(self.wake.wake_score, self.config)
        self.awake_until, self.recent, self.events = -1.0, [], []

    @property
    def now_s(self) -> float:
        return self.detector.buffer.total / RATE_HZ

    def push(self, block: np.ndarray) -> list[tuple[float, str, str]]:
        """Feed sound in. Returns new events: (time, 'wake' or 'log' or 'timeout', text)."""
        new, stride = [], self.config.stride_samples
        for i in range(0, len(block), stride):
            new += self._step(block[i:i + stride])
        self.events += new
        return new

    def _step(self, x: np.ndarray) -> list[tuple[float, str, str]]:
        woke = bool(self.detector.push(x))
        if woke:
            self.awake_until, self.recent = self.now_s + COMMAND_WINDOW_S, []
            return [(self.now_s, "wake", "listening for a command")]
        if self.now_s > self.awake_until:
            timed_out, self.awake_until = self.awake_until > 0, -1.0
            return [(self.now_s, "timeout", "no command heard")] if timed_out else []
        return self._command()

    def _command(self) -> list[tuple[float, str, str]]:
        p = self.commands.probabilities(self.detector.buffer.last_second())
        self.recent = (self.recent + [p])[-COMMAND_SMOOTH:]
        average = np.mean(self.recent, axis=0)
        word = COMMAND_LABELS[int(average.argmax())]
        if len(self.recent) < COMMAND_SMOOTH or average.max() < COMMAND_THRESHOLD or word not in self.mapping:
            return []
        self.awake_until = -1.0
        line = f"{self.mapping[word]} {self.clock():%H:%M}"
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as log:
                log.write(line + "\n")
        return [(self.now_s, "log", line)]
