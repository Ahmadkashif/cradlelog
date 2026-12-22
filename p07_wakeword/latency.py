"""Time one window, properly: warm up first, then report the middle and the slow end.

What it is: p50 (half the windows are faster) and p95 (one in twenty is slower)
for each engine and thread count, one window at a time.

Why it exists: an average hides the slow windows, and the first calls are
always slow. A live detector scores ten windows a second, so p95 is the promise.
Deck slide: "Latency".
"""
from __future__ import annotations

import os
import time

import numpy as np

from p07_wakeword.data import read_speech, split_files
from p07_wakeword.frontend import fit_window, model_input
from p07_wakeword.runtime import Scorer

WARMUP_RUNS = 50
TIMED_RUNS = 1_000


def timed_ms(run, runs: int, warmup: int) -> np.ndarray:
    for _ in range(warmup):
        run()
    out = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter()
        run()
        out[i] = (time.perf_counter() - start) * 1e3
    return out


# [S22] one row of the latency table
def measure(name: str, engine: str, threads: int, with_features: bool = True,
            runs: int = TIMED_RUNS, warmup: int = WARMUP_RUNS) -> dict:
    from threadpoolctl import threadpool_limits

    with threadpool_limits(threads):                 # NumPy; the engines get their own limit below
        scorer = Scorer(name, engine, threads)
        window = fit_window(read_speech(split_files()["val"]["go"][0]))
        ready = model_input(window, scorer.normalizer)[None]
        run = (lambda: scorer.logits(model_input(window, scorer.normalizer)[None])) if with_features \
            else (lambda: scorer.logits(ready))
        ms = timed_ms(run, runs, warmup)
    p50, p95 = np.percentile(ms, [50, 95])
    return {"engine": engine, "threads": threads, "features": with_features, "p50_ms": float(p50),
            "p95_ms": float(p95), "load": os.getloadavg()[0]}
