"""CLI handlers: export, latency, roundtrip.

What it is: the shipping half. Export and check the ONNX files, time them, and
time a full HTTP round trip.
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import time

import numpy as np

from p02_features.console import heading, kv, print_table
from p07_wakeword import MODEL_DIR, OUTPUT_DIR
from p07_wakeword.data import SPEECH_DIR, official_test, split_files
from p07_wakeword.evaluate import test_pictures, test_probabilities
from p07_wakeword.export import export_onnx, largest_gap, quantize, same_answers
from p07_wakeword.latency import measure
from p07_wakeword.runtime import COMMAND_MODEL, FILES, WAKE_MODEL, Scorer
from p07_wakeword.service import HOST

START_TIMEOUT_S = 60


def accuracy(name: str, engine: str) -> float:
    return float((test_probabilities(Scorer(name, engine, 8)).argmax(1) == official_test()[1]).mean())


def run_export(args) -> None:
    names = [args.model] if args.model else [COMMAND_MODEL, WAKE_MODEL]
    for name in names:
        heading(f"Export {name}: {args.method} int8, per channel {args.per_channel}, 7-bit weights {args.reduce_range}, fault: {args.inject}")
        broken = args.inject != "none" or args.method != "static" or not args.per_channel or not args.reduce_range
        suffix = "trial" if broken else "int8"             # an experiment never replaces the shipped file
        FILES["trial"] = "model.trial.onnx"
        export_onnx(name)
        quantize(name, args.method, args.per_channel, args.reduce_range, args.calibration, args.inject, suffix)
        folder = MODEL_DIR / name
        rows = []
        for engine in ("torch", "onnx", suffix):
            size = (folder / FILES[engine]).stat().st_size / 1e3
            gap = "-" if engine == "torch" else f"{largest_gap(name, 'torch', engine, test_pictures()):.6f}"
            top1 = f"{100 * accuracy(name, engine):.2f}" if name.startswith("commands") else "-"
            same = "-" if engine == "torch" else f"{100 * same_answers(name, 'torch', engine, test_pictures()):.2f}"
            rows.append((engine, f"{size:.0f}", gap, same, top1))
        print_table(["engine", "file kB", "largest logit gap", "same answer %", "test top-1 %"], rows)
        if suffix == "trial":
            (folder / FILES["trial"]).unlink()


def run_latency(args) -> None:
    heading(f"One 1 s window, {args.runs} timed runs after {args.warmup} warm-up runs, load average {os.getloadavg()[0]:.1f}, shared machine")
    rows, results = [], []
    for with_features in (True, False):
        for engine in args.engine:
            for threads in args.threads:
                r = measure(args.model, engine, threads, with_features, args.runs, args.warmup)
                results.append(r)
                rows.append((engine, threads, "sound to answer" if with_features else "network only", f"{r['p50_ms']:.2f}", f"{r['p95_ms']:.2f}"))
    print_table(["engine", "threads", "what is timed", "p50 ms", "p95 ms"], rows)
    if args.save:
        (OUTPUT_DIR / "latency.json").write_text(json.dumps(results, indent=1))


def request(port: int, method: str, path: str, body: bytes = b"") -> tuple[int, dict]:
    connection = http.client.HTTPConnection(HOST, port, timeout=10)
    connection.request(method, path, body, {"Content-Type": "audio/wav"})
    response = connection.getresponse()
    out = response.status, json.loads(response.read())
    connection.close()
    return out


def wait_until_ready(port: int, server: subprocess.Popen | None) -> None:
    for _ in range(START_TIMEOUT_S * 5):
        if server and server.poll() is not None:
            raise RuntimeError("the server stopped while starting; is the port already in use?")
        try:
            if request(port, "GET", "/healthz")[0] == 200:
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"no answer on port {port} after {START_TIMEOUT_S} s")


def run_roundtrip(args) -> None:
    """Times POST /classify from the client's side, with a new connection each time."""
    body = (SPEECH_DIR / split_files()["test"]["go"][0]).read_bytes()
    server = None if args.running else subprocess.Popen(
        [sys.executable, "-m", "p07_wakeword", "serve", "--port", str(args.port), "--log-level", "warning"]
        + (["--int8"] if args.int8 else []))
    try:
        wait_until_ready(args.port, server)
        status, answer = request(args.port, "POST", "/classify", body)
        ms = []
        for _ in range(args.runs):
            start = time.perf_counter()
            request(args.port, "POST", "/classify", body)
            ms.append((time.perf_counter() - start) * 1e3)
    finally:
        if server:
            server.terminate()
            server.wait(10)
    heading(f"HTTP round trip on this machine, {args.runs} requests, load average {os.getloadavg()[0]:.1f}")
    kv("one answer", f"{status} {json.dumps(answer)}")
    kv("p50", f"{np.percentile(ms, 50):.1f}", "ms")
    kv("p95", f"{np.percentile(ms, 95):.1f}", "ms (target under 100)")
