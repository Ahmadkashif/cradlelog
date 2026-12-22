"""The model behind HTTP: POST a one-second WAV, get a word back.

What it is: two routes. /healthz says the models are loaded. /classify takes
the WAV bytes as the request body and returns the command, the wake score and
the time spent.

Why it exists: other programs should not need our Python code. Everything a
stranger can send is checked first: size, format, length and rate.
Deck slide: "Service and skew".
"""
# No "from __future__ import annotations" here: FastAPI reads the type of `request` at run time,
# and as text it could not find Request, which is imported inside create_app.
import io
import time
import wave

import numpy as np

from p01_phoneline.io import int16_to_float, to_mono
from p01_phoneline.resample import resample_to
from p07_wakeword import RATE_HZ
from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL, Scorer

MAX_BODY_BYTES = 400_000               # 1 s of 48 kHz stereo is 192 kB
MAX_SECONDS = 1.05
MIN_SECONDS = 0.1
RATES_HZ = (8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000)
HOST, PORT = "127.0.0.1", 8007


class BadAudio(ValueError):
    """The request is not a WAV we accept. The message is safe to send back."""


def decode_wav(body: bytes) -> np.ndarray:
    """WAV bytes -> mono float32 at 16 kHz. 16 kHz mono passes through bit for bit."""
    try:
        with wave.open(io.BytesIO(body)) as wav:
            rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
            data = wav.readframes(int(MAX_SECONDS * max(RATES_HZ)) + 1)
    except (wave.Error, EOFError) as error:
        raise BadAudio("the body is not a PCM WAV file") from error
    if width != 2 or channels not in (1, 2):
        raise BadAudio("send 16-bit audio with one or two channels")
    if rate not in RATES_HZ:
        raise BadAudio(f"sample rate {rate} Hz is not supported")
    x = to_mono(int16_to_float(np.frombuffer(data, "<i2").reshape(-1, channels).squeeze()))
    if not MIN_SECONDS <= len(x) / rate <= MAX_SECONDS:
        raise BadAudio(f"send between {MIN_SECONDS} and 1 second of audio")
    return x if rate == RATE_HZ else resample_to(x, rate, RATE_HZ).astype(np.float32)


def create_app(engine: str = "onnx"):
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI(title="Cradlelog wake word")
    commands, wake = Scorer(COMMAND_MODEL, engine), Scorer(WAKE_MODEL, engine)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "engine": engine}

    async def limited_body(request: Request) -> bytes:
        body = bytearray()
        async for part in request.stream():
            body += part
            if len(body) > MAX_BODY_BYTES:
                raise HTTPException(413, f"the body is over {MAX_BODY_BYTES} bytes")
        return bytes(body)

    @app.post("/classify")
    async def classify(request: Request) -> dict:
        body = await limited_body(request)
        start = time.perf_counter()
        try:
            x = decode_wav(body)
        except BadAudio as error:
            raise HTTPException(400, str(error)) from error
        label, probability = commands.classify(x)
        return {"label": label, "probability": round(probability, 4), "wake_probability": round(wake.wake_score(x), 4),
                "milliseconds": round((time.perf_counter() - start) * 1e3, 2)}

    return app


def run_serve(args) -> None:
    import uvicorn

    uvicorn.run(create_app("int8" if args.int8 else "onnx"), host=args.host, port=args.port, log_level=args.log_level)
