"""The web service: right answers for good requests, clear refusals for bad ones."""
import io
import wave

import numpy as np
import pytest

from p07_wakeword.data import SPEECH_DIR, split_files
from p07_wakeword.service import MAX_BODY_BYTES, BadAudio, decode_wav


def wav_bytes(seconds=1.0, rate=16_000, channels=1, width=2):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(b"\0" * int(seconds * rate) * channels * width)
    return out.getvalue()


@pytest.mark.parametrize("body", [b"", b"hello", wav_bytes()[:30], wav_bytes(2.0), wav_bytes(0.05), wav_bytes(width=1),
                                  wav_bytes(channels=4), wav_bytes(rate=11_111)])
def test_bad_audio_is_refused(body):
    with pytest.raises(BadAudio):
        decode_wav(body)


@pytest.mark.parametrize("rate,channels", [(16_000, 2), (48_000, 1), (44_100, 2), (8_000, 1)])
def test_other_rates_and_stereo_become_one_second_at_16_khz(rate, channels):
    assert decode_wav(wav_bytes(1.0, rate, channels)).shape == (16_000,)


@pytest.fixture(scope="module")
def client(trained):
    from fastapi.testclient import TestClient
    from p07_wakeword.service import create_app

    return TestClient(create_app())


def test_routes(client):
    assert client.get("/healthz").json()["status"] == "ok"
    right = 0
    for name in split_files()["test"]["go"][:20]:
        answer = client.post("/classify", content=(SPEECH_DIR / name).read_bytes())
        assert answer.status_code == 200
        right += answer.json()["label"] == "go"
    assert right >= 14
    assert client.post("/classify", content=b"not audio").status_code == 400
    assert client.post("/classify", content=b"0" * (MAX_BODY_BYTES + 1)).status_code == 413


@pytest.mark.slow
def test_round_trip_under_100_ms(client):
    import time
    body, ms = (SPEECH_DIR / split_files()["test"]["go"][0]).read_bytes(), []
    for _ in range(60):
        start = time.perf_counter()
        client.post("/classify", content=body)
        ms.append((time.perf_counter() - start) * 1e3)
    assert np.percentile(ms[10:], 95) < 100


class StubScorer:
    """Stands in for a trained model, so the HTTP layer is tested on a fresh clone too."""

    def __init__(self, name, engine):
        pass

    def classify(self, x):
        return "go", 0.9

    def wake_score(self, x):
        return 0.1


def test_the_route_works_without_trained_models(monkeypatch):
    """The first Docker run answered 422 to every request. The tests above had been skipped: no models yet."""
    from fastapi.testclient import TestClient
    from p07_wakeword import service

    monkeypatch.setattr(service, "Scorer", StubScorer)
    client = TestClient(service.create_app())
    assert client.get("/healthz").status_code == 200
    answer = client.post("/classify", content=wav_bytes())
    assert answer.status_code == 200 and answer.json()["label"] == "go"
    assert client.post("/classify", content=b"hello").status_code == 400
