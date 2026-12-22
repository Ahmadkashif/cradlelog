"""Train/serve skew: three callers, one set of numbers, bit for bit."""
import numpy as np
import pytest

from p07_wakeword import cache
from p07_wakeword.data import SPEECH_DIR, read_speech, split_files
from p07_wakeword.detector import RingBuffer
from p07_wakeword.frontend import Normalizer, features_db, fit_window, model_input
from p07_wakeword.service import decode_wav

NORMALIZER = Normalizer(np.linspace(-60, -20, 40).astype(np.float32), np.full(40, 12.0, np.float32))


def clip_names(speech_split):
    full_length = [n for w in ("go", "marvin", "yes") for n in speech_split[w][:20] if len(read_speech(n)) == 16_000]
    return full_length[:20]


def test_training_service_and_stream_agree_exactly(speech):
    names = clip_names(split_files()["test"])
    assert len(names) == 20
    for name in names:
        training = features_db(cache.sound_for(name, np.random.default_rng(0)))
        served = features_db(fit_window(decode_wav((SPEECH_DIR / name).read_bytes())))
        buffer = RingBuffer()
        x = read_speech(name)
        buffer.push(np.ones(12_345, np.float32))            # old sound that must be gone afterwards
        for start in range(0, len(x), 700):                 # block size that does not divide the window
            buffer.push(x[start:start + 700])
        streamed = features_db(buffer.last_second())
        assert np.array_equal(training, served) and np.array_equal(training, streamed)
        assert np.array_equal(model_input(x, NORMALIZER)[0], NORMALIZER(training))


@pytest.mark.parametrize("fault", ["skew-scale", "skew-norm"])
def test_skew_faults_change_the_input(fault):
    x = np.random.default_rng(0).normal(0, 0.1, 16_000).astype(np.float32)
    assert np.abs(model_input(x, NORMALIZER) - model_input(x, NORMALIZER, fault)).max() > 0.1


def test_shape_padding_and_silence():
    assert features_db(fit_window(np.ones(100))).shape == (40, 51)
    assert np.isfinite(model_input(np.zeros(16_000), NORMALIZER)).all()


def test_normalizer_gives_zero_mean_unit_spread_and_survives_json():
    db = np.random.default_rng(1).normal(-40, 9, (50, 40, 51))
    normalizer = Normalizer.fit(db)
    z = np.stack([normalizer(d) for d in db])
    assert np.abs(z.mean(axis=(0, 2))).max() < 1e-3 and np.abs(z.std(axis=(0, 2)) - 1).max() < 1e-3
    assert np.array_equal(Normalizer.from_json(normalizer.to_json()).mean, normalizer.mean)
