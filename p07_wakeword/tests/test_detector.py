"""Ring buffer, smoothing, refractory period, and live equals offline."""
import numpy as np

from p07_wakeword.detector import (DetectorConfig, RingBuffer, StreamingDetector, find_triggers, smooth_scores,
                                   step_time_s)


def test_ring_buffer_equals_plain_slicing():
    rng, x = np.random.default_rng(0), np.random.default_rng(1).normal(size=70_000).astype(np.float32)
    buffer, at = RingBuffer(), 0
    while at < len(x):
        n = int(rng.integers(1, 20_000))                    # also blocks longer than the buffer
        buffer.push(x[at:at + n])
        at = min(at + n, len(x))
        if at >= 16_000:
            assert np.array_equal(buffer.last_second(), x[at - 16_000:at])


def test_smoothing_by_hand():
    assert np.allclose(smooth_scores(np.array([0, 3, 6, 9.0]), 3), [0, 1.5, 3, 6])


def test_refractory_period_gives_one_trigger_per_word():
    scores = np.zeros(60)
    scores[10:18] = scores[40:48] = 1.0
    assert find_triggers(scores, 0.5, 10).tolist() == [10, 40]
    assert len(find_triggers(scores, 0.5, 0)) == 16


def test_live_detector_equals_offline_scoring():
    """Any block size, same triggers as scoring the whole recording at once."""
    x = np.abs(np.random.default_rng(0).normal(0, 0.2, 16_000 * 12)).astype(np.float32)
    x[50_000:60_000] += 0.6
    x[120_000:128_000] += 0.7
    config = DetectorConfig(threshold=0.45)
    raw = np.array([x[s:s + 16_000].mean() for s in range(0, len(x) - 16_000 + 1, config.stride_samples)])
    offline = step_time_s(find_triggers(smooth_scores(raw, 3), 0.45, config.refractory_steps), config)
    assert len(offline) >= 2
    for block in (160, 777, 1_600, 50_000):
        live = StreamingDetector(lambda w: float(w.mean()), config)
        fired = [t for s in range(0, len(x), block) for t in live.push(x[s:s + block])]
        assert len(fired) == len(offline)
        assert np.allclose(live.scores, smooth_scores(raw, 3), atol=1e-6)
