"""Counting hits, misses and false accepts, the threshold rule, and the test streams."""
import numpy as np
import pytest

from p07_wakeword.data import split_files
from p07_wakeword.streams import PEAK, build_stream, marvin_stream
from p07_wakeword.wake_eval import choose_threshold, judge, poisson_interval


def test_judge_by_hand():
    words = [(10.0, "a"), (20.0, "b"), (30.0, "c")]
    outcome = judge(np.array([5.0, 10.9, 11.95, 22.5, 30.8]), words)
    assert (outcome.hits, outcome.misses, outcome.false_accepts) == (2, 1, 3)     # early, double, late
    assert outcome.missed == ["b"] and np.allclose(outcome.delays_s, [0.9, 0.8])


def test_poisson_interval():
    low, high = poisson_interval(0, 1.0)
    assert low == 0.0 and abs(high - 3.689) < 0.001
    low, high = poisson_interval(10, 2.0)
    assert abs(low - 4.795 / 2) < 0.001 and abs(high - 18.390 / 2) < 0.001


def test_threshold_rule():
    grid = np.array([0.1, 0.5, 0.9, 0.99])
    assert choose_threshold(np.array([50, 9, 2, 0]), 2.0, 1.0, grid) == (0.9, True)
    assert choose_threshold(np.array([50, 1, 5, 0]), 2.0, 1.0, grid) == (0.99, True)     # must hold above it too
    assert choose_threshold(np.array([50, 9, 8, 7]), 2.0, 1.0, grid) == (0.99, False)


@pytest.mark.parametrize("name", ["nursery-words", "household"])
def test_streams_repeat_and_never_say_the_wake_word(speech, name):
    a, b = (build_stream(name, "test", 1.0) for _ in range(2))
    assert np.array_equal(a.x, b.x) and a.words == b.words and len(a.x) == 960_000
    assert a.words and not any("marvin" in n for _, n in a.words)
    allowed = {n for files in split_files()["test"].values() for n in files}
    assert all(n in allowed for _, n in a.words)
    dev = build_stream(name, "dev", 1.0)
    assert not {n for _, n in dev.words} & allowed and not np.array_equal(dev.x, a.x)


def test_marvin_stream_holds_every_test_clip_once(speech):
    stream = marvin_stream("test", None)
    assert sorted(n for _, n in stream.words) == sorted(split_files()["test"]["marvin"])


def test_words_in_the_miss_test_do_not_clip_and_reach_the_asked_level(speech):
    """The first version raised the word over a loud baby and clipped 83% of the words at 20 dB."""
    for snr_db in (20.0, 10.0, 0.0):
        noisy = marvin_stream("test", snr_db)
        clipped = sum(np.mean(np.abs(noisy.x[int(t * 16_000):][:16_000]) >= PEAK) > 0.001 for t, _ in noisy.words)
        assert clipped <= 0.02 * len(noisy.words)
    noisy, levels = marvin_stream("test", 20.0), []
    for t, _ in noisy.words[:50]:
        at = int(round(t * 16_000))
        levels.append(20 * np.log10(np.sqrt(np.mean(noisy.x[at:at + 16_000] ** 2))))
    assert abs(np.median(levels) - -25.0) < 0.3


def test_talk_hours_do_not_repeat(speech):
    first, second = build_stream("talk", "test", 1.0, 0), build_stream("talk", "test", 1.0, 1)
    joined = build_stream("talk", "test", 2.0, 0)
    assert np.array_equal(np.concatenate([first.x, second.x]), joined.x)
