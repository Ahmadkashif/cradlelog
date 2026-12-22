"""The spec's acceptance numbers, checked on the trained models. The published test set is used as is."""
import numpy as np
import pytest

from p07_wakeword.data import official_test
from p07_wakeword.evaluate import confusion_matrix, per_class, test_probabilities as probabilities_for
from p07_wakeword.latency import measure
from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL, Scorer

PAPER_BASELINE, TARGET, INT8_LOSS, LATENCY_MS = 0.882, 0.93, 0.01, 10.0


@pytest.fixture(scope="module")
def accuracy(trained):
    truth = official_test()[1]
    return {e: float((probabilities_for(Scorer(COMMAND_MODEL, e, 8)).argmax(1) == truth).mean())
            for e in ("torch", "onnx", "int8")}


def test_beats_the_paper_baseline(accuracy):
    assert accuracy["torch"] >= PAPER_BASELINE


def test_reaches_the_target(accuracy):
    assert accuracy["torch"] >= TARGET


def test_int8_within_one_point(accuracy):
    assert accuracy["onnx"] == accuracy["torch"]
    assert abs(accuracy["int8"] - accuracy["onnx"]) <= INT8_LOSS


def test_onnx_logits_match_pytorch(trained):
    x = np.random.default_rng(0).normal(size=(64, 1, 40, 51)).astype(np.float32)
    for name in (COMMAND_MODEL, WAKE_MODEL):
        assert np.abs(Scorer(name, "torch").logits(x) - Scorer(name, "onnx").logits(x)).max() < 1e-4


@pytest.mark.slow
def test_window_latency(trained):
    assert measure(WAKE_MODEL, "int8", 1, runs=300)["p95_ms"] < LATENCY_MS


def test_per_class_by_hand():
    truth, guess = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1])
    table = per_class(confusion_matrix(truth, guess, 2))
    assert np.allclose(table[0], [1.0, 2 / 3, 0.8]) and np.allclose(table[1], [0.5, 1.0, 2 / 3])
