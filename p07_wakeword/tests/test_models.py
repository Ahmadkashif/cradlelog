"""Network shapes and sizes, and the first check of any trainer: can it memorize one small batch?"""
import json

import numpy as np
import pytest
import torch

from p07_wakeword.models import DSCNN, MODELS, build_model, count_multiplies, count_parameters, receptive_field
from p07_wakeword.train import class_weights, epoch_order


@pytest.mark.parametrize("name", MODELS)
def test_shape_size_and_field(name):
    model = build_model(name, 12)
    assert model(torch.zeros(3, 1, 40, 51)).shape == (3, 12)
    assert count_parameters(model) < 30_000 and count_multiplies(model) < 12e6
    bands, frames = receptive_field(model)
    assert 10 < bands <= 40 and 10 < frames <= 51


def test_receptive_field_matches_gradients():
    """Ask the network itself: which input cells change one value in the middle?"""
    body = DSCNN(12).eval().body
    x = torch.randn(1, 1, 80, 101, requires_grad=True)
    out = body(x)
    out[0, :, out.shape[2] // 2, out.shape[3] // 2].sum().backward()
    touched = x.grad[0, 0].abs() > 0
    size = tuple(int(np.ptp(np.flatnonzero(touched.any(1 - axis).numpy()))) + 1 for axis in (0, 1))
    assert size == receptive_field(DSCNN(12))


@pytest.mark.parametrize("name", MODELS)
def test_memorizes_one_batch(name):
    torch.manual_seed(0)
    x, y = torch.randn(12, 1, 40, 51), torch.arange(12)
    model = build_model(name, 12, 24)          # narrower, so the check takes seconds
    optimizer = torch.optim.AdamW(model.parameters(), 1e-2)
    for _ in range(80):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


def test_balancing():
    labels = np.array([0] * 90 + [1] * 10)
    weights = class_weights(labels, 2)
    assert abs(float(weights[1] / weights[0]) - 9.0) < 1e-5
    picked = labels[epoch_order(labels.repeat(50), "sampler", np.random.default_rng(0)) // 50]
    assert 0.45 < picked.mean() < 0.55


def test_a_paused_run_ends_with_the_same_weights(tmp_path, monkeypatch):
    """Two epochs in one go, and one epoch + resume, must give the same network."""
    from p07_wakeword import train as trainer
    from p07_wakeword.frontend import Normalizer

    rng = np.random.default_rng(0)
    copies = [(rng.normal(0, 1, (64, 40, 51)).astype(np.float16), rng.integers(0, 12, 64)) for _ in range(2)]
    monkeypatch.setattr(trainer, "load_copy", lambda task, version, copy: copies[copy])
    monkeypatch.setattr(trainer, "load_validation", lambda task: copies[0])
    monkeypatch.setattr(trainer, "training_normalizer", lambda task: Normalizer(np.zeros(40, np.float32), np.ones(40, np.float32)))
    monkeypatch.setattr(trainer, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(trainer, "OUTPUT_DIR", tmp_path)
    results = {}
    for name, minutes in (("whole", 9.0), ("paused", 0.0)):
        config = trainer.TrainConfig(name, width=16, batch=16, epochs=2, minutes=minutes, threads=1)
        trainer.train(config)
        if name == "paused":
            assert not (tmp_path / "history_paused.json").exists()
            assert len(trainer.train(config)["history"]) == 2
        results[name] = [h["loss"] for h in json.loads((tmp_path / f"history_{name}.json").read_text())["history"]]
    assert results["whole"] == results["paused"]
