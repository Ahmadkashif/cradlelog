"""Export to ONNX, shrink to int8, and prove that nothing important changed.

What it is: PyTorch -> model.onnx (32-bit floats) -> model.int8.onnx (8-bit
integers). Static quantization watches real training clips to learn the range
of every layer, then rounds to 256 steps.

Why it exists: a server or a small device should not need PyTorch. int8 makes
the file smaller and can make it faster, but it is a lossy step, so accuracy is
measured again. This CPU has AVX2 without VNNI, where 8-bit products can
overflow, so weights use 7 bits (reduce_range).
Deck slides: "ONNX parity", "int8".
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np

from p07_wakeword import MODEL_DIR, N_BANDS, N_FRAMES, SEED
from p07_wakeword.cache import compute, load_copy
from p07_wakeword.frontend import Normalizer
from p07_wakeword.runtime import Scorer
from p07_wakeword.train import to_tensor

CALIBRATION_CLIPS = 256
OPSET = 17


def export_onnx(name: str) -> Path:
    import torch
    from p07_wakeword.models import build_model

    folder = MODEL_DIR / name
    meta = json.loads((folder / "meta.json").read_text())
    model = build_model(meta["config"]["model"], len(meta["labels"]), meta["config"]["width"])
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    model.eval()
    path = folder / "model.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # the older exporter is deprecated but needs no extra package
        torch.onnx.export(model, (torch.zeros(1, 1, N_BANDS, N_FRAMES),), str(path), dynamo=False, opset_version=OPSET,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "clips"}, "logits": {0: "clips"}})
    return path


def calibration_inputs(task: str, normalizer: Normalizer, count: int, fault: str = "none") -> np.ndarray:
    """Training clips, never test clips. The fault uses background noise only, so word ranges are never seen."""
    if fault == "bad-calibration":
        db = compute([""] * count, "clean", SEED)
    else:
        db = load_copy(task, "shift-noise", 0)[0]
        db = db[np.random.default_rng(SEED).choice(len(db), count, replace=False)]
    return to_tensor(db, normalizer).numpy()


# [S21] watch real clips, learn each layer's range, round to 8 bits
def quantize(name: str, method: str = "static", per_channel: bool = True, reduce_range: bool = True,
             count: int = CALIBRATION_CLIPS, fault: str = "none", suffix: str = "int8") -> Path:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static

    folder = MODEL_DIR / name
    source, target = folder / "model.onnx", folder / f"model.{suffix}.onnx"
    logging.getLogger().setLevel(logging.ERROR)
    if method == "dynamic":
        quantize_dynamic(source, target, per_channel=per_channel, reduce_range=reduce_range)
        return target
    meta = json.loads((folder / "meta.json").read_text())
    clips = calibration_inputs(meta["config"]["task"], Normalizer.from_json(meta["normalizer"]), count, fault)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rows = iter(clips)

        def get_next(self):
            row = next(self.rows, None)
            return None if row is None else {"input": row[None]}

    quantize_static(source, target, Reader(), quant_format=QuantFormat.QDQ, per_channel=per_channel,
                    reduce_range=reduce_range, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    return target


# [S20] same input, two engines: how far apart are the answers?
def largest_gap(name: str, first: str, second: str, pictures_db: np.ndarray) -> float:
    """Largest difference between two engines over every logit of every clip."""
    a, b = (Scorer(name, engine).from_db(pictures_db) for engine in (first, second))
    return float(np.abs(a - b).max())


def same_answers(name: str, first: str, second: str, pictures_db: np.ndarray) -> float:
    """Share of clips on which two engines pick the same class."""
    a, b = (Scorer(name, engine).from_db(pictures_db).argmax(1) for engine in (first, second))
    return float(np.mean(a == b))
