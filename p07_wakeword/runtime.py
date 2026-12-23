"""Load a trained model and score windows, with PyTorch or ONNX Runtime.

What it is: one Scorer class for all engines. It owns the labels and the
training statistics, so nobody can score a window with the wrong ones.
Why it exists: the demo, the web service, the microphone loop and the
false-accept test must all run the same model in the same way.
"""
from __future__ import annotations

import json
from multiprocessing import get_context

import numpy as np

from p07_wakeword import MODEL_DIR, WINDOW_SAMPLES
from p07_wakeword.frontend import Normalizer, features_db, model_input

ENGINES = ("torch", "onnx", "int8")
FILES = {"torch": "model.pt", "onnx": "model.onnx", "int8": "model.int8.onnx"}
COMMAND_MODEL, WAKE_MODEL = "commands_shift-noise", "wake"      # the command model won `choose`
WORKERS = 8


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


class Scorer:
    def __init__(self, name: str, engine: str = "onnx", threads: int = 1):
        folder = MODEL_DIR / name
        if not (folder / FILES[engine]).exists():
            raise FileNotFoundError(f"model {name!r} has no {FILES[engine]}. Train it, then run export.")
        self.meta = json.loads((folder / "meta.json").read_text())
        self.name, self.engine, self.labels = name, engine, tuple(self.meta["labels"])
        self.normalizer = Normalizer.from_json(self.meta["normalizer"])
        self._run = self._load_torch(folder, threads) if engine == "torch" else self._load_onnx(folder, threads)

    def _load_torch(self, folder, threads: int):
        import torch
        from p07_wakeword.models import build_model

        torch.set_num_threads(threads)
        config = self.meta["config"]
        model = build_model(config["model"], len(self.labels), config["width"])
        model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
        model.eval()

        def run(x: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                return model(torch.from_numpy(x)).numpy()
        return run

    def _load_onnx(self, folder, threads: int):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        session = ort.InferenceSession(str(folder / FILES[self.engine]), options, providers=["CPUExecutionProvider"])
        return lambda x: session.run(None, {"input": x})[0]

    def logits(self, inputs: np.ndarray) -> np.ndarray:
        """inputs: clips x 1 x 40 x 51, already normalized."""
        return self._run(inputs.astype(np.float32))

    def probabilities(self, window: np.ndarray, fault: str = "none") -> np.ndarray:
        return softmax(self.logits(model_input(window, self.normalizer, fault)[None]))[0]

    def classify(self, window: np.ndarray) -> tuple[str, float]:
        p = self.probabilities(window)
        return self.labels[int(p.argmax())], float(p.max())

    def wake_score(self, window: np.ndarray, fault: str = "none") -> float:
        return float(self.probabilities(window, fault)[1])

    def from_db(self, db: np.ndarray, fault: str = "none", batch: int = 256) -> np.ndarray:
        """Logits for many cached pictures (clips x 40 x 51, dB)."""
        out = []
        for i in range(0, len(db), batch):
            x = np.stack([self.normalizer(d.astype(np.float32), fault) for d in db[i:i + batch]])[:, None]
            out.append(self.logits(x))
        return np.concatenate(out)


_STREAM: np.ndarray | None = None


def _score_part(job: tuple) -> np.ndarray:
    name, engine, starts, fault = job
    scorer = Scorer(name, engine)
    out = []
    for i in range(0, len(starts), 128):
        x = np.stack([model_input(_STREAM[s:s + WINDOW_SAMPLES], scorer.normalizer, fault) for s in starts[i:i + 128]])
        out.append(softmax(scorer.logits(x))[:, 1])
    return np.concatenate(out)


def score_stream(name: str, x: np.ndarray, stride_samples: int, engine: str = "onnx",
                 fault: str = "none", workers: int = WORKERS) -> np.ndarray:
    """Wake score of every window in a long recording, spread over processes. Forked, so the audio is shared."""
    global _STREAM
    _STREAM = x
    starts = np.arange(0, len(x) - WINDOW_SAMPLES + 1, stride_samples)
    jobs = [(name, engine, part, fault) for part in np.array_split(starts, workers * 4) if len(part)]
    with get_context("fork").Pool(workers) as pool:
        return np.concatenate(pool.map(_score_part, jobs, chunksize=1))
