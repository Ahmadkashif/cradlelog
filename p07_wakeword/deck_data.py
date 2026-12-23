"""Export the small real arrays that the deck's live widgets draw.

What it is: one command, deck-data, that writes outputs/deck_data.js.
Why it exists: the sliders in the deck move over measured data, not made-up
curves. Every picture is a Speech Commands clip (CC BY 4.0). Nothing here is
made from ESC-50 audio except counts and scores.
Deck slides: every slide with a widget.
"""
from __future__ import annotations

import json

import numpy as np

from p02_features.console import kv, short_path
from p07_wakeword import MODEL_DIR, OUTPUT_DIR, RATE_HZ, SEED, WAKE_WORD
from p07_wakeword.data import background_noise, read_speech, split_files
from p07_wakeword.detector import DetectorConfig
from p07_wakeword.frontend import features_db, fit_window
from p07_wakeword.models import MODELS, build_model, count_multiplies, count_parameters, receptive_field
from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL, score_stream
from p07_wakeword.streams import room_floor

PICTURE_WORD = "go"
WIDTHS = (16, 32, 48, 64, 96)
N_WEIGHTS = 64


def picture(x: np.ndarray) -> list:
    return features_db(fit_window(x)).round(0).astype(int).tolist()


def pictures() -> dict:
    """One clean training clip and one background noise, so the deck can mix, shift and mask by itself."""
    name = split_files()["train"][PICTURE_WORD][0]
    x, noise = fit_window(read_speech(name)), background_noise("dev")["running_tap"][:RATE_HZ]
    return {"clip": name, "speech": picture(x), "noise": picture(noise),
            "speech_rms_db": round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)))), 1),
            "noise_rms_db": round(float(20 * np.log10(np.sqrt(np.mean(noise ** 2)))), 1)}


def sizes() -> list[dict]:
    rows = []
    for name in MODELS:
        for width in WIDTHS:
            model = build_model(name, 12, width)
            rows.append({"model": name, "width": width, "parameters": count_parameters(model),
                         "multiplies": count_multiplies(model), "field": receptive_field(model)})
    return rows


def sliding_scores() -> dict:
    """Raw wake scores while three words go by: marvin, go, marvin."""
    words = split_files()["test"]
    x = room_floor(8 * RATE_HZ, np.random.default_rng(SEED))
    said = [(1.0, words[WAKE_WORD][0]), (3.5, words["go"][0]), (5.5, words[WAKE_WORD][1])]
    for at_s, name in said:
        start = int(at_s * RATE_HZ)
        x[start:start + RATE_HZ] += fit_window(read_speech(name))
    raw = score_stream(WAKE_MODEL, x.astype(np.float32), DetectorConfig().stride_samples, workers=2)
    return {"said": said, "raw": raw.round(4).tolist()}


def some_weights() -> list[float]:
    """Real weights of one pointwise layer, to round to 8 bits and fewer."""
    import torch

    state = torch.load(MODEL_DIR / COMMAND_MODEL / "model.pt", weights_only=True)
    pointwise = [v for v in state.values() if v.ndim == 4 and v.shape[2:] == (1, 1)][0]
    return pointwise[:, 0, 0, 0][:N_WEIGHTS].numpy().round(5).tolist()


def run_deck_data(args) -> None:
    data = {"pictures": pictures(), "sizes": sizes(), "sliding": sliding_scores(), "weights": some_weights()}
    for key, file in (("det", "det.json"), ("wake", "wake_test.json"), ("miss", "miss_test.json"), ("latency", "latency.json")):
        if (OUTPUT_DIR / file).exists():
            data[key] = json.loads((OUTPUT_DIR / file).read_text())
    path = OUTPUT_DIR / "deck_data.js"
    path.write_text("window.P07 = " + json.dumps(data, separators=(",", ":")) + ";\n")
    kv("saved " + short_path(path), path.stat().st_size / 1e3, "kB")
