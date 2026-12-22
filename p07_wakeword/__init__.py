"""P7 Wake Word on a CPU (Cradlelog): hands-free logging for infant-room teachers.

What it is: two tiny networks that read one second of sound. The wake model
answers "was that marvin?". The command model names one of 12 classes. Around
them: training, a false-accept test in nursery noise, int8 export, a web
service and a live microphone loop.

Why it exists in a voice agent: something small must listen all day so the big
models can sleep. Its false accepts per hour decide whether people leave it on.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
WORK_DIR = DATA_DIR / "p07_wakeword"        # caches, models and recordings: never committed
MODEL_DIR = WORK_DIR / "models"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

RATE_HZ = 16_000
WINDOW_SAMPLES = 16_000                     # the models always read exactly 1 s
N_FFT = 400                                 # 25 ms
HOP = 320                                   # 20 ms
N_BANDS = 40
N_FRAMES = WINDOW_SAMPLES // HOP + 1        # 51
SEED = 0

KEYWORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
UNKNOWN, SILENCE = "_unknown_", "_silence_"
COMMAND_LABELS = (*KEYWORDS, UNKNOWN, SILENCE)
WAKE_WORD = "marvin"
WAKE_LABELS = ("other", WAKE_WORD)
LABELS = {"commands": COMMAND_LABELS, "wake": WAKE_LABELS}
