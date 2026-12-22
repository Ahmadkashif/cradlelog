"""Shared checks: skip with a clear message when data or trained models are missing."""
import pytest

from p07_wakeword import MODEL_DIR
from p07_wakeword.data import SPEECH_DIR
from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL


@pytest.fixture(scope="session")
def speech():
    if not SPEECH_DIR.exists():
        pytest.skip("Speech Commands v0.02 is not in ./data")


@pytest.fixture(scope="session")
def trained(speech):
    if not all((MODEL_DIR / name / "model.int8.onnx").exists() for name in (COMMAND_MODEL, WAKE_MODEL)):
        pytest.skip("models are not trained and exported yet")
