"""Every command parses, faults in the CLI and the library agree, and the logbook writes one line."""
import subprocess
import sys
from datetime import datetime

import numpy as np
import pytest

from p07_wakeword import __main__ as cli
from p07_wakeword import faults
from p07_wakeword.logbook import DEFAULT_MAP, Assistant, parse_map
from p07_wakeword.listen import BlockResampler


@pytest.mark.parametrize("name", list(cli.ALL_RUNS))
def test_every_quoted_command_parses(name):
    args = cli.build_parser().parse_args(cli.ALL_RUNS[name])
    assert callable(cli.handler_for(args.command))


def test_fault_lists_match():
    assert cli.EVAL_FAULTS == faults.EVAL_FAULTS and cli.WAKE_FAULTS == faults.WAKE_FAULTS
    assert set(faults.EVAL_FAULTS + faults.WAKE_FAULTS + faults.EXPORT_FAULTS) == set(faults.FAULTS)


def test_wrong_rate_stretches_the_word():
    x = np.sin(2 * np.pi * 900 * np.arange(16_000) / 16_000).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(faults.read_at_wrong_rate(x)))
    assert abs(int(spectrum.argmax()) - 300) <= 1


def test_map():
    assert parse_map(None) == DEFAULT_MAP and parse_map(["go=bottle given"]) == {"go": "bottle given"}
    for bad in (["bottle=x"], ["go"]):
        with pytest.raises(ValueError):
            parse_map(bad)


def test_block_resampler_has_no_seams():
    rate = 48_000
    x = np.sin(2 * np.pi * 440 * np.arange(rate * 2) / rate).astype(np.float32)
    convert = BlockResampler(rate)
    y = np.concatenate([convert(b) for b in x.reshape(-1, convert.block)])
    middle, delay = y[8_000:24_000], 3_200
    expected = np.sin(2 * np.pi * 440 * (np.arange(8_000, 24_000) - delay) / 16_000)
    assert np.abs(middle - expected).max() < 0.01


def test_marvin_go_logs_one_feed(trained, tmp_path):
    from p07_wakeword.demo import scene
    from p07_wakeword.data import read_speech, split_files
    from p07_wakeword.detector import DetectorConfig
    from p07_wakeword.frontend import fit_window
    from p07_wakeword.runtime import COMMAND_MODEL, WAKE_MODEL, Scorer
    from p07_wakeword.samples import middle_clip

    wake, commands, words = Scorer(WAKE_MODEL), Scorer(COMMAND_MODEL), split_files()["test"]
    marvin = middle_clip(list(words["marvin"][:41]), lambda n: wake.wake_score(fit_window(read_speech(n))))
    go = middle_clip(list(words["go"][:41]), lambda n: commands.probabilities(fit_window(read_speech(n)))[9])
    assistant = Assistant(wake, commands, DetectorConfig(0.5), clock=lambda: datetime(2026, 1, 1, 10, 42), log_path=tmp_path / "log.txt")
    assistant.push(scene(fit_window(read_speech(marvin)), fit_window(read_speech(go))))
    assert (tmp_path / "log.txt").read_text() == "feed logged 10:42\n"


def test_the_service_needs_no_pytorch():
    """The Docker image has no torch, so importing the service must not pull it in."""
    code = "import sys, p07_wakeword.service, p07_wakeword.__main__ as m; m.handler_for('serve'); sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
