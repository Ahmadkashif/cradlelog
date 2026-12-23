"""Who may hear what: splits, sampling, augmentation."""
import numpy as np
import torch

from p07_wakeword import COMMAND_LABELS, KEYWORDS
from p07_wakeword.augment import MAX_SHIFT_SAMPLES, mix_at_snr, rms, shift, spec_augment
from p07_wakeword.data import (background_noise, command_items, nursery_files, official_test, speaker_of, split_files,
                               wake_items)


def test_no_speaker_is_in_two_splits(speech):
    speakers = {s: {speaker_of(n) for files in words.values() for n in files} for s, words in split_files().items()}
    assert not speakers["train"] & speakers["test"]
    assert not speakers["val"] & speakers["test"]
    assert not speakers["train"] & speakers["val"]


def test_split_sizes_match_the_official_lists(speech):
    sizes = {s: sum(map(len, words.values())) for s, words in split_files().items()}
    assert sizes == {"train": 84_843, "val": 9_981, "test": 11_005}
    assert len(official_test()[0]) == 4_890


def test_command_items_use_their_own_split_and_ten_percent_extras(speech):
    names, labels = command_items("train", 3)
    allowed = {n for files in split_files()["train"].values() for n in files}
    assert all(n in allowed for n in names if n)
    counts = np.bincount(labels)
    assert counts[10] == counts[11] == round(0.1 * counts[:10].sum())
    assert all(n.split("/")[0] == KEYWORDS[c] for n, c in zip(names, labels) if c < 10)
    assert not any(n.split("/")[0] in KEYWORDS for n, c in zip(names, labels) if COMMAND_LABELS[c] == "_unknown_")


def test_wake_labels(speech):
    names, labels = wake_items("val")
    assert all((n.startswith("marvin/")) == bool(c) for n, c in zip(names, labels))


def test_nursery_and_background_noise_are_split(speech):
    dev, test = ({r["src_file"] for r in nursery_files(p)} for p in ("dev", "test"))
    assert dev and test and not dev & test
    for name, x in background_noise("dev").items():
        assert len(x) > 3.9 * len(background_noise("test")[name])


def test_mix_reaches_the_asked_snr():
    rng = np.random.default_rng(0)
    speech, noise = rng.normal(0, 0.05, 16_000), rng.normal(0, 0.3, 16_000)
    mixed = mix_at_snr(speech, noise, 10.0)
    assert abs(20 * np.log10(rms(speech) / rms(mixed - speech)) - 10.0) < 0.01


def test_shift_moves_and_fills_with_zeros():
    x = np.arange(1.0, 6.0)
    assert shift(x, 2).tolist() == [0, 0, 1, 2, 3] and shift(x, -2).tolist() == [3, 4, 5, 0, 0]
    assert shift(x, 0).tolist() == x.tolist() and MAX_SHIFT_SAMPLES == 1_600


def test_spec_augment_masks_whole_strips_within_limits():
    batch = torch.ones(200, 1, 40, 51)
    out = spec_augment(batch, torch.Generator().manual_seed(0))[:, 0]
    bands, frames = (out.sum(2) == 0).sum(1), (out.sum(1) == 0).sum(1)
    assert bands.max() <= 12 and frames.max() <= 20 and bands.max() > 0 and frames.max() > 0
    assert torch.equal(batch, torch.ones_like(batch))
