"""Train one network on the cached copies and keep the best validation checkpoint.

What it is: AdamW with a learning rate that rises quickly and then falls, one
cached copy per epoch, and a clock that stops the run at --minutes.

Why it exists: every run in the ablation goes through this one function, so the
runs differ only by the flag being tested. The checkpoint is chosen on
validation clips. The test set is never read here.
Deck slides: "Ablation", "Class imbalance".
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from p07_wakeword import LABELS, MODEL_DIR, OUTPUT_DIR, SEED
from p07_wakeword.augment import spec_augment
from p07_wakeword.cache import COPIES, load_copy, load_validation, training_normalizer
from p07_wakeword.frontend import Normalizer
from p07_wakeword.models import build_model, count_multiplies, count_parameters

BALANCES = ("none", "weighted", "sampler")
WEIGHT_DECAY = 1e-4
WARMUP_SHARE = 0.15


@dataclass
class TrainConfig:
    name: str
    task: str = "commands"
    model: str = "dscnn"
    width: int = 64
    augment: str = "all"
    balance: str = "none"
    epochs: int = 12
    minutes: float = 18.0
    lr: float = 4e-3
    batch: int = 128
    init: str = ""
    seed: int = SEED


def to_tensor(db: np.ndarray, normalizer: Normalizer) -> torch.Tensor:
    x = (db.astype(np.float32) - normalizer.mean[None, :, None]) / normalizer.std[None, :, None]
    return torch.from_numpy(x)[:, None]


# [S12] rare classes: give their mistakes more weight, or show them more often
def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes)
    return torch.tensor(len(labels) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)


def epoch_order(labels: np.ndarray, balance: str, rng: np.random.Generator) -> np.ndarray:
    if balance != "sampler":
        return rng.permutation(len(labels))
    weight = class_weights(labels, labels.max() + 1).numpy()[labels]
    return rng.choice(len(labels), len(labels), p=weight / weight.sum())


@torch.inference_mode()
def predict(model: nn.Module, x: torch.Tensor, batch: int = 512) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch].contiguous(memory_format=torch.channels_last))
                      for i in range(0, len(x), batch)])


def score(logits: torch.Tensor, labels: np.ndarray, task: str) -> float:
    """Commands: top-1 accuracy. Wake: average of the two per-class accuracies, since 'other' dominates."""
    correct = logits.argmax(1).numpy() == labels
    if task == "commands":
        return float(correct.mean())
    return float(np.mean([correct[labels == c].mean() for c in np.unique(labels)]))


def start_model(config: TrainConfig) -> nn.Module:
    model = build_model(config.model, len(LABELS[config.task]), config.width)
    if config.init:                    # transfer learning: keep the ears, replace the last layer
        state = torch.load(MODEL_DIR / config.init / "model.pt", weights_only=True)
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("head")}, strict=False)
    return model


def run_epoch(model, optimizer, schedule, loss_fn, x, y, order, config, generator) -> float:
    model.train()
    losses = []
    for i in range(0, len(order) - config.batch + 1, config.batch):
        pick = torch.from_numpy(order[i:i + config.batch])
        batch = x[pick]
        if config.augment == "all":
            batch = spec_augment(batch, generator)
        loss = loss_fn(model(batch.contiguous(memory_format=torch.channels_last)), y[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if schedule.last_epoch < schedule.total_steps - 1:
            schedule.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def train(config: TrainConfig) -> dict:
    torch.manual_seed(config.seed)
    rng, generator = np.random.default_rng(config.seed), torch.Generator().manual_seed(config.seed)
    normalizer = training_normalizer(config.task)
    x_val, y_val = load_validation(config.task)
    x_val = to_tensor(x_val, normalizer)
    model = start_model(config)
    print(f"{config.name}: {count_parameters(model):,} parameters, {count_multiplies(model) / 1e6:.1f} M multiply-adds")
    version = "clean" if config.augment == "none" else "shift-noise"
    steps = len(load_copy(config.task, version, 0)[1]) // config.batch * config.epochs
    optimizer = torch.optim.AdamW(model.parameters(), config.lr, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, config.lr, total_steps=steps + 1, pct_start=WARMUP_SHARE)
    history, best, started = [], -1.0, time.perf_counter()
    for epoch in range(config.epochs):
        db, labels = load_copy(config.task, version, epoch % COPIES[config.task])
        weights = class_weights(labels, len(LABELS[config.task])) if config.balance == "weighted" else None
        x, y = to_tensor(db, normalizer), torch.from_numpy(labels)
        loss = run_epoch(model, optimizer, schedule, nn.CrossEntropyLoss(weights), x, y,
                         epoch_order(labels, config.balance, rng), config, generator)
        value, minutes = score(predict(model, x_val), y_val, config.task), (time.perf_counter() - started) / 60
        history.append({"epoch": epoch + 1, "loss": loss, "val": value, "minutes": minutes})
        print(f"epoch {epoch + 1:2d}/{config.epochs}  loss {loss:.3f}  validation {100 * value:5.2f}%  "
              f"{minutes:5.1f} min", flush=True)
        if value > best:
            best = value
            save(model, normalizer, config, history)
        if minutes * (epoch + 2) / (epoch + 1) > config.minutes and epoch + 1 < config.epochs:
            print(f"stopped: another epoch would pass {config.minutes:.0f} minutes")
            break
    (OUTPUT_DIR / f"history_{config.name}.json").write_text(json.dumps({"config": asdict(config), "history": history}, indent=1))
    print(f"kept the best epoch: validation {100 * best:.2f}%")
    return {"best": best, "history": history}


def save(model: nn.Module, normalizer: Normalizer, config: TrainConfig, history: list[dict]) -> Path:
    folder = MODEL_DIR / config.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    meta = {"config": asdict(config), "labels": LABELS[config.task], "normalizer": normalizer.to_json(),
            "epoch": history[-1]["epoch"], "val": history[-1]["val"]}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder
