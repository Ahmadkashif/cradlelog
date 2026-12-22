"""Train one network on the cached copies and keep the best validation checkpoint.

What it is: AdamW with a learning rate that rises quickly and then falls, one
cached copy per epoch, and a clock that pauses the run at --minutes. A paused
run saves everything it needs, and the same command carries on from there.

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
    epochs: int = 10
    minutes: float = 18.0
    lr: float = 4e-3
    batch: int = 128
    init: str = ""
    seed: int = SEED
    threads: int = 8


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
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    normalizer = training_normalizer(config.task)
    x_val, y_val = load_validation(config.task)
    x_val = to_tensor(x_val, normalizer)
    model = start_model(config)
    print(f"{config.name}: {count_parameters(model):,} parameters, {count_multiplies(model) / 1e6:.1f} M multiply-adds")
    version = "clean" if config.augment == "none" else "shift-noise"
    steps = len(load_copy(config.task, version, 0)[1]) // config.batch * config.epochs
    optimizer = torch.optim.AdamW(model.parameters(), config.lr, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, config.lr, total_steps=steps + 1, pct_start=WARMUP_SHARE)
    history = resume(config, model, optimizer, schedule)
    best, before = max((h["val"] for h in history), default=-1.0), history[-1]["minutes"] if history else 0.0
    started, first = time.perf_counter(), len(history)
    for epoch in range(first, config.epochs):
        rng = np.random.default_rng([config.seed, epoch])            # per epoch, so a paused run repeats exactly
        generator = torch.Generator().manual_seed(1000 * config.seed + epoch)
        db, labels = load_copy(config.task, version, epoch % COPIES[config.task])
        weights = class_weights(labels, len(LABELS[config.task])) if config.balance == "weighted" else None
        x, y = to_tensor(db, normalizer), torch.from_numpy(labels)
        loss = run_epoch(model, optimizer, schedule, nn.CrossEntropyLoss(weights), x, y,
                         epoch_order(labels, config.balance, rng), config, generator)
        value, spent = score(predict(model, x_val), y_val, config.task), (time.perf_counter() - started) / 60
        history.append({"epoch": epoch + 1, "loss": loss, "val": value, "minutes": before + spent})
        print(f"{config.name:<20} epoch {epoch + 1:2d}/{config.epochs}  loss {loss:.3f}  validation {100 * value:5.2f}%  "
              f"{before + spent:5.1f} min", flush=True)
        if value > best:
            best = value
            save(model, normalizer, config, history)
        torch.save({"config": asdict(config), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "history": history}, paused_file(config))
        if spent * (epoch + 2 - first) / (epoch + 1 - first) > config.minutes and epoch + 1 < config.epochs:
            print(f"{config.name}: paused after epoch {epoch + 1}. Run the same command to carry on.")
            return {"best": best, "history": history}
    (OUTPUT_DIR / f"history_{config.name}.json").write_text(json.dumps({"config": asdict(config), "history": history}, indent=1))
    paused_file(config).unlink(missing_ok=True)
    print(f"{config.name}: kept the best epoch, validation {100 * best:.2f}%")
    return {"best": best, "history": history}


def paused_file(config: TrainConfig) -> Path:
    return MODEL_DIR / config.name / "paused.pt"


def resume(config: TrainConfig, model, optimizer, schedule) -> list[dict]:
    """Load a paused run into the given objects. Returns its history, or [] for a fresh start."""
    paused_file(config).parent.mkdir(parents=True, exist_ok=True)
    if not paused_file(config).exists():
        return []
    state = torch.load(paused_file(config), weights_only=True)
    changed = [k for k, v in asdict(config).items() if k not in ("minutes", "threads") and state["config"][k] != v]
    if changed:
        raise ValueError(f"{config.name} is paused with other settings for {', '.join(changed)}. Delete {paused_file(config)} to start again.")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    print(f"{config.name}: carrying on after epoch {len(state['history'])}")
    return state["history"]


def save(model: nn.Module, normalizer: Normalizer, config: TrainConfig, history: list[dict]) -> Path:
    folder = MODEL_DIR / config.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    meta = {"config": asdict(config), "labels": LABELS[config.task], "normalizer": normalizer.to_json(),
            "epoch": history[-1]["epoch"], "val": history[-1]["val"]}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder
