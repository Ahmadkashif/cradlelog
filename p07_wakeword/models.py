"""Two small networks: a plain CNN and a depthwise separable CNN (DS-CNN).

What it is: both slide small filters over the log-mel picture and end with one
score per class. The DS-CNN splits each filter into two cheap steps: look at
the neighbourhood in one channel, then mix the channels at one point.

Why it exists: a wake word runs all day on a small chip, so multiplies matter
as much as accuracy.
Deck slides: "Convolution", "Receptive field", "Depthwise separable".
"""
from __future__ import annotations

import torch
from torch import nn

from p07_wakeword import N_BANDS, N_FRAMES

MODELS = ("cnn", "dscnn")
FIRST_KERNEL = (4, 10)              # 4 bands x 10 frames, as in the Hello Edge paper
N_BLOCKS = 4


def conv_block(inputs: int, outputs: int, kernel, **options) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, bias=False, **options),
                         nn.BatchNorm2d(outputs), nn.ReLU())


class BaselineCNN(nn.Module):
    """Three 3 x 3 convolutions with pooling, then an average over the whole picture."""

    def __init__(self, n_classes: int, width: int = 64):
        super().__init__()
        a, b = width // 4, width // 2
        self.body = nn.Sequential(conv_block(1, a, 3, padding=1), nn.MaxPool2d(2),
                                  conv_block(a, b, 3, padding=1), nn.MaxPool2d(2),
                                  conv_block(b, width, 3, padding=1))
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x).mean(dim=(2, 3)))


# [S8] one 3 x 3 filter per channel, then a 1 x 1 mix across channels
def separable_block(width: int) -> nn.Sequential:
    return nn.Sequential(conv_block(width, width, 3, padding=1, groups=width),
                         conv_block(width, width, 1))


class DSCNN(nn.Module):
    """One ordinary convolution, four separable blocks, an average, one linear layer."""

    def __init__(self, n_classes: int, width: int = 64):
        super().__init__()
        self.body = nn.Sequential(conv_block(1, width, FIRST_KERNEL, stride=2, padding=(1, 4)),
                                  *[separable_block(width) for _ in range(N_BLOCKS)])
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x).mean(dim=(2, 3)))


def build_model(name: str, n_classes: int, width: int = 64) -> nn.Module:
    return {"cnn": BaselineCNN, "dscnn": DSCNN}[name](n_classes, width).to(memory_format=torch.channels_last)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_multiplies(model: nn.Module) -> int:
    """Multiply-adds of the conv and linear layers for one picture, counted by running it."""
    total = 0

    def conv(layer, _, output):
        nonlocal total
        per_value = layer.weight[0].numel() if isinstance(layer, nn.Conv2d) else layer.in_features
        total += output[0].numel() * per_value

    hooks = [m.register_forward_hook(conv) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()(torch.zeros(1, 1, N_BANDS, N_FRAMES))
    for hook in hooks:
        hook.remove()
    return total


# [S7] each layer widens the view by (kernel - 1) x the step so far
def receptive_field(model: nn.Module) -> tuple[int, int]:
    """Bands and frames that one value before the final average can see."""
    size, step = [1, 1], [1, 1]
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.MaxPool2d)):
            kernel, stride = _pair(layer.kernel_size), _pair(layer.stride)
            for axis in (0, 1):
                size[axis] += (kernel[axis] - 1) * step[axis]
                step[axis] *= stride[axis]
    return size[0], size[1]


def _pair(value) -> tuple[int, int]:
    return tuple(value) if isinstance(value, tuple) else (value, value)
