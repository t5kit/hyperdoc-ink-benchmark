"""A small 1D CNN on fused spectra.

This is our own baseline. The architecture of the paper's deep model is not published, so
this is not a reproduction of it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from . import data
from .classical import Pixels

BATCH = 256
MAX_EPOCHS = 40
PATIENCE = 8  # epochs without a better validation score before stopping
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2


class SpectrumCNN(nn.Module):
    """Four convolution blocks and a linear layer. Input: (pixels, bands), standardized here."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, classes: int):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        layers: list[nn.Module] = []
        channels, length = 1, len(mean)
        for width, kernel in ((32, 7), (64, 5), (128, 3), (128, 3)):
            layers += [
                nn.Conv1d(channels, width, kernel, padding=kernel // 2, bias=False),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            channels, length = width, length // 2
        # Flattened rather than averaged: the position along the spectrum matters.
        self.net = nn.Sequential(
            *layers, nn.Flatten(), nn.Dropout(0.5), nn.Linear(channels * length, classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(((x - self.mean) / self.std).unsqueeze(1))


@dataclass
class History:
    """Validation macro F1 after each epoch, and the documents it was measured on."""

    documents: list[str]
    macro_f1: list[float] = field(default_factory=list)
    best_epoch: int = -1


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def hold_out(train: Pixels, seed: int) -> np.ndarray:
    """Mask of about a fifth of the training pixels, made of whole documents."""
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    _, index = next(folds.split(train.x, train.y, groups=train.document))
    mask = np.zeros(len(train.y), dtype=bool)
    mask[index] = True
    return mask


def fit(
    train: Pixels,
    seed: int,
    device: torch.device,
    max_epochs: int = MAX_EPOCHS,
    init: int | None = None,
) -> tuple[SpectrumCNN, History]:
    """Train on most documents; keep the weights that score best on the held-out ones.

    ``seed`` picks the held-out documents. ``init`` sets the starting weights, the dropout
    and the order of the batches; it is ``seed`` unless given.
    """
    init = seed if init is None else init
    torch.manual_seed(init)
    held_out = hold_out(train, seed)
    x = torch.from_numpy(train.x[~held_out]).to(device)
    y = torch.from_numpy(train.y[~held_out]).long().to(device)
    mean, std = x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)
    model = SpectrumCNN(mean, std, len(data.INK_CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_of = nn.CrossEntropyLoss()
    history = History(sorted(set(train.document[held_out].tolist())))
    best = copy.deepcopy(model.state_dict())
    order = np.random.default_rng(init)
    for epoch in range(max_epochs):
        model.train()
        for batch in np.array_split(order.permutation(len(y)), max(1, len(y) // BATCH)):
            index = torch.from_numpy(batch).to(device)
            optimizer.zero_grad()
            loss_of(model(x[index]), y[index]).backward()
            optimizer.step()
        predicted = predict(model, train.x[held_out], device)
        history.macro_f1.append(float(f1_score(train.y[held_out], predicted, average="macro")))
        if history.best_epoch < 0 or history.macro_f1[-1] > history.macro_f1[history.best_epoch]:
            history.best_epoch, best = epoch, copy.deepcopy(model.state_dict())
        elif epoch - history.best_epoch >= PATIENCE:
            break
    model.load_state_dict(best)
    return model.eval(), history


@torch.inference_mode()
def predict(
    model: SpectrumCNN, x: np.ndarray, device: torch.device, chunk: int = 8192
) -> np.ndarray:
    model.eval()
    parts = [torch.from_numpy(x[i : i + chunk]).to(device) for i in range(0, len(x), chunk)]
    return torch.cat([model(part).argmax(dim=1) for part in parts]).cpu().numpy()
