"""Quantizable model architectures, checkpoint loaders, and dataset utilities for Lab 8."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import DeQuantStub, QuantStub, fuse_modules
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import datasets


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class QuantizableOversizedCNN(nn.Module):
    """Oversized 3-block CNN (matching Lab 7 OversizedCNN state_dict) with Quant/DeQuant stubs."""

    def __init__(
        self,
        channels: tuple[int, int, int] = (24, 48, 160),
        fc_hidden: int = 640,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.channels = (c1, c2, c3)
        self.fc_hidden = fc_hidden
        self.num_classes = num_classes

        self.quant = QuantStub()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28x28 -> 14x14
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7 -> 3x3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 3 * 3, fc_hidden),
            nn.ReLU(),
            nn.Linear(fc_hidden, num_classes),
        )
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x

    def fuse_model(self) -> None:
        """Fuse Conv2d+ReLU and Linear+ReLU blocks in eval mode prior to static quantization."""
        self.eval()
        fuse_modules(self.features, [["0", "1"], ["3", "4"], ["6", "7"]], inplace=True)
        fuse_modules(self.classifier, [["1", "2"]], inplace=True)


class QuantizableStudentCNN(nn.Module):
    """Compact 2-block StudentCNN (matching Lab 7 StudentCNN state_dict) with Quant/DeQuant stubs."""

    def __init__(
        self,
        conv_channels: tuple[int, int] = (16, 32),
        fc_hidden: int = 60,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        c1, c2 = conv_channels
        self.conv_channels = (c1, c2)
        self.fc_hidden = fc_hidden
        self.num_classes = num_classes

        self.quant = QuantStub()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28x28 -> 14x14
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, fc_hidden),
            nn.ReLU(),
            nn.Linear(fc_hidden, num_classes),
        )
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x

    def fuse_model(self) -> None:
        """Fuse Conv2d+ReLU and Linear+ReLU blocks in eval mode prior to static quantization."""
        self.eval()
        fuse_modules(self.features, [["0", "1"], ["3", "4"]], inplace=True)
        fuse_modules(self.classifier, [["1", "2"]], inplace=True)


def load_baseline_model(cfg: dict[str, Any], repo_root: Path) -> QuantizableOversizedCNN:
    """Load the pretrained Lab 7 OversizedCNN baseline checkpoint."""
    b_cfg = cfg["baseline"]
    model = QuantizableOversizedCNN(
        channels=tuple(b_cfg["channels"]),
        fc_hidden=int(b_cfg["fc_hidden"]),
        num_classes=int(b_cfg["num_classes"]),
    )
    ckpt_path = repo_root / cfg["checkpoints"]["baseline"]
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_pruned_structured_model(cfg: dict[str, Any], repo_root: Path) -> QuantizableOversizedCNN:
    """Load the Lab 7 structured L2 (-50% filters) pruned CNN checkpoint."""
    ckpt_path = repo_root / cfg["checkpoints"]["pruned_structured"]
    payload = torch.load(ckpt_path, map_location="cpu")
    model = QuantizableOversizedCNN(
        channels=tuple(payload["channels"]),
        fc_hidden=int(payload["fc_hidden"]),
        num_classes=int(payload["num_classes"]),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model


def load_distilled_student_model(cfg: dict[str, Any], repo_root: Path) -> QuantizableStudentCNN:
    """Load the Lab 7 distilled StudentCNN checkpoint."""
    d_cfg = cfg["distilled"]
    model = QuantizableStudentCNN(
        conv_channels=tuple(d_cfg["conv_channels"]),
        fc_hidden=int(d_cfg["fc_hidden"]),
        num_classes=int(d_cfg["num_classes"]),
    )
    ckpt_path = repo_root / cfg["checkpoints"]["distilled"]
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def count_parameters(model: nn.Module) -> int:
    """Count total floating-point parameters (works for FP32 models)."""
    return sum(p.numel() for p in model.parameters())


def load_fashion_mnist_datasets(
    root: str | Path = "lab03/src/data",
    train_size: int = 55000,
    val_size: int = 5000,
    seed: int = 42,
    download: bool = True,
) -> tuple[Subset, Subset, TensorDataset]:
    """Load Fashion-MNIST into normalized TensorDatasets with identical Lab 7 splits."""
    mean, std = 0.2860, 0.3530

    raw_train = datasets.FashionMNIST(root=str(root), train=True, download=download)
    raw_test = datasets.FashionMNIST(root=str(root), train=False, download=download)

    x_train_full = (raw_train.data.float().unsqueeze(1) / 255.0 - mean) / std
    y_train_full = raw_train.targets.long()
    full_ds = TensorDataset(x_train_full, y_train_full)

    x_test = (raw_test.data.float().unsqueeze(1) / 255.0 - mean) / std
    y_test = raw_test.targets.long()
    test_ds = TensorDataset(x_test, y_test)

    split_gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=split_gen)
    return train_ds, val_ds, test_ds


@torch.no_grad()
def evaluate_model(
    model: nn.Module, loader: DataLoader, criterion: nn.Module | None = None
) -> dict[str, float]:
    """Evaluate average loss and top-1 accuracy (%) on a DataLoader."""
    model.eval()
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        logits = model(x)
        loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += bs

    return {
        "loss": total_loss / total,
        "acc": 100.0 * correct / total,
    }
