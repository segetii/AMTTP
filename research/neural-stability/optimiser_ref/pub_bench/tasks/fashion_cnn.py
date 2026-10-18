"""T1: Fashion-MNIST small CNN."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from ..gpu_util import make_loader_kwargs
from . import TaskBundle


class FashionCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        h = self.features(x).flatten(1)
        return self.classifier(h)


def _accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if xb.dim() == 4 and device.type == "cuda":
                xb = xb.contiguous(memory_format=torch.channels_last)
            logits = model(xb)
            if not torch.isfinite(logits).all():
                return {"loss": float("nan"), "accuracy": float("nan")}
            loss_sum += float(criterion(logits, yb)) * yb.size(0)
            pred = logits.argmax(dim=1)
            correct += int((pred == yb).sum())
            total += int(yb.size(0))
    return {
        "loss": loss_sum / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def build_fashion_cnn(
    seed: int,
    batch_size: int = 256,
    data_root: str = "./data",
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> TaskBundle:
    torch.manual_seed(seed)
    transform = T.Compose(
        [T.ToTensor(), T.Normalize((0.2860,), (0.3530,))]
    )
    train_ds = torchvision.datasets.FashionMNIST(
        data_root, train=True, download=True, transform=transform
    )
    test_ds = torchvision.datasets.FashionMNIST(
        data_root, train=False, download=True, transform=transform
    )
    g = torch.Generator().manual_seed(seed)
    if max_train_samples is not None and max_train_samples < len(train_ds):
        idx = torch.randperm(len(train_ds), generator=g)[:max_train_samples]
        train_ds = torch.utils.data.Subset(train_ds, idx.tolist())
    if max_test_samples is not None and max_test_samples < len(test_ds):
        idx = torch.randperm(len(test_ds), generator=g)[:max_test_samples]
        test_ds = torch.utils.data.Subset(test_ds, idx.tolist())
    train = DataLoader(
        train_ds, batch_size=batch_size, **make_loader_kwargs(True, g)
    )
    test = DataLoader(
        test_ds, batch_size=batch_size, **make_loader_kwargs(False)
    )
    model = FashionCNN()
    criterion = nn.CrossEntropyLoss()

    def evaluate(m, device):
        return _accuracy(m, test, device)

    return TaskBundle(
        name="fashion_cnn",
        model=model,
        train_loader=train,
        test_loader=test,
        criterion=criterion,
        metric_name="accuracy",
        metric_higher_is_better=True,
        evaluate=evaluate,
    )
