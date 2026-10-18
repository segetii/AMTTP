"""T2: CIFAR-10 ResNet-18 from scratch."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from ..gpu_util import make_loader_kwargs
from . import TaskBundle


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


def build_cifar_resnet18(
    seed: int,
    batch_size: int = 256,
    data_root: str = "./data",
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> TaskBundle:
    torch.manual_seed(seed)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tf = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_ds = torchvision.datasets.CIFAR10(
        data_root, train=True, download=True, transform=train_tf
    )
    test_ds = torchvision.datasets.CIFAR10(
        data_root, train=False, download=True, transform=test_tf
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
    model = resnet18(num_classes=10)
    criterion = nn.CrossEntropyLoss()

    def evaluate(m, device):
        return _accuracy(m, test, device)

    return TaskBundle(
        name="cifar_resnet18",
        model=model,
        train_loader=train,
        test_loader=test,
        criterion=criterion,
        metric_name="accuracy",
        metric_higher_is_better=True,
        evaluate=evaluate,
    )
