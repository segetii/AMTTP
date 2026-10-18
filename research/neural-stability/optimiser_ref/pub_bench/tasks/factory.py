"""Task factory for the publication benchmark."""
from __future__ import annotations

from .agnews_transformer import build_agnews_transformer
from .cifar_resnet18 import build_cifar_resnet18
from .fashion_cnn import build_fashion_cnn
from .synthetic import build_synthetic


def build_task(task_name: str, seed: int, batch_size: int, data_root: str = "./data", **extra):
    if task_name == "synthetic_linear":
        return build_synthetic("linear", seed, batch_size=batch_size)
    if task_name == "synthetic_mlp":
        return build_synthetic("mlp", seed, batch_size=batch_size)
    if task_name == "fashion_cnn":
        return build_fashion_cnn(
            seed,
            batch_size=batch_size,
            data_root=data_root,
            max_train_samples=extra.get("max_train_samples"),
            max_test_samples=extra.get("max_test_samples"),
        )
    if task_name == "cifar_resnet18":
        return build_cifar_resnet18(
            seed,
            batch_size=batch_size,
            data_root=data_root,
            max_train_samples=extra.get("max_train_samples"),
            max_test_samples=extra.get("max_test_samples"),
        )
    if task_name == "agnews_transformer":
        kwargs = {
            "seed": seed,
            "batch_size": batch_size,
            "data_root": data_root,
        }
        if "train_subset" in extra:
            kwargs["train_subset"] = extra["train_subset"]
        if "test_subset" in extra:
            kwargs["test_subset"] = extra["test_subset"]
        return build_agnews_transformer(**kwargs)
    raise KeyError(f"unknown task: {task_name}")
