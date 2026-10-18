"""GPU / DataLoader speed helpers for the publication neural bench."""
from __future__ import annotations

import os
import platform

import torch


_CONFIGURED = False


def configure_cuda() -> dict:
    """Enable fast GPU defaults once per process (safe on CPU too)."""
    global _CONFIGURED
    info = {
        "cuda": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if _CONFIGURED:
        return info
    _CONFIGURED = True

    if not torch.cuda.is_available():
        return info

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    # Prefer higher occupancy on Colab T4/A100-class GPUs.
    try:
        torch.cuda.set_device(0)
    except Exception:
        pass
    info["name"] = torch.cuda.get_device_name(0)
    info["cudnn_benchmark"] = True
    info["tf32"] = True
    return info


def dataloader_workers(default_cuda: int = 2) -> int:
    """Colab/Linux: use workers. Windows spawn is costly — keep 0 locally."""
    if not torch.cuda.is_available():
        return 0
    if platform.system() == "Windows":
        return 0
    env = os.environ.get("PUB_BENCH_NUM_WORKERS")
    if env is not None:
        return max(0, int(env))
    return default_cuda


def make_loader_kwargs(shuffle: bool, generator=None) -> dict:
    workers = dataloader_workers()
    use_cuda = torch.cuda.is_available()
    kwargs = {
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": use_cuda,
        "drop_last": False,
    }
    if generator is not None and shuffle:
        kwargs["generator"] = generator
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return kwargs


def prefer_channels_last(model: torch.nn.Module, task_name: str) -> torch.nn.Module:
    """NHWC layout speeds conv nets on modern NVIDIA GPUs."""
    if not torch.cuda.is_available():
        return model
    if task_name in ("fashion_cnn", "cifar_resnet18"):
        return model.to(memory_format=torch.channels_last)
    return model


def maybe_channels_last_batch(xb: torch.Tensor, task_name: str) -> torch.Tensor:
    if (
        torch.cuda.is_available()
        and task_name in ("fashion_cnn", "cifar_resnet18")
        and xb.dim() == 4
    ):
        return xb.contiguous(memory_format=torch.channels_last)
    return xb


def use_amp(method: str) -> bool:
    """AMP for standard torch peers; keep Y* full precision (custom metric/state)."""
    if not torch.cuda.is_available():
        return False
    ystar_prefixes = (
        "h",
        "geo_",
        "implicit",
        "production",
        "secant",
        "E",
        "unified",
        "robust",
        "adversarial",
        "friction",
        "ext7",
        "v",
    )
    # Exact Y* / geometry / production names
    if method in {
        "hadaptive",
        "geo_base",
        "geo_snap",
        "geo_hyst",
        "geo_guard",
        "geo_cdct",
        "implicit",
        "implicit_euler",
        "production",
        "secant_production",
        "E",
        "unified",
        "robust",
        "adversarial",
        "friction",
        "ext7",
        "vext7",
        "hrobust",
        "hstate7",
    }:
        return False
    return True
