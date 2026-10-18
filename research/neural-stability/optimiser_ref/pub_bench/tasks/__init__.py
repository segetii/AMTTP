"""Shared task helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader


@dataclass
class TaskBundle:
    name: str
    model: torch.nn.Module
    train_loader: DataLoader
    test_loader: DataLoader
    criterion: torch.nn.Module
    # Higher is better for accuracy; lower is better for loss/perplexity.
    metric_name: str
    metric_higher_is_better: bool
    evaluate: Callable[[torch.nn.Module, torch.device], dict]
    # Optional: reshape model output before criterion (e.g. squeeze)
    prepare_batch: Optional[Callable] = None
