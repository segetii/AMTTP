"""Peer first-order optimisers for the neural publication bench (no extra deps).

Covers common adaptive / sign / momentum families used in optimiser papers:
Adam, AdamW, SGD(+Nesterov), RMSProp, RAdam, NAdam, Lion, AdaBelief.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch.optim.optimizer import Optimizer


class Lion(Optimizer):
    """Lion (Chen et al., 2023): sign-based update with momentum."""

    def __init__(
        self,
        params,
        lr=1e-4,
        betas=(0.9, 0.99),
        weight_decay=0.0,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]
                update = exp_avg.mul(beta1).add(grad, alpha=1.0 - beta1).sign_()
                if wd != 0.0:
                    p.add_(p, alpha=-lr * wd)
                p.add_(update, alpha=-lr)
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)
        return loss


class AdaBelief(Optimizer):
    """AdaBelief (Zhuang et al., 2020): Adam-like with belief residual variance."""

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_var"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]
                exp_avg_var = state["exp_avg_var"]
                state["step"] += 1
                step = state["step"]
                if wd != 0.0:
                    grad = grad.add(p, alpha=wd)
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                residual = grad - exp_avg
                exp_avg_var.mul_(beta2).addcmul_(
                    residual, residual, value=1.0 - beta2
                )
                bias1 = 1.0 - beta1**step
                bias2 = 1.0 - beta2**step
                step_size = lr / bias1
                denom = (exp_avg_var / bias2).sqrt().add_(eps)
                p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


PEER_OPTIMIZER_NAMES = (
    "Lion",
    "AdaBelief",
    "RAdam",
    "NAdam",
    "RMSProp",
    "SGD_Nesterov",
)


def make_peer_optimizer(name: str, params: Iterable, lr: float) -> Optimizer:
    params = list(params)
    if name == "Lion":
        # Lion typically wants ~3-10x smaller lr than Adam; still sweep the grid.
        return Lion(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    if name == "AdaBelief":
        return AdaBelief(params, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    if name == "RAdam":
        return torch.optim.RAdam(params, lr=lr)
    if name == "NAdam":
        return torch.optim.NAdam(params, lr=lr)
    if name == "RMSProp":
        return torch.optim.RMSprop(params, lr=lr)
    if name == "SGD_Nesterov":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)
    raise KeyError(name)
