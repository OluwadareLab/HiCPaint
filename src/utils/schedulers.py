from __future__ import annotations

import math
from typing import Callable

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_warmup_cosine_scheduler(
    optimizer: Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr: float,
    base_lr: float,
) -> LambdaLR:
    """Linear warmup for ``warmup_steps``, then cosine decay to ``min_lr``.

    The returned scheduler steps once per optimizer step (``scheduler.step()``
    after each training step).
    """
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    warmup_steps = max(0, int(warmup_steps))
    min_ratio = float(min_lr) / float(base_lr) if base_lr > 0 else 0.0
    min_ratio = max(0.0, min(1.0, min_ratio))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=_cast_lambda(lr_lambda))


def _cast_lambda(fn: Callable[[int], float]) -> Callable[[int], float]:
    return fn
