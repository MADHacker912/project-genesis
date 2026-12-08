"""Learning rate schedules for Project Genesis training runs."""

from __future__ import annotations

import math


def cosine_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int = 0,
) -> float:
    """Compute linear warmup followed by cosine decay learning rate."""
    if total_steps <= 0:
        return max_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = float(step - warmup_steps) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)
