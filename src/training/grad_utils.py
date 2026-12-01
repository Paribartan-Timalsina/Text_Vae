"""Gradient clipping and accumulation helpers."""

from __future__ import annotations

import torch
import torch.nn as nn


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """Clip gradients to a global norm of *max_norm*.

    Returns the norm before clipping.
    """
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return float(grad_norm)


def accumulation_step(step: int, accum_steps: int) -> bool:
    """Whether the optimizer should update at this (1-indexed) step."""
    if accum_steps <= 1:
        return True
    return step % accum_steps == 0
