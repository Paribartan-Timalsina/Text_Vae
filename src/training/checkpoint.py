"""Checkpoint save/load utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


_REQUIRED_KEYS = {
    "step",
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "ema_state_dict",
    "config",
    "metrics",
}


class CheckpointMissingKeyError(Exception):
    """Raised when a checkpoint is missing one or more required keys."""


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    ema,
    config,
    step: int,
    metrics: dict[str, Any],
) -> None:
    """Save model, optimizer, scheduler and EMA state to *path*.

    The configuration is stored as a plain dict so that the model can be
    rebuilt from the checkpoint alone.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "config": config.to_dict(),
        "metrics": metrics,
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path) -> dict:
    """Load a checkpoint onto the CPU.

    Raises CheckpointMissingKeyError if an expected key is absent.
    """
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    missing = _REQUIRED_KEYS - set(ckpt.keys())
    if missing:
        raise CheckpointMissingKeyError(
            f"Checkpoint at '{path}' is missing keys: {sorted(missing)}"
        )

    return ckpt
