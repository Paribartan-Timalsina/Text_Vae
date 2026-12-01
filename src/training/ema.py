"""Exponential moving average of model parameters."""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


class EMAManager:
    """Keeps an exponential moving average of the trainable parameters.

    Parameters
    ----------
    model : nn.Module
    decay : float
        The average is updated as ``decay * average + (1 - decay) * param``.
    start_step : int
        Updates before this step are ignored.
    """

    def __init__(self, model: nn.Module, decay: float, start_step: int) -> None:
        self.model = model
        self.decay = decay
        self.start_step = start_step
        self.shadow: dict[str, torch.Tensor] = {
            name: param.data.clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: Optional[dict[str, torch.Tensor]] = None

    def update(self, step: int) -> None:
        """Fold the current parameters into the average."""
        if step < self.start_step:
            return
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                shadow = self.shadow[name]
                shadow.mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply(self) -> None:
        """Load the averaged parameters into the model, backing up the originals."""
        self._backup = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                param.data.copy_(self.shadow[name])

    def restore(self) -> None:
        """Undo :meth:`apply`."""
        if self._backup is None:
            raise RuntimeError("restore() called before apply()")
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                param.data.copy_(self._backup[name])
        self._backup = None

    def state_dict(self) -> dict:
        """Return the state to store in a checkpoint."""
        return {
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
            "decay": self.decay,
            "start_step": self.start_step,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the state returned by :meth:`state_dict`."""
        self.decay = state["decay"]
        self.start_step = state["start_step"]
        device = next(self.model.parameters()).device
        self.shadow = {k: v.to(device) for k, v in state["shadow"].items()}
