"""Reparameterization trick and KL divergence for the VAE."""

from __future__ import annotations

import torch


def reparameterize(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    deterministic: bool = False,
) -> torch.Tensor:
    """Sample ``z = mu + sigma * eps`` with ``eps ~ N(0, I)``.

    With *deterministic* set, the mean is returned instead of a sample.
    """
    if deterministic:
        return mu
    log_var = log_var.clamp(-10.0, 6.0)  # keeps exp() finite
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + std * eps


def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0, I)), summed over latent dimensions and averaged over
    the batch. ``mu`` and ``log_var`` have shape ``(B, ...)``."""
    kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
    return kl_per_dim.mean(dim=0).sum()
