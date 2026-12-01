"""VAE loss terms and KL weight schedules."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def compute_vae_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    mask: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float,
    free_bits: float = 0.0,
    target_kl: Optional[float] = None,
    recon_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Negative ELBO with a weighted KL term: ``recon + beta * kl``.

    Parameters
    ----------
    logits : Tensor (B, L, V)
    target_ids : Tensor (B, L)
    mask : Tensor (B, L)
        1 for real tokens, 0 for padding.
    mu, log_var : Tensor (B, K, D)
        Posterior parameters of the K latent tokens.
    beta : float
        Weight of the KL term.
    free_bits : float
        Floor applied to the KL of every latent coordinate (Kingma et al.,
        2016). 0 disables it.
    target_kl : float, optional
        If given, only the KL in excess of this value is penalised.
    recon_weights : Tensor (B,), optional
        Per-sequence weights on the reconstruction term.

    Returns
    -------
    (total, recon, kl)
        ``kl`` is the KL before the ``target_kl`` hinge is applied.
    """
    # The reconstruction term is summed over tokens and averaged over the
    # batch, the same reduction as the KL term, so that beta = 1 gives the
    # sequence-level ELBO.
    B, _, V = logits.shape
    logits_flat = logits.reshape(-1, V)
    target_flat = target_ids.reshape(-1)

    ce = F.cross_entropy(logits_flat, target_flat, reduction="none").view(B, -1)
    per_seq = (ce * mask.float()).sum(dim=1)  # (B,)
    if recon_weights is not None:
        per_seq = per_seq * recon_weights.to(per_seq.dtype)
    recon = per_seq.sum() / B

    kl_raw = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())  # (B, K, D)
    if free_bits > 0.0:
        # Clamp each sample before averaging over the batch. Clamping the batch
        # mean instead would let individual samples fall below the floor.
        kl = kl_raw.clamp(min=free_bits).mean(dim=0).sum()
    else:
        kl = kl_raw.mean(dim=0).sum()

    if target_kl is not None:
        kl_for_loss = torch.relu(kl - target_kl)
    else:
        kl_for_loss = kl
    total = recon + beta * kl_for_loss
    return total, recon, kl


def compute_bow_loss(
    bow_logits: torch.Tensor,
    target_ids: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Bag-of-words auxiliary loss (Zhao et al., 2017).

    ``bow_logits`` is one distribution over the vocabulary per sequence,
    predicted from z without the decoder. The loss is the negative
    log-likelihood of the target tokens under that distribution, so z is
    pushed to encode which tokens occur, regardless of their order.

    Parameters
    ----------
    bow_logits : Tensor (B, V)
    target_ids : Tensor (B, L)
    mask : Tensor (B, L)
        1 for real tokens, 0 for padding.

    Returns
    -------
    Scalar loss, summed over tokens and averaged over the batch.
    """
    B = target_ids.size(0)
    log_probs = F.log_softmax(bow_logits, dim=-1)  # (B, V)
    tok_log_probs = log_probs.gather(1, target_ids)  # (B, L)
    nll = -(tok_log_probs * mask.float()).sum() / B
    return nll


def compute_consistency_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Self-distillation loss ``KL(teacher || student)`` (Hinton et al., 2015).

    In the VAE the teacher is the teacher-forced decoding pass and the student
    is the pass with every input token masked. Matching the student to the
    teacher's full output distribution gives z a denser training signal than
    the one-hot target alone. The teacher logits are detached, so gradients
    only reach the student.

    Parameters
    ----------
    teacher_logits, student_logits : Tensor (B, L, V)
    mask : Tensor (B, L)
        1 for real tokens, 0 for padding.
    temperature : float
        Softmax temperature T applied to both distributions. The loss is
        multiplied by T^2 to keep gradient magnitudes comparable across T.

    Returns
    -------
    Scalar loss, summed over tokens and averaged over the batch.
    """
    B = teacher_logits.size(0)
    T = temperature
    teacher = F.softmax(teacher_logits.detach() / T, dim=-1)  # (B, L, V)
    teacher_logp = torch.log(teacher.clamp_min(1e-9))
    student_logp = F.log_softmax(student_logits / T, dim=-1)
    kl_tok = (teacher * (teacher_logp - student_logp)).sum(dim=-1)  # (B, L)
    return (kl_tok * mask.float()).sum() / B * (T * T)


def compute_beta(
    step: int,
    start: float,
    end: float,
    warmup_steps: int,
) -> float:
    """Linear ramp from *start* to *end* over *warmup_steps*, then constant."""
    if warmup_steps <= 0:
        return end
    t = min(step / warmup_steps, 1.0)
    return start + (end - start) * t


def compute_cyclical_beta(
    step: int,
    total_steps: int,
    start: float,
    end: float,
    n_cycles: int = 4,
    ratio: float = 0.5,
) -> float:
    """Cyclical KL annealing (Fu et al., 2019).

    Training is split into *n_cycles* equal cycles. Within each cycle beta
    ramps linearly from *start* to *end* over the first *ratio* fraction of
    the cycle and stays at *end* for the rest.
    """
    if total_steps <= 0 or n_cycles <= 0:
        return end
    cycle_len = total_steps / n_cycles
    tau = (step % cycle_len) / cycle_len
    if tau < ratio:
        t = tau / ratio
        return start + (end - start) * t
    return end
