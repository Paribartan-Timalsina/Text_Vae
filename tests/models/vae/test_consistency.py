"""Tests for the self-distillation consistency loss.

The loss is KL(teacher || student). It should be zero when the two passes
agree, positive when they differ, and its gradient should reach only the
student.
"""

from __future__ import annotations

import torch

from src.models.vae.loss import compute_consistency_loss
from src.models.vae.vae import SequenceVAE

B, L, V = 3, 5, 17


def _mask():
    m = torch.ones(B, L)
    m[0, -2:] = 0
    return m


def test_zero_when_teacher_equals_student():
    """Identical logits give zero loss."""
    torch.manual_seed(0)
    logits = torch.randn(B, L, V)
    loss = compute_consistency_loss(logits, logits.clone(), _mask())
    # Zero up to floating-point error.
    assert abs(loss.item()) < 1e-5, f"KL should vanish when passes agree, got {loss.item()}"


def test_positive_when_divergent():
    """Different distributions give a strictly positive loss."""
    torch.manual_seed(1)
    teacher = torch.randn(B, L, V) * 3.0  # peaked
    student = torch.zeros(B, L, V)  # uniform
    loss = compute_consistency_loss(teacher, student, _mask())
    assert loss.item() > 0.1, f"divergent passes should give positive KL, got {loss.item()}"


def test_gradient_flows_only_to_student():
    """Only the student logits receive a gradient."""
    torch.manual_seed(2)
    teacher = torch.randn(B, L, V, requires_grad=True)
    student = torch.randn(B, L, V, requires_grad=True)
    loss = compute_consistency_loss(teacher, student, _mask())
    loss.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0, "student must get grad"
    assert teacher.grad is None, "teacher must be detached (no grad)"


def test_masked_tokens_excluded():
    """Padding positions do not contribute to the loss."""
    torch.manual_seed(3)
    teacher = torch.randn(B, L, V) * 3.0
    student = torch.zeros(B, L, V)
    full = torch.ones(B, L)
    partial = full.clone()
    partial[:, -1] = 0
    loss_full = compute_consistency_loss(teacher, student, full)
    loss_partial = compute_consistency_loss(teacher, student, partial)
    assert loss_partial.item() < loss_full.item(), "masking tokens should lower the loss"


def test_temperature_scaling_runs():
    """The loss stays finite and non-negative for temperatures other than 1."""
    torch.manual_seed(4)
    teacher = torch.randn(B, L, V) * 2.0
    student = torch.randn(B, L, V)
    for T in (0.5, 1.0, 2.0):
        loss = compute_consistency_loss(teacher, student, _mask(), temperature=T)
        assert torch.isfinite(loss) and loss.item() >= 0.0


# The tests below call SequenceVAE.forward on an instance whose encode and
# decode methods are stubbed, so no pretrained model is loaded.
K, D = 2, 4


def _make_vae(decode_calls):
    vae = object.__new__(SequenceVAE)  # skip __init__, which loads the backbones
    vae.bow_head = None
    vae.training = True

    torch.manual_seed(7)
    mu = torch.zeros(B, K, D)
    log_var = torch.zeros(B, K, D)
    z = torch.zeros(B, K, D)
    vae.encode = lambda e, m: (z, mu, log_var)

    def fake_decode(dec_ids, z_, dec_mask, word_dropout=0.0, mask_token_id=None):
        decode_calls.append(word_dropout)
        # Peaked logits for the teacher-forced pass, uniform ones for the
        # fully masked pass, so that the two distributions differ.
        scale = 0.0 if word_dropout >= 1.0 else 5.0
        g = torch.Generator().manual_seed(int(word_dropout * 10) + 1)
        return torch.randn(B, L, V, generator=g) * scale

    vae.decode = fake_decode
    return vae


def _run(vae, **kw):
    ids = torch.randint(0, V, (B, L))
    mask = torch.ones(B, L)
    return vae.forward(ids, mask, ids, mask, mask_token_id=0, **kw)


def test_forward_backcompat_no_aux_passes():
    """With both auxiliary terms off, the decoder runs once."""
    calls = []
    _, _, _, _, ld = _run(_make_vae(calls), zforce_weight=0.0, consistency_weight=0.0)
    assert calls == [0.0], f"expected a single main decode, got word_dropouts {calls}"
    assert ld["consistency"].item() == 0.0


def test_forward_consistency_reuses_single_zonly_pass():
    """With both auxiliary terms on, they share one fully masked pass."""
    calls = []
    _, _, _, _, ld = _run(_make_vae(calls), zforce_weight=1.0, consistency_weight=1.0)
    assert calls == [0.0, 1.0], f"z-only pass must be reused once, got {calls}"
    assert ld["consistency"].item() > 0.0
    assert ld["recon_zonly"].item() > 0.0


def test_forward_consistency_only_still_runs_zonly():
    """The consistency term alone still runs the fully masked pass."""
    calls = []
    _, _, _, _, ld = _run(_make_vae(calls), zforce_weight=0.0, consistency_weight=1.0)
    assert calls == [0.0, 1.0], f"z-only pass needed for consistency, got {calls}"
    assert ld["consistency"].item() > 0.0
    assert ld["recon_zonly"].item() == 0.0
