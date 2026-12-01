"""Tests for the train_vae pipeline."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

from src.config.schema import Config, VAETrainingConfig
from src.pipelines.train_vae import train_vae



def _make_fake_loader(config: Config, n_batches: int = 4) -> DataLoader:
    """Return a DataLoader yielding random batches shaped like SQuAD batches."""
    B = config.vae_training.batch_size
    L = config.vae_arch.max_answer_len
    V = 100

    answer_ids_list = []
    answer_mask_list = []
    is_ans_list = []

    for _ in range(n_batches):
        answer_ids_list.append(torch.randint(0, V, (B, L)))
        answer_mask_list.append(torch.ones(B, L, dtype=torch.long))
        is_ans_list.append(torch.ones(B, dtype=torch.bool))

    answer_ids = torch.cat(answer_ids_list, dim=0)
    answer_mask = torch.cat(answer_mask_list, dim=0)
    is_ans = torch.cat(is_ans_list, dim=0)

    ds = TensorDataset(answer_ids, answer_mask, is_ans)

    def _collate(batch):
        ids, mask, ans = zip(*batch)
        ids_t, mask_t = torch.stack(ids), torch.stack(mask)
        return {
            "answer_ids": ids_t,
            "answer_mask": mask_t,
            # The stand-in VAE shares one vocabulary between encoder and decoder.
            "dec_answer_ids": ids_t,
            "dec_answer_mask": mask_t,
            "is_answerable": torch.stack(ans),
            "all_answer_texts": [["x"] for _ in range(len(ids))],
        }

    return DataLoader(ds, batch_size=B, collate_fn=_collate, drop_last=True)


def _make_tiny_vae(config: Config) -> nn.Module:
    """Stand-in VAE that needs no pretrained weights."""
    from tests.conftest import make_fake_vae

    return make_fake_vae(config)



def test_one_epoch_runs(tiny_config: Config, monkeypatch):
    """A short training run completes and returns a metrics dict."""
    tc = tiny_config.vae_training
    from dataclasses import replace as _replace

    new_tc = _replace(tc, epochs=1, patience=10, val_every_n_steps=2)
    cfg = _replace(tiny_config, vae_training=new_tc)

    device = torch.device("cpu")
    train_loader = _make_fake_loader(cfg, n_batches=2)
    val_loader = _make_fake_loader(cfg, n_batches=1)

    import src.pipelines.train_vae as tv_mod

    original_seq_vae = None
    vae_instance = _make_tiny_vae(cfg)

    class _FakeVAECls:
        def __new__(cls, config, encoder_vocab_size=None):
            return vae_instance

    old_cls = tv_mod.SequenceVAE
    tv_mod.SequenceVAE = _FakeVAECls

    try:
        metrics = train_vae(
            cfg, device=device, train_loader=train_loader, val_loader=val_loader
        )
    finally:
        tv_mod.SequenceVAE = old_cls

    assert isinstance(metrics, dict), "train_vae should return a dict"


def test_loss_decreases(tiny_config: Config, monkeypatch):
    """Training on a repeated batch reduces the loss."""
    from dataclasses import replace as _replace

    new_tc = _replace(
        tiny_config.vae_training,
        epochs=1,
        patience=100,
        learning_rate=1e-2,
        beta_start=0.0,
        beta_end=0.0,  # reconstruction loss only
        beta_warmup_steps=1,
        val_every_n_steps=1000,  # no validation during the run
    )
    cfg = _replace(tiny_config, vae_training=new_tc)
    device = torch.device("cpu")

    # The same batch is repeated so that the model can overfit it.
    B = cfg.vae_training.batch_size
    L = cfg.vae_arch.max_answer_len
    V = 100

    torch.manual_seed(0)
    fixed_ids = torch.randint(0, V, (B, L))
    fixed_mask = torch.ones(B, L, dtype=torch.long)
    fixed_ans = torch.ones(B, dtype=torch.bool)

    class _RepeatDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 200 * B  # 200 steps, enough for the drop to exceed sampling noise

        def __getitem__(self, idx):
            return fixed_ids[idx % B], fixed_mask[idx % B], fixed_ans[idx % B]

    def _collate(batch):
        ids, mask, ans = zip(*batch)
        ids_t, mask_t = torch.stack(ids), torch.stack(mask)
        return {
            "answer_ids": ids_t,
            "answer_mask": mask_t,
            "dec_answer_ids": ids_t,
            "dec_answer_mask": mask_t,
            "is_answerable": torch.stack(ans),
            "all_answer_texts": [["x"] for _ in range(len(ids))],
        }

    train_loader = DataLoader(
        _RepeatDataset(), batch_size=B, collate_fn=_collate, drop_last=True
    )
    val_loader = DataLoader(
        _RepeatDataset(), batch_size=B, collate_fn=_collate, drop_last=True
    )

    import src.pipelines.train_vae as tv_mod

    torch.manual_seed(0)
    vae_instance = _make_tiny_vae(cfg)

    class _FakeVAECls:
        def __new__(cls, config, encoder_vocab_size=None):
            return vae_instance

    old_cls = tv_mod.SequenceVAE
    tv_mod.SequenceVAE = _FakeVAECls

    losses: list[float] = []
    original_forward = vae_instance.forward

    def _tracked_forward(*args, **kwargs):
        out = original_forward(*args, **kwargs)
        losses.append(out[4]["total"].item())
        return out

    vae_instance.forward = _tracked_forward

    try:
        train_vae(cfg, device=device, train_loader=train_loader, val_loader=val_loader)
    finally:
        tv_mod.SequenceVAE = old_cls
        vae_instance.forward = original_forward

    assert len(losses) >= 5, "Expected at least 5 recorded loss values"
    first_avg = sum(losses[:3]) / 3
    last_avg = sum(losses[-3:]) / 3
    assert (
        last_avg < first_avg
    ), f"Loss should decrease: first_avg={first_avg:.4f} last_avg={last_avg:.4f}"
