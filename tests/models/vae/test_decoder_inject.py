"""Tests for latent injection in VAEDecoder: prefix and per-layer key/value memory.

``from_pretrained`` is patched to return a small randomly initialised GPT-2,
so no model is downloaded.
"""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

import src.models.vae.decoder as decoder_mod
from src.models.vae.decoder import VAEDecoder

VOCAB = 101
HIDDEN = 32
N_LAYER = 2
N_HEAD = 2
LATENT_DIM = 16
K = 4
B, L = 3, 7


@pytest.fixture(autouse=True)
def tiny_lm(monkeypatch):
    """Patch ``from_pretrained`` to return a small random GPT-2."""

    def fake_from_pretrained(name, *args, **kwargs):
        cfg = GPT2Config(
            vocab_size=VOCAB,
            n_embd=HIDDEN,
            n_layer=N_LAYER,
            n_head=N_HEAD,
            n_positions=64,
        )
        return GPT2LMHeadModel(cfg)

    monkeypatch.setattr(
        decoder_mod.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained
    )


def make_decoder(deep_inject: bool) -> VAEDecoder:
    torch.manual_seed(0)
    return VAEDecoder(
        model_name="gpt2",
        latent_dim=LATENT_DIM,
        num_latent_tokens=K,
        max_answer_len=L,
        latent_pos_inject=True,
        use_lora=False,
        deep_inject=deep_inject,
    )


def make_batch():
    torch.manual_seed(1)
    z = torch.randn(B, K, LATENT_DIM)
    ids = torch.randint(0, VOCAB, (B, L))
    mask = torch.ones(B, L, dtype=torch.long)
    return z, ids, mask


@pytest.mark.parametrize("deep_inject", [False, True])
def test_forward_shape(deep_inject):
    dec = make_decoder(deep_inject)
    z, ids, mask = make_batch()
    logits = dec(ids, z, mask)
    assert logits.shape == (B, L, VOCAB)


@pytest.mark.parametrize("deep_inject", [False, True])
def test_generate_shape(deep_inject):
    dec = make_decoder(deep_inject).eval()
    z, _, _ = make_batch()
    out = dec.generate(z, max_len=L, strategy="greedy")
    assert out.shape == (B, L)
    assert out.dtype == torch.long


def test_kv_proj_built_only_when_deep_inject():
    assert make_decoder(False).kv_proj is None
    dec = make_decoder(True)
    assert dec.kv_proj is not None
    # One key and one value vector per layer for each latent token.
    assert dec.kv_proj.out_features == N_LAYER * 2 * HIDDEN


def test_gradient_flows_to_kv_proj():
    dec = make_decoder(True)
    z, ids, mask = make_batch()
    logits = dec(ids, z, mask)
    logits.sum().backward()
    grad = dec.kv_proj.weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_deep_inject_changes_logits():
    """The key/value memory affects the decoder's output."""
    dec = make_decoder(True).eval()
    z, ids, mask = make_batch()
    with torch.no_grad():
        logits = dec(ids, z, mask)
        # Zeroing the projection changes the memory, so the logits must
        # change unless past_key_values is being ignored.
        dec.kv_proj.weight.zero_()
        dec.kv_proj.bias.zero_()
        logits_zeroed = dec(ids, z, mask)
    assert not torch.allclose(logits, logits_zeroed, atol=1e-5)


@pytest.mark.parametrize("deep_inject", [False, True])
def test_forward_generate_first_token_parity(deep_inject):
    """The first greedily generated token equals the argmax of the first
    teacher-forced logit, since both see the same inputs."""
    dec = make_decoder(deep_inject).eval()
    z, ids, mask = make_batch()
    with torch.no_grad():
        fwd_logits = dec(ids, z, mask)  # (B, L, V)
        gen = dec.generate(z, max_len=1, strategy="greedy")  # (B, 1)
    assert torch.equal(fwd_logits[:, 0, :].argmax(dim=-1), gen[:, 0])


def test_generate_respects_eos():
    dec = make_decoder(True).eval()
    z, _, _ = make_batch()
    eos = 5
    out = dec.generate(z, max_len=L, strategy="greedy", eos_token_id=eos)
    assert out.shape == (B, L)
    for row in out:
        hits = (row == eos).nonzero()
        if len(hits) > 0:
            # Everything after the first EOS is EOS.
            first = hits[0].item()
            assert (row[first:] == eos).all()
