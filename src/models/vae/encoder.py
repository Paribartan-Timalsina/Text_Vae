"""VAE encoder: a frozen pretrained transformer with a learned attention pool.

A frozen backbone (BERT, Flan-T5) produces token-level hidden states. K
learnable queries cross-attend to those states, in the style of the Perceiver
(Jaegle et al., 2021), and each pooled query is projected to the mean and
log-variance of one latent token. The posterior parameters therefore have
shape ``(B, K, latent_dim)``. Only the pooling and projection layers are
trained.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.pretrained import load_pretrained_encoder_model


class VAEEncoder(nn.Module):
    """Frozen backbone followed by a query-based attention pool.

    Parameters
    ----------
    model_name : str
        HuggingFace model id, e.g. ``"bert-base-cased"``.
    latent_dim : int
        Dimensionality of each latent token.
    num_latent_tokens : int
        Number of learnable queries K, i.e. latent tokens per sentence.
    num_heads : int
        Attention heads in the cross-attention pool.
    dropout : float
        Dropout in the cross-attention pool.
    vocab_size : int
        Size of the encoder tokenizer. The backbone's input embeddings are
        resized to it so that added special tokens are in range.
    unfreeze_top_n : int
        Number of top backbone layers left trainable (0 keeps it frozen).
    """

    def __init__(
        self,
        model_name: str,
        latent_dim: int,
        num_latent_tokens: int,
        num_heads: int,
        dropout: float,
        vocab_size: int,
        unfreeze_top_n: int = 0,
    ) -> None:
        super().__init__()
        self.num_latent_tokens = num_latent_tokens

        self.backbone = load_pretrained_encoder_model(model_name, freeze=True)
        if self.backbone.get_input_embeddings().weight.size(0) != vocab_size:
            self.backbone.resize_token_embeddings(vocab_size)
            # Resizing creates new trainable rows; freeze them again.
            self.backbone.requires_grad_(False)
        # BERT-style configs call the width hidden_size, T5-style ones d_model.
        cfg = self.backbone.config
        hidden = getattr(cfg, "hidden_size", None) or cfg.d_model

        if unfreeze_top_n > 0:
            self._unfreeze_top_layers(unfreeze_top_n)

        self.latent_queries = nn.Parameter(
            torch.randn(1, num_latent_tokens, hidden) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_norm_q = nn.LayerNorm(hidden)
        self.cross_attn_norm_kv = nn.LayerNorm(hidden)

        self.proj = nn.Linear(hidden, latent_dim)
        self.mu_head = nn.Linear(latent_dim, latent_dim)
        self.logvar_head = nn.Linear(latent_dim, latent_dim)

    def _unfreeze_top_layers(self, n: int) -> None:
        """Make the top *n* backbone layers trainable."""
        enc = getattr(self.backbone, "encoder", None)
        layers = getattr(enc, "layer", None) if enc is not None else None
        if layers is None:
            return
        for layer in list(layers)[-n:]:
            for p in layer.parameters():
                p.requires_grad_(True)

    def forward(
        self,
        token_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of token ids to posterior parameters.

        Parameters
        ----------
        token_ids : Tensor (B, L)
        mask : Tensor (B, L)
            1 for real tokens, 0 for padding.

        Returns
        -------
        (mu, log_var), each of shape ``(B, K, latent_dim)``.
        """
        B = token_ids.size(0)
        pad_mask = mask == 0

        out = self.backbone(input_ids=token_ids, attention_mask=mask.long())
        hidden = out.last_hidden_state  # (B, L, H)

        queries = self.latent_queries.expand(B, -1, -1)  # (B, K, H)
        q = self.cross_attn_norm_q(queries)
        kv = self.cross_attn_norm_kv(hidden)
        pooled, _ = self.cross_attn(q, kv, kv, key_padding_mask=pad_mask)
        pooled = queries + pooled

        h = self.proj(pooled)  # (B, K, latent_dim)
        mu = self.mu_head(h)
        log_var = self.logvar_head(h).clamp(-6.0, 4.0)
        return mu, log_var
