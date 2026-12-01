"""VAE decoder: a frozen pretrained causal LM conditioned on the latent.

The generator is a pretrained ``AutoModelForCausalLM`` (GPT-2, OPT, Qwen,
Llama, Mistral) with frozen weights, following LangVAE (Carvalho et al., 2025).
Only the projections that inject the latent are trained, plus optional LoRA
adapters. The latent ``z`` of shape ``(B, K, latent_dim)`` can reach the
decoder through three routes:

* a soft-prompt prefix of K embeddings prepended to the input (always on);
* a pooled context vector added to every input token embedding
  (``latent_pos_inject``);
* per-layer key/value memory passed as ``past_key_values`` (``deep_inject``),
  optionally fanned out to M slots per layer (``kv_fanout_len``).

For decoders with rotary position embeddings the fan-out can instead be sent
through M extra prefix embeddings (``fanout_mode="prefix"``).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

logger = logging.getLogger(__name__)


def _lora_target_modules(model_name: str) -> list[str]:
    """Default LoRA target modules for a decoder family."""
    name = model_name.lower()
    if "gpt2" in name or "gpt-2" in name:
        # c_proj matches both the attention and the MLP output projection.
        return ["c_attn", "c_proj", "c_fc"]
    return ["q_proj", "v_proj"]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map ``(x1, x2)`` to ``(-x2, x1)`` on the last dimension, as in RoPE."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _find_rotary_emb(module: nn.Module):
    """Return the first ``rotary_emb`` submodule of *module*, or None.

    The search is recursive so it also works through a PEFT wrapper.
    """
    rot = getattr(module, "rotary_emb", None)
    if rot is not None:
        return rot
    for child in module.children():
        found = _find_rotary_emb(child)
        if found is not None:
            return found
    return None


def _decoder_uses_rope(cfg) -> bool:
    """Whether the decoder uses rotary position embeddings (RoPE).

    RoPE rotates keys and queries by their position inside attention. Keys
    injected through ``past_key_values`` skip that step, so they have to be
    rotated explicitly or routed through the input prefix instead.
    """
    if getattr(cfg, "rope_theta", None) is not None:
        return True
    if getattr(cfg, "rope_scaling", None) is not None:
        return True
    mt = (getattr(cfg, "model_type", "") or "").lower()
    return mt in {
        "llama", "qwen2", "qwen2_moe", "qwen3", "mistral", "mixtral",
        "gemma", "gemma2", "phi", "phi3", "gptneox", "falcon",
    }


def _build_cache(layers: tuple) -> object:
    """Wrap ``((key, value), ...)`` layers in a ``DynamicCache`` when the
    installed transformers version provides one.

    The cache is filled with ``update`` because ``from_legacy_cache`` does not
    exist in transformers 5.x.
    """
    try:
        from transformers import DynamicCache
    except ImportError:
        return layers
    cache = DynamicCache()
    for idx, (k, v) in enumerate(layers):
        cache.update(k, v, idx)
    return cache


class VAEDecoder(nn.Module):
    """Frozen causal LM that reconstructs text from the latent ``z``.

    :meth:`forward` returns logits ``(B, L, vocab_size)`` over the decoder
    tokenizer's vocabulary, produced by the pretrained LM head.
    """

    def __init__(
        self,
        model_name: str,
        latent_dim: int,
        num_latent_tokens: int,
        max_answer_len: int,
        latent_pos_inject: bool = True,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        deep_inject: bool = False,
        kv_fanout_len: int = 0,
        torch_dtype: str = "float32",
        load_in_4bit: bool = False,
        device_map: str | None = None,
        fanout_mode: str = "auto",
    ) -> None:
        super().__init__()
        self.num_latent_tokens = num_latent_tokens
        self.max_answer_len = max_answer_len
        self.latent_pos_inject = latent_pos_inject

        # The injection layers stay in float32; their outputs are cast to the
        # decoder's dtype when they are injected.
        self.compute_dtype = getattr(torch, torch_dtype)

        load_kwargs: dict = {"torch_dtype": self.compute_dtype}
        if device_map is not None:
            load_kwargs["device_map"] = device_map
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.compute_dtype,
            )
        lm = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        lm.eval()
        lm.requires_grad_(False)

        if use_lora:
            from peft import LoraConfig, get_peft_model, TaskType

            if load_in_4bit:
                from peft import prepare_model_for_kbit_training

                lm = prepare_model_for_kbit_training(lm)
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=_lora_target_modules(model_name),
            )
            lm = get_peft_model(lm, lora_cfg)
            logger.info("Attached LoRA adapters to decoder %s", model_name)

        self.lm = lm
        cfg = lm.config
        self.hidden = cfg.hidden_size
        self.vocab_size = cfg.vocab_size
        # The input embedding width can differ from the hidden size (OPT-350m
        # embeds at 512 and projects to 1024). Prefix, context and mask
        # embeddings live at the embedding width; key/value memory uses the
        # hidden size.
        self.embed_dim = self._input_embeddings().weight.shape[1]

        self.latent_proj = nn.Linear(latent_dim, self.embed_dim)
        self.prefix_pos_embed = nn.Parameter(
            torch.randn(1, num_latent_tokens, self.embed_dim) * 0.02
        )
        # Learned embedding that stands in for input tokens removed by word
        # dropout.
        self.mask_embed = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
        if latent_pos_inject:
            self.latent_context_proj = nn.Linear(latent_dim, self.embed_dim)
        else:
            self.latent_context_proj = None

        resolved_mode = fanout_mode
        if fanout_mode == "auto":
            resolved_mode = "prefix" if _decoder_uses_rope(cfg) else "kv"
        elif fanout_mode not in ("kv", "prefix"):
            raise ValueError(f"fanout_mode must be auto/kv/prefix; got {fanout_mode!r}")

        # Key/value memory on a RoPE decoder needs the model's own rotary module
        # to rotate the injected keys. It is kept in a plain list so that it is
        # not registered a second time as a submodule.
        self.rope_kv = False
        self._rotary_emb: list = []
        if resolved_mode == "kv" and _decoder_uses_rope(cfg):
            rot = _find_rotary_emb(self.lm)
            if rot is not None:
                self.rope_kv = True
                self._rotary_emb = [rot]
                logger.info("RoPE-aware KV fan-out enabled for %s", model_name)
            else:
                logger.warning(
                    "No rotary_emb module found in %s; using prefix fan-out instead.",
                    model_name,
                )
                resolved_mode = "prefix"

        self.kv_fanout = deep_inject and kv_fanout_len > 0 and resolved_mode == "kv"
        self.prefix_fanout = deep_inject and kv_fanout_len > 0 and resolved_mode == "prefix"
        self.kv_mem_len = kv_fanout_len if self.kv_fanout else num_latent_tokens
        self.fanout_prefix_len = kv_fanout_len if self.prefix_fanout else 0
        self.prefix_len = num_latent_tokens + self.fanout_prefix_len

        self.kv_proj = None
        self.kv_dropout = None
        self.fanout_prefix_proj = None
        self.fanout_dropout = None

        if self.prefix_fanout:
            self.fanout_prefix_proj = nn.Linear(latent_dim, kv_fanout_len * self.embed_dim)
            self.fanout_dropout = nn.Dropout(0.1)
            logger.info(
                "Prefix fan-out: %d soft-prompt tokens for %s", kv_fanout_len, model_name,
            )
        elif deep_inject:
            self.n_layer = getattr(cfg, "n_layer", None) or cfg.num_hidden_layers
            n_head = getattr(cfg, "n_head", None) or cfg.num_attention_heads
            n_kv_head = getattr(cfg, "num_key_value_heads", None) or n_head
            self.n_kv_head = n_kv_head
            self.kv_head_dim = self.hidden // n_head
            self.kv_proj = nn.Linear(
                latent_dim,
                self.n_layer * 2 * n_kv_head * self.kv_head_dim * self.kv_mem_len
                if self.kv_fanout
                else self.n_layer * 2 * n_kv_head * self.kv_head_dim,
            )
            self.kv_dropout = nn.Dropout(0.1) if self.kv_fanout else None
            kv_params = self.kv_proj.weight.numel()
            if kv_params > 1_500_000_000:
                logger.warning(
                    "kv_proj has %.1fB parameters (kv_fanout_len=%d on %s); "
                    "consider lowering decoder.kv_fanout_len.",
                    kv_params / 1e9, self.kv_mem_len, model_name,
                )
            else:
                logger.info(
                    "kv_proj: %.0fM parameters (kv_fanout_len=%d)",
                    kv_params / 1e6, self.kv_mem_len,
                )

    def _input_embeddings(self) -> nn.Module:
        return self.lm.get_input_embeddings()

    def _prefix(self, z: torch.Tensor) -> torch.Tensor:
        """Project ``z`` to prefix embeddings ``(B, prefix_len, embed_dim)``.

        The prefix holds the K latent tokens, followed in prefix fan-out mode
        by ``fanout_prefix_len`` embeddings expanded from the pooled latent.
        """
        if z.dim() != 3 or z.size(1) != self.num_latent_tokens:
            raise ValueError(
                f"Decoder expects z of shape (B, {self.num_latent_tokens}, latent_dim); "
                f"got {tuple(z.shape)}"
            )
        prefix = self.latent_proj(z) + self.prefix_pos_embed  # (B, K, E)
        if self.prefix_fanout:
            pooled = z.mean(dim=1)  # (B, latent_dim)
            fan = self.fanout_dropout(self.fanout_prefix_proj(pooled))
            fan = fan.view(z.size(0), self.fanout_prefix_len, self.embed_dim)
            prefix = torch.cat([prefix, fan], dim=1)  # (B, K + M, E)
        return prefix.to(self.compute_dtype)

    def _context(self, z: torch.Tensor) -> torch.Tensor | None:
        """Pooled latent projected to the embedding width, ``(B, 1, embed_dim)``."""
        if self.latent_context_proj is None:
            return None
        ctx = self.latent_context_proj(z.mean(dim=1, keepdim=True))
        return ctx.to(self.compute_dtype)

    def _past_kv(self, z: torch.Tensor) -> object | None:
        """Project ``z`` to per-layer key/value memory.

        Returns None when key/value injection is disabled. A new cache is built
        on every call because the decoder appends to it in place.
        """
        if self.kv_proj is None:
            return None
        B, K, _ = z.shape
        if self.kv_fanout:
            M = self.kv_mem_len
            pooled = z.mean(dim=1)  # (B, latent_dim)
            kv = self.kv_dropout(self.kv_proj(pooled))
            kv = kv.view(B, self.n_layer, 2, self.n_kv_head, M, self.kv_head_dim)
            kv = kv.permute(1, 2, 0, 3, 4, 5)  # (n_layer, 2, B, n_kv_head, M, hd)
        else:
            kv = self.kv_proj(z)
            kv = kv.view(B, K, self.n_layer, 2, self.n_kv_head, self.kv_head_dim)
            kv = kv.permute(2, 3, 0, 4, 1, 5)  # (n_layer, 2, B, n_kv_head, K, hd)
        kv = kv.to(self.compute_dtype)
        if self.rope_kv:
            # The memory occupies cache positions 0..M-1 and the real tokens
            # follow from position M. Rotate the keys to those positions so
            # they line up with the rotated queries. RoPE leaves values as-is.
            mem_len = kv.shape[4]
            pos = torch.arange(mem_len, device=kv.device).unsqueeze(0)  # (1, M)
            cos, sin = self._rotary_emb[0](kv, pos)  # (1, M, head_dim)
            cos = cos[0].to(kv.dtype)
            sin = sin[0].to(kv.dtype)
            keys = kv[:, 0]  # (n_layer, B, n_kv_head, M, hd)
            keys = keys * cos + _rotate_half(keys) * sin
            kv = torch.stack([keys, kv[:, 1]], dim=1)
        layers = tuple(
            (kv[layer][0].contiguous(), kv[layer][1].contiguous())
            for layer in range(self.n_layer)
        )
        return _build_cache(layers)

    def forward(
        self,
        token_ids: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        word_dropout: float = 0.0,
        mask_token_id: int | None = None,
    ) -> torch.Tensor:
        """Teacher-forced decoding. Returns logits ``(B, L, vocab_size)``.

        The prefix is prepended to the embeddings of ``token_ids`` and the
        output is sliced so that position ``i`` predicts ``token_ids[:, i]``.

        During training, each real input token is replaced by the learned mask
        embedding with probability ``word_dropout`` (Bowman et al., 2016). The
        targets are unchanged. At ``word_dropout=1.0`` the decoder sees no gold
        tokens and has to reconstruct the sentence from ``z``. Word dropout is
        only applied when ``mask_token_id`` is given.
        """
        B, L = token_ids.shape
        P = self.prefix_len

        tok_emb = self._input_embeddings()(token_ids)  # (B, L, E)
        if self.training and word_dropout > 0.0 and mask_token_id is not None:
            real = mask > 0
            drop = (torch.rand_like(token_ids, dtype=torch.float) < word_dropout) & real
            tok_emb = torch.where(
                drop.unsqueeze(-1), self.mask_embed.to(tok_emb.dtype), tok_emb
            )
        ctx = self._context(z)
        if ctx is not None:
            tok_emb = tok_emb + ctx

        prefix = self._prefix(z)
        inputs_embeds = torch.cat([prefix, tok_emb], dim=1)  # (B, P + L, E)

        attn = torch.cat(
            [torch.ones(B, P, dtype=mask.dtype, device=mask.device), mask], dim=1
        )
        past = self._past_kv(z)
        if past is not None:
            # The memory slots sit in front of the sequence and are always
            # visible.
            M = self.kv_mem_len
            attn = torch.cat(
                [torch.ones(B, M, dtype=mask.dtype, device=mask.device), attn], dim=1
            )
        out = self.lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            past_key_values=past,
            use_cache=past is not None,
        )
        # The last prefix position predicts token 0, so the L predictions start
        # at index P - 1.
        return out.logits[:, P - 1 : P - 1 + L, :]

    @torch.no_grad()
    def generate(
        self,
        z: torch.Tensor,
        max_len: int,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate ``(B, max_len)`` token ids from ``z``.

        Each step re-encodes the prefix and the tokens generated so far instead
        of threading a growing cache, which keeps the positions identical to
        those seen in :meth:`forward`. Sequences that have emitted
        ``eos_token_id`` are padded with it.
        """
        B = z.size(0)
        device = z.device
        ctx = self._context(z)
        prefix = self._prefix(z)
        embed = self._input_embeddings()

        generated: list[torch.Tensor] = []
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        cur_ids: torch.Tensor | None = None  # (B, t)

        for step in range(max_len):
            if cur_ids is None:
                inp = prefix
            else:
                tok_emb = embed(cur_ids)
                if ctx is not None:
                    tok_emb = tok_emb + ctx
                inp = torch.cat([prefix, tok_emb], dim=1)
            past = self._past_kv(z)
            attn_len = inp.size(1) + (self.kv_mem_len if past is not None else 0)
            attn = torch.ones(inp.size(0), attn_len, dtype=torch.long, device=device)
            out = self.lm(
                inputs_embeds=inp,
                attention_mask=attn,
                past_key_values=past,
                use_cache=past is not None,
            )
            logits = out.logits[:, -1, :]

            next_id = self._sample(logits, strategy, temperature, top_p)
            if eos_token_id is not None:
                next_id = torch.where(
                    finished, torch.full_like(next_id, eos_token_id), next_id
                )
                finished = finished | (next_id == eos_token_id)
            generated.append(next_id)
            if eos_token_id is not None and bool(finished.all().item()):
                remaining = max_len - (step + 1)
                if remaining > 0:
                    pad = torch.full((B,), eos_token_id, dtype=next_id.dtype, device=device)
                    generated.extend([pad] * remaining)
                break

            nxt = next_id.unsqueeze(1)
            cur_ids = nxt if cur_ids is None else torch.cat([cur_ids, nxt], dim=1)

        return torch.stack(generated, dim=1)  # (B, max_len)

    @staticmethod
    def _sample(
        logits: torch.Tensor, strategy: str, temperature: float, top_p: float
    ) -> torch.Tensor:
        """Pick the next token: argmax for ``"greedy"``, otherwise nucleus sampling."""
        if strategy == "greedy":
            return logits.argmax(dim=-1)
        scaled = logits / max(temperature, 1e-8)
        probs = F.softmax(scaled, dim=-1)
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        cumsum = sorted_probs.cumsum(dim=-1)
        cutoff = (cumsum - sorted_probs) > top_p
        sorted_probs[cutoff] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        sampled = torch.multinomial(sorted_probs, 1).squeeze(-1)
        return sorted_idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
