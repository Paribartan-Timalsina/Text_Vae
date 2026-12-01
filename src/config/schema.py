"""Frozen dataclass definitions for all configuration sections."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from typing import Optional


@dataclass(frozen=True)
class PathConfig:
    """Filesystem paths for data, checkpoints, and outputs."""

    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    latent_dir: str = "latents"
    output_dir: str = "outputs"


@dataclass(frozen=True)
class EncoderConfig:
    """Pretrained encoder settings."""

    model_name: str = "bert-base-uncased"  # HuggingFace model id.
    hidden_dim: int = 768
    max_context_len: int = 384  # SQuAD context length, in tokens.
    max_question_len: int = 64  # SQuAD question length, in tokens.
    unfreeze_top_n: int = 0  # Top encoder layers left trainable (0 = frozen).


@dataclass(frozen=True)
class DecoderConfig:
    """Pretrained causal-LM decoder and latent-injection settings.

    The decoder weights are frozen. Only the latent-injection projections are
    trained, plus LoRA adapters when ``use_lora`` is set.
    """

    model_name: str = "gpt2"  # HuggingFace causal-LM id.
    max_answer_len: int = 50  # Reconstruction target length, in decoder tokens.

    # Add a projection of the pooled latent to every input token embedding.
    latent_pos_inject: bool = True

    # LoRA adapters on the decoder. Without them the decoder has no trainable
    # weights of its own and can only use z through the injection projections.
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05

    # Inject the latent into every decoder layer as key/value memory
    # (past_key_values), as in Optimus and LangVAE. When False the latent only
    # enters at the input layer.
    deep_inject: bool = True

    # Fan-out length M. 0 maps each of the K latent tokens to one memory slot
    # per layer. M > 0 pools the latent to a single vector and expands it into
    # M slots, so the decoder has M positions to attend to instead of one.
    # kv_proj then has latent_dim * n_layer * 2 * n_kv_head * head_dim * M
    # weights (about 118M for GPT-2 at M=50). Requires deep_inject.
    kv_fanout_len: int = 0

    # How the fan-out reaches the decoder (requires deep_inject and
    # kv_fanout_len > 0):
    #   "kv"     per-layer key/value memory. On rotary-position decoders the
    #            keys are rotated to their cache positions first.
    #   "prefix" M soft-prompt embeddings prepended to the input. The decoder
    #            applies its own position encoding, so no rotation is needed.
    #   "auto"   "prefix" for rotary-position decoders, "kv" otherwise.
    fanout_mode: str = "auto"

    # Load dtype for the decoder: "float32", "float16" or "bfloat16". The
    # injection layers stay in float32 and their outputs are cast on the way in.
    torch_dtype: str = "float32"
    load_in_4bit: bool = False  # 4-bit NF4 quantisation (needs bitsandbytes).
    device_map: Optional[str] = None  # HF device_map, e.g. "auto".


@dataclass(frozen=True)
class VAEArchConfig:
    """VAE architecture hyperparameters."""

    latent_dim: int = 128  # Dimensionality of each latent token.
    num_latent_tokens: int = 16  # K, the number of latent tokens per sentence.
    num_heads: int = 8  # Heads in the encoder's cross-attention pool.
    dropout: float = 0.1  # Dropout in the cross-attention pool.
    max_answer_len: int = 50  # Encoder-side sequence length, in tokens.

    # Bag-of-words head predicting the target's tokens from z alone
    # (Zhao et al., 2017). Trained through vae_training.bow_loss_weight.
    use_bow_head: bool = False

    # Not read by the model. Kept so that configs stored in existing
    # checkpoints still load.
    embed_dim: int = 768
    num_layers: int = 4
    decoder_num_layers: Optional[int] = None
    latent_pos_inject: bool = True


@dataclass(frozen=True)
class VAETrainingConfig:
    """VAE training hyperparameters."""

    # "squad_v2" reconstructs SQuAD v2 answer spans. "entailment_bank"
    # reconstructs EntailmentBank explanatory sentences, the corpus used by
    # LangVAE (Carvalho et al., 2025).
    dataset: str = "squad_v2"

    learning_rate: float = 1e-3  # AdamW peak learning rate.
    batch_size: int = 50
    epochs: int = 50
    patience: int = 10  # Early-stopping patience, in validation checks.
    warmup_steps: int = 500  # Linear LR warmup.
    weight_decay: float = 0.01
    grad_clip_max_norm: float = 5.0
    grad_accum_steps: int = 1
    ema_decay: float = 0.999
    val_every_n_steps: int = 500

    # KL weight schedule. "monotonic" ramps linearly from beta_start to
    # beta_end over beta_warmup_steps. "cyclical" (Fu et al., 2019) repeats the
    # ramp beta_cycles times, spending beta_cycle_ratio of each cycle ramping.
    beta_start: float = 0.0
    beta_end: float = 0.01
    beta_schedule: str = "monotonic"
    beta_warmup_steps: int = 5000
    beta_cycles: int = 40
    beta_cycle_ratio: float = 0.5

    # KL below target_kl (in nats) is not penalised; None penalises all of it.
    target_kl: Optional[float] = None
    # Per-dimension KL floor (Kingma et al., 2016). 0 disables it.
    free_bits: float = 0.0

    # With probability noise_aug_prob, add Gaussian noise of this std to z
    # before decoding.
    noise_aug_sigma: float = 0.0
    noise_aug_prob: float = 0.0

    # SQuAD only. Fraction of unanswerable examples kept in the training set,
    # and the weight of their reconstruction loss.
    null_train_fraction: float = 0.10
    null_loss_weight: float = 0.1

    # Probability of masking each teacher-forced input token (Bowman et al.,
    # 2016), which makes the decoder rely on z rather than on the gold prefix.
    word_dropout: float = 0.2

    # Weight of the bag-of-words loss (requires vae_arch.use_bow_head).
    bow_loss_weight: float = 0.0

    # Weight of a second decoding pass in which every input token is masked,
    # so the sentence has to be reconstructed from z alone.
    zforce_weight: float = 0.3

    # Weight of the self-distillation term KL(teacher || student). The
    # teacher-forced pass is the teacher and the fully masked pass is the
    # student. Both distributions are softened by consistency_temp.
    consistency_weight: float = 0.0
    consistency_temp: float = 1.0


@dataclass(frozen=True)
class QualityGateConfig:
    """Thresholds for the latent quality checks run before export."""

    min_recon_accuracy: float = 0.85  # Teacher-forced token accuracy.
    min_mean_kl: float = 1.0  # Lower bound on KL, in nats.
    min_active_dims: int = 64  # Latent coordinates with variance above threshold.
    min_centroid_distance: float = 0.5  # Answerable vs. unanswerable centroids (L2).
    active_dim_variance_threshold: float = 0.1
    max_dead_slots: int = 0  # Latent tokens with no active coordinate.
    min_active_in_any_slot: int = 1  # Active coordinates in the weakest token.


@dataclass(frozen=True)
class Config:
    """Top-level configuration combining all sections."""

    seed: int = 42
    paths: PathConfig = field(default_factory=PathConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    vae_arch: VAEArchConfig = field(default_factory=VAEArchConfig)
    vae_training: VAETrainingConfig = field(default_factory=VAETrainingConfig)
    quality_gate: QualityGateConfig = field(default_factory=QualityGateConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        def _checked(dc_cls, data: dict) -> dict:
            valid = {f.name for f in fields(dc_cls)}
            unknown = set(data) - valid
            if unknown:
                raise ValueError(
                    f"Unknown keys for {dc_cls.__name__}: {sorted(unknown)}. "
                    f"Valid keys: {sorted(valid)}"
                )
            return data

        return cls(
            seed=d.get("seed", 42),
            paths=PathConfig(**_checked(PathConfig, d.get("paths", {}))),
            encoder=EncoderConfig(**_checked(EncoderConfig, d.get("encoder", {}))),
            decoder=DecoderConfig(**_checked(DecoderConfig, d.get("decoder", {}))),
            vae_arch=VAEArchConfig(**_checked(VAEArchConfig, d.get("vae_arch", {}))),
            vae_training=VAETrainingConfig(
                **_checked(VAETrainingConfig, d.get("vae_training", {}))
            ),
            quality_gate=QualityGateConfig(
                **_checked(QualityGateConfig, d.get("quality_gate", {}))
            ),
        )
