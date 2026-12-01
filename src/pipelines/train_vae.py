"""Training loop for the SequenceVAE."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch

from src.config.schema import Config
from src.config.seed import seed_everything
from src.data.tokenization import create_decoder_tokenizer, create_tokenizer
from src.evaluation.squad_metrics import compute_squad_metrics, token_f1
from src.evaluation.text_metrics import compute_bleu_multiref
from src.models.vae.vae import SequenceVAE
from src.models.vae.loss import compute_beta, compute_cyclical_beta
from src.training.ema import EMAManager
from src.training.optimizer import create_optimizer, create_scheduler
from src.training.grad_utils import clip_gradients, accumulation_step
from src.training.checkpoint import save_checkpoint
from src.utils.logging import init_wandb, log_wandb, log_wandb_table, finish_wandb

logger = logging.getLogger(__name__)


def _validate(
    vae: SequenceVAE,
    val_loader,
    device: torch.device,
    beta: float = 1.0,
    free_bits: float = 0.0,
    target_kl: float | None = None,
    bow_weight: float = 0.0,
    tokenizer=None,
    dec_tokenizer=None,
) -> dict[str, float]:
    """Run one pass over *val_loader* and return averaged metrics.

    The loss terms are computed with teacher forcing. When *tokenizer* is
    given, each example is also decoded autoregressively from its posterior
    mean and scored against the reference with exact match, token F1 and BLEU.

    Every example is decoded a second time from the latent of another example
    in the batch. ``f1_gap`` is the F1 lost by that swap: a gap near zero means
    the decoder is ignoring z. Up to 25 decoded examples are returned under the
    ``_samples`` key for logging.
    """
    vae.eval()
    totals: dict[str, float] = {
        "total": 0.0, "recon": 0.0, "kl": 0.0, "bow": 0.0, "true_kl": 0.0,
    }
    n_batches = 0
    all_preds: list[str] = []
    all_refs: list[list[str]] = []
    all_preds_shuf: list[str] = []

    eos_token_id = None
    if dec_tokenizer is not None:
        eos_token_id = getattr(dec_tokenizer, "eos_token_id", None)
    gen_max_len = vae.config.decoder.max_answer_len

    with torch.no_grad():
        for batch in val_loader:
            answer_ids = batch["answer_ids"].to(device)
            answer_mask = batch["answer_mask"].to(device)
            dec_ids = batch["dec_answer_ids"].to(device)
            dec_mask = batch["dec_answer_mask"].to(device)
            logits, _, mu, log_var, loss_dict = vae(
                answer_ids,
                answer_mask,
                dec_ids,
                dec_mask,
                beta=beta,
                free_bits=free_bits,
                target_kl=target_kl,
                bow_weight=bow_weight,
            )
            for k in ("total", "recon", "kl", "bow"):
                totals[k] += loss_dict[k].item()
            # KL without the free-bits floor.
            kl_raw = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            totals["true_kl"] += kl_raw.mean(dim=0).sum().item()
            n_batches += 1

            if tokenizer is not None and "all_answer_texts" in batch:
                pred_ids = vae.decode_to_tokens(
                    mu, strategy="greedy", max_len=gen_max_len, eos_token_id=eos_token_id
                )

                # Rolling by one gives every example another example's latent.
                mu_shuf = torch.roll(mu, shifts=1, dims=0) if mu.size(0) > 1 else mu
                pred_ids_shuf = vae.decode_to_tokens(
                    mu_shuf, strategy="greedy", max_len=gen_max_len,
                    eos_token_id=eos_token_id,
                )

                for i in range(pred_ids.size(0)):
                    pred_text = dec_tokenizer.decode(
                        pred_ids[i].tolist(), skip_special_tokens=True
                    ).strip()
                    all_preds.append(pred_text)
                    all_refs.append(batch["all_answer_texts"][i])
                    all_preds_shuf.append(
                        dec_tokenizer.decode(
                            pred_ids_shuf[i].tolist(), skip_special_tokens=True
                        ).strip()
                    )

    if n_batches == 0:
        return totals

    result = {k: v / n_batches for k, v in totals.items()}

    if tokenizer is not None and all_preds:
        squad = compute_squad_metrics(all_preds, all_refs)
        result["em"] = squad["em"]
        result["f1"] = squad["f1"]
        result["has_ans_em"] = squad["has_ans_em"]
        result["has_ans_f1"] = squad["has_ans_f1"]

        if all_preds_shuf:
            squad_shuf = compute_squad_metrics(all_preds_shuf, all_refs)
            result["f1_shuffled"] = squad_shuf["f1"]
            result["f1_gap"] = squad["f1"] - squad_shuf["f1"]
            result["has_ans_f1_shuffled"] = squad_shuf["has_ans_f1"]
            result["has_ans_f1_gap"] = squad["has_ans_f1"] - squad_shuf["has_ans_f1"]

        # BLEU is computed over answerable examples only, since unanswerable
        # ones have empty references.
        ans_preds, ans_refs = [], []
        for pred, golds in zip(all_preds, all_refs):
            if bool(golds) and any(g.strip() for g in golds):
                ans_preds.append(pred)
                ans_refs.append(golds)
        bleu = compute_bleu_multiref(ans_preds, ans_refs)
        result["has_ans_bleu"] = bleu.get("bleu", float("nan"))

        ans_rows, null_rows = [], []
        for pred, golds in zip(all_preds, all_refs):
            gold0 = golds[0] if golds else ""
            answerable = bool(golds) and any(g.strip() for g in golds)
            if answerable:
                f1 = max(token_f1(pred, g) for g in golds)
            else:
                f1 = float(pred.strip() == "")
            row = [gold0, pred, "yes" if answerable else "no", round(f1, 3)]
            (ans_rows if answerable else null_rows).append(row)
        result["_samples"] = ans_rows[:20] + null_rows[:5]  # type: ignore[assignment]

    return result


def train_vae(
    config: Config,
    device: Optional[torch.device] = None,
    train_loader=None,
    val_loader=None,
) -> dict[str, float]:
    """Train the SequenceVAE and return the last validation metrics.

    The checkpoint with the best validation F1 is written to
    ``<paths.checkpoint_dir>/vae_best.pt`` with EMA weights.

    Parameters
    ----------
    config : Config
    device : torch.device, optional
        Defaults to CUDA when available.
    train_loader, val_loader : DataLoader, optional
        Built from ``config.vae_training.dataset`` unless both are given.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(config.seed)

    tokenizer = create_tokenizer(config.encoder.model_name)
    dec_tokenizer = create_decoder_tokenizer(config.decoder.model_name)

    if train_loader is None or val_loader is None:
        from src.data.loaders import create_vae_dataloaders

        train_loader, val_loader = create_vae_dataloaders(
            config,
            tokenizer,
            null_train_fraction=config.vae_training.null_train_fraction,
        )

    vae = SequenceVAE(config, encoder_vocab_size=len(tokenizer)).to(device)

    tc = config.vae_training

    # Word dropout is switched on by passing the decoder a token id. Not every
    # tokenizer has a mask token (GPT-2 does not), so fall back to unk, then
    # eos.
    word_dropout_id = getattr(dec_tokenizer, "mask_token_id", None)
    if word_dropout_id is None:
        word_dropout_id = getattr(dec_tokenizer, "unk_token_id", None)
    if word_dropout_id is None:
        word_dropout_id = getattr(dec_tokenizer, "eos_token_id", None)
    if tc.word_dropout > 0.0 and word_dropout_id is None:
        logger.warning(
            "word_dropout=%.2f requested but the decoder tokenizer has no "
            "mask, unk or eos token; word dropout is disabled.", tc.word_dropout,
        )

    # No weight decay on biases or on the variational heads. Decaying the
    # heads shrinks mu and log_var towards zero, which pulls the posterior
    # towards the prior independently of the data.
    _no_decay = {"bias", "mu_head", "logvar_head"}
    param_groups = [
        {
            "params": [
                p
                for n, p in vae.named_parameters()
                if not any(nd in n for nd in _no_decay) and p.requires_grad
            ],
            "weight_decay": tc.weight_decay,
        },
        {
            "params": [
                p
                for n, p in vae.named_parameters()
                if any(nd in n for nd in _no_decay) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = create_optimizer(
        param_groups, lr=tc.learning_rate, weight_decay=tc.weight_decay
    )

    # The scheduler advances once per optimizer update, not once per batch.
    steps_per_epoch = max(len(train_loader), 1)
    total_optimizer_steps = (tc.epochs * steps_per_epoch) // max(tc.grad_accum_steps, 1)
    scheduler = create_scheduler(optimizer, tc.warmup_steps, total_optimizer_steps)

    ema = EMAManager(vae, decay=tc.ema_decay, start_step=0)

    init_wandb(config.to_dict(), project="latent-diffusion-text-vae")

    # Checkpoints are selected on the F1 of autoregressive reconstructions.
    # The teacher-forced validation loss can keep improving while the decoder
    # ignores z, so it is not a reliable selection criterion.
    best_val_f1 = -float("inf")
    patience_counter = 0
    global_step = 0
    final_metrics: dict[str, float] = {}
    total_training_steps = tc.epochs * steps_per_epoch

    for epoch in range(tc.epochs):
        vae.train()

        epoch_totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
        epoch_steps = 0

        for batch in train_loader:
            global_step += 1
            epoch_steps += 1
            answer_ids = batch["answer_ids"].to(device)
            answer_mask = batch["answer_mask"].to(device)
            dec_ids = batch["dec_answer_ids"].to(device)
            dec_mask = batch["dec_answer_mask"].to(device)

            if tc.beta_schedule == "cyclical":
                beta = compute_cyclical_beta(
                    global_step,
                    total_steps=total_training_steps,
                    start=tc.beta_start,
                    end=tc.beta_end,
                    n_cycles=tc.beta_cycles,
                    ratio=tc.beta_cycle_ratio,
                )
            else:
                beta = compute_beta(
                    global_step,
                    start=tc.beta_start,
                    end=tc.beta_end,
                    warmup_steps=tc.beta_warmup_steps,
                )

            if tc.noise_aug_sigma > 0.0 and tc.noise_aug_prob > 0.0:
                aug_sigma = (
                    tc.noise_aug_sigma
                    if torch.rand(1).item() < tc.noise_aug_prob
                    else 0.0
                )
            else:
                aug_sigma = 0.0

            # Down-weight the reconstruction loss of unanswerable examples.
            recon_weights = None
            if "is_answerable" in batch and tc.null_loss_weight != 1.0:
                is_answerable = batch["is_answerable"].to(device)
                recon_weights = torch.ones(answer_ids.size(0), device=device)
                recon_weights[~is_answerable] = tc.null_loss_weight

            logits, z, mu, log_var, loss_dict = vae(
                answer_ids,
                answer_mask,
                dec_ids,
                dec_mask,
                beta=beta,
                free_bits=tc.free_bits,
                target_kl=tc.target_kl,
                noise_aug_sigma=aug_sigma,
                recon_weights=recon_weights,
                word_dropout=tc.word_dropout,
                mask_token_id=word_dropout_id,
                bow_weight=tc.bow_loss_weight,
                zforce_weight=tc.zforce_weight,
                consistency_weight=tc.consistency_weight,
                consistency_temp=tc.consistency_temp,
            )
            loss = loss_dict["total"] / tc.grad_accum_steps
            loss.backward()

            grad_norm = 0.0
            if accumulation_step(global_step, tc.grad_accum_steps):
                grad_norm = clip_gradients(vae, tc.grad_clip_max_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                ema.update(global_step)

            # Latent statistics. A "dimension" is one of the K * D coordinates
            # of the latent.
            with torch.no_grad():
                std = torch.exp(0.5 * log_var)  # (B, K, D)
                if mu.shape[0] > 1:
                    mu_flat = mu.reshape(mu.size(0), -1)  # (B, K * D)
                    active_dims = int((mu_flat.var(dim=0) > 0.01).sum().item())
                else:
                    active_dims = 0
                kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
                kl_per_dim = kl_per_dim.mean(dim=0).reshape(-1)  # (K * D,)

            step_loss = loss_dict["total"].item()
            step_recon = loss_dict["recon"].item()
            step_kl = loss_dict["kl"].item()
            epoch_totals["loss"] += step_loss
            epoch_totals["recon"] += step_recon
            epoch_totals["kl"] += step_kl

            log_wandb(
                {
                    "train/loss": step_loss,
                    "train/recon": step_recon,
                    "train/kl": step_kl,
                    "train/bow": loss_dict["bow"].item(),
                    "train/recon_zonly": loss_dict["recon_zonly"].item(),
                    "train/consistency": loss_dict["consistency"].item(),
                    # KL without the free-bits floor.
                    "train/true_kl": kl_per_dim.sum().item(),
                    "train/grad_norm": grad_norm,
                    "train/beta": beta,
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "latent/mu_mean": mu.mean().item(),
                    "latent/mu_std": mu.std().item(),
                    "latent/std_mean": std.mean().item(),
                    "latent/std_std": std.std().item(),
                    "latent/z_mean": z.mean().item(),
                    "latent/z_std": z.std().item(),
                    "latent/active_dims": active_dims,
                    "latent/kl_per_dim_max": kl_per_dim.max().item(),
                    "latent/kl_per_dim_min": kl_per_dim.min().item(),
                    "latent/kl_per_dim_std": kl_per_dim.std().item(),
                    "latent/kl_per_dim_mean": kl_per_dim.mean().item(),
                    # Dimensions carrying less than 0.01 nats.
                    "latent/dead_dims": int((kl_per_dim < 0.01).sum().item()),
                    "epoch": epoch,
                },
                step=global_step,
            )

            if global_step % tc.val_every_n_steps == 0:
                # Validate with EMA weights and at beta_end, so that validation
                # losses are comparable across the KL schedule.
                ema.apply()
                val_metrics = _validate(
                    vae,
                    val_loader,
                    device,
                    beta=tc.beta_end,
                    free_bits=tc.free_bits,
                    target_kl=tc.target_kl,
                    bow_weight=tc.bow_loss_weight,
                    tokenizer=tokenizer,
                    dec_tokenizer=dec_tokenizer,
                )
                ema.restore()
                samples = val_metrics.pop("_samples", None)
                if samples:
                    log_wandb_table(
                        "val/samples",
                        columns=["gold", "prediction", "answerable", "f1"],
                        rows=samples,
                        step=global_step,
                    )
                    for gold, pred, ans, f1 in samples[:5]:
                        logger.info("  sample [ans=%s f1=%.2f] gold=%r pred=%r",
                                    ans, f1, gold, pred)
                final_metrics = val_metrics
                logger.info(
                    "step=%d  val_loss=%.4f  recon=%.4f  kl=%.4f  em=%.3f  f1=%.3f  "
                    "f1_shuf=%.3f  f1_gap=%.3f",
                    global_step,
                    val_metrics["total"],
                    val_metrics["recon"],
                    val_metrics["kl"],
                    val_metrics.get("em", float("nan")),
                    val_metrics.get("f1", float("nan")),
                    val_metrics.get("f1_shuffled", float("nan")),
                    val_metrics.get("f1_gap", float("nan")),
                )
                log_wandb(
                    {
                        "val/loss": val_metrics["total"],
                        "val/recon": val_metrics["recon"],
                        "val/kl": val_metrics["kl"],
                        "val/bow": val_metrics["bow"],
                        "val/true_kl": val_metrics["true_kl"],
                        "val/em": val_metrics.get("em", float("nan")),
                        "val/f1": val_metrics.get("f1", float("nan")),
                        "val/has_ans_em": val_metrics.get("has_ans_em", float("nan")),
                        "val/has_ans_f1": val_metrics.get("has_ans_f1", float("nan")),
                        "val/has_ans_bleu": val_metrics.get("has_ans_bleu", float("nan")),
                        "val/f1_shuffled": val_metrics.get("f1_shuffled", float("nan")),
                        "val/f1_gap": val_metrics.get("f1_gap", float("nan")),
                        "val/has_ans_f1_gap": val_metrics.get("has_ans_f1_gap", float("nan")),
                        "epoch": epoch,
                    },
                    step=global_step,
                )

                current_f1 = val_metrics.get("has_ans_f1", float("nan"))
                if current_f1 > best_val_f1:
                    best_val_f1 = current_f1
                    patience_counter = 0
                    ckpt_path = Path(config.paths.checkpoint_dir) / "vae_best.pt"
                    ema.apply()
                    save_checkpoint(
                        path=ckpt_path,
                        model=vae,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        ema=ema,
                        config=config,
                        step=global_step,
                        metrics=val_metrics,
                    )
                    ema.restore()
                    logger.info("Saved VAE checkpoint (EMA weights): %s", ckpt_path)
                else:
                    # Patience only counts once beta has reached beta_end.
                    # While the KL weight is still rising the objective keeps
                    # changing, and a plateau is expected.
                    if beta >= tc.beta_end - 1e-9:
                        patience_counter += 1
                    else:
                        logger.info(
                            "step=%d  val plateau ignored (beta=%.4f < beta_end=%.4f, "
                            "still warming up)", global_step, beta, tc.beta_end,
                        )

                if beta >= tc.beta_end - 1e-9 and patience_counter > tc.patience:
                    logger.info("Early stopping at step %d", global_step)
                    finish_wandb()
                    return final_metrics

                vae.train()

        n = max(epoch_steps, 1)
        logger.info(
            "epoch=%d  train_loss=%.4f  recon=%.4f  kl=%.4f",
            epoch,
            epoch_totals["loss"] / n,
            epoch_totals["recon"] / n,
            epoch_totals["kl"] / n,
        )

    # Short runs may finish before the first scheduled validation.
    if not final_metrics:
        ema.apply()
        final_metrics = _validate(
            vae, val_loader, device,
            beta=tc.beta_end, free_bits=tc.free_bits,
            target_kl=tc.target_kl, bow_weight=tc.bow_loss_weight,
            tokenizer=tokenizer,
            dec_tokenizer=dec_tokenizer,
        )
        ema.restore()
        final_metrics.pop("_samples", None)

    finish_wandb()
    return final_metrics


if __name__ == "__main__":
    from src.config.loader import create_config_from_cli

    logging.basicConfig(level=logging.INFO)
    cfg = create_config_from_cli()
    metrics = train_vae(cfg)
    print("Final metrics:", metrics)
