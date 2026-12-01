"""Encode SQuAD v2 with a trained VAE and save the latents to disk."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch

from src.config.schema import Config
from src.data.loaders import create_squad_dataloaders
from src.data.tokenization import create_tokenizer
from src.models.vae.vae import SequenceVAE
from src.pipelines.quality_gate import run_quality_gate
from src.training.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


def export_latents(
    config: Config,
    vae_checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> None:
    """Encode SQuAD v2 with a trained VAE and save the latents.

    Each answer is encoded to its posterior mean. The model is rebuilt from
    the configuration stored in the checkpoint; *config* only supplies the
    output directory. The steps are:

    1. Encode the training and validation splits.
    2. Standardise both with per-dimension statistics of the training split.
    3. Write ``latent_dataset_train.pt``, ``latent_dataset_val.pt`` and
       ``normalization_stats.pt`` to ``config.paths.latent_dir``.
    4. Run the quality gate on the validation split and raise RuntimeError if
       any check fails.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = load_checkpoint(vae_checkpoint_path)
    saved_cfg = Config.from_dict(ckpt["config"])

    tokenizer = create_tokenizer(saved_cfg.encoder.model_name)

    vae = SequenceVAE(saved_cfg, encoder_vocab_size=len(tokenizer)).to(device)
    # The frozen backbones are loaded from the Hub, so the checkpoint does not
    # have to cover every key.
    vae.load_state_dict(ckpt["model_state_dict"], strict=False)
    vae.eval()

    train_loader, val_loader = create_squad_dataloaders(saved_cfg, tokenizer)

    def _encode_split(loader) -> dict:
        latents_list, context_ids_list, context_mask_list = [], [], []
        question_ids_list, question_mask_list, is_ans_list = [], [], []

        with torch.no_grad():
            for batch in loader:
                answer_ids = batch["answer_ids"].to(device)
                answer_mask = batch["answer_mask"].to(device)

                _, mu, _ = vae.encode(answer_ids, answer_mask, deterministic=True)
                latents_list.append(mu.cpu())

                context_ids_list.append(batch["context_ids"])
                context_mask_list.append(batch["context_mask"])
                question_ids_list.append(batch["question_ids"])
                question_mask_list.append(batch["question_mask"])
                is_ans = batch["is_answerable"]
                if not isinstance(is_ans, torch.Tensor):
                    is_ans = torch.tensor(is_ans, dtype=torch.bool)
                is_ans_list.append(is_ans.cpu())

        return {
            "latents_raw": torch.cat(latents_list, dim=0),
            "context_ids": torch.cat(context_ids_list, dim=0),
            "context_mask": torch.cat(context_mask_list, dim=0),
            "question_ids": torch.cat(question_ids_list, dim=0),
            "question_mask": torch.cat(question_mask_list, dim=0),
            "is_answerable": torch.cat(is_ans_list, dim=0),
        }

    logger.info("Encoding train split…")
    train_data = _encode_split(train_loader)

    logger.info("Encoding val split…")
    val_data = _encode_split(val_loader)

    _normalise_and_save(config, train_data, val_data)

    passed, report = run_quality_gate(vae, val_loader, saved_cfg, device)
    if not passed:
        failed = [k for k, v in report.items() if not v["passed"]]
        raise RuntimeError(f"Quality gate failed on checks: {failed}. Report: {report}")
    logger.info("Quality gate passed.")


def _normalise_and_save(config: Config, train_data: dict, val_data: dict) -> None:
    """Standardise both splits with training-set statistics and save them.

    Latents may be ``(N, D)`` or ``(N, K, D)``. The mean and standard deviation
    are computed per latent dimension, pooling over examples and, for 3D
    latents, over the K tokens.
    """
    train_flat = train_data["latents_raw"].flatten(0, -2)  # (N, D) or (N * K, D)
    norm_mean = train_flat.mean(dim=0)  # (D,)
    norm_std = train_flat.std(dim=0).clamp(min=1e-6)  # (D,)
    norm_stats = {"mean": norm_mean, "std": norm_std}

    def _normalize(data: dict) -> dict:
        z_norm = (data["latents_raw"] - norm_mean) / norm_std
        result = {"z_normalized": z_norm}
        result.update({k: v for k, v in data.items() if k != "latents_raw"})
        return result

    train_data = _normalize(train_data)
    val_data = _normalize(val_data)

    out_dir = Path(config.paths.latent_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(train_data, out_dir / "latent_dataset_train.pt")
    torch.save(val_data, out_dir / "latent_dataset_val.pt")
    torch.save(norm_stats, out_dir / "normalization_stats.pt")
    logger.info("Saved latents to %s", out_dir)


if __name__ == "__main__":
    import argparse

    from src.config.loader import load_config

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Export VAE latents")
    parser.add_argument(
        "--config", nargs="+", required=True,
        help="One or more YAML config files to load (merged in order)",
    )
    parser.add_argument(
        "--vae_checkpoint", required=True,
        help="Path to a trained SequenceVAE .pt checkpoint",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    export_latents(cfg, args.vae_checkpoint)
