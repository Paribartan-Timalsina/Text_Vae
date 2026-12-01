"""DataLoader factory functions."""

from __future__ import annotations

import random
from typing import Tuple

from datasets import load_dataset
from torch.utils.data import DataLoader, default_collate

from src.config.schema import Config
from src.data.entailment_dataset import (
    EntailmentBankDataset,
    collect_explanatory_sentences,
)
from src.data.sampler import create_balanced_sampler
from src.data.squad_dataset import SQuADDataset
from src.data.tokenization import create_decoder_tokenizer

# String-valued fields, which default_collate cannot stack.
_SQUAD_STR_KEYS = {"answer_text", "all_answer_texts"}


def _squad_collate(batch):
    """Collate samples, keeping string fields as plain Python lists."""
    str_batch = {k: [sample[k] for sample in batch] for k in _SQUAD_STR_KEYS if k in batch[0]}
    tensor_batch = default_collate(
        [{k: v for k, v in sample.items() if k not in _SQUAD_STR_KEYS} for sample in batch]
    )
    tensor_batch.update(str_batch)
    return tensor_batch


def _subsample_to_null_fraction(data, null_fraction: float, seed: int = 42):
    """Drop unanswerable examples until they make up *null_fraction* of *data*.

    All answerable examples are kept. The selection is deterministic for a
    given *seed*.
    """
    answers = data["answers"]
    ans_idx = [i for i, a in enumerate(answers) if len(a["text"]) > 0]
    null_idx = [i for i, a in enumerate(answers) if len(a["text"]) == 0]

    if null_fraction <= 0.0:
        target_null = 0
    else:
        target_null = int(round(null_fraction / (1.0 - null_fraction) * len(ans_idx)))
    target_null = min(target_null, len(null_idx))

    rng = random.Random(seed)
    rng.shuffle(null_idx)
    keep = sorted(ans_idx + null_idx[:target_null])
    return data.select(keep)


def create_squad_dataloaders(
    config: Config,
    tokenizer,
    null_train_fraction: float | None = None,
) -> Tuple[DataLoader, DataLoader]:
    """Training and validation DataLoaders over SQuAD v2 answers.

    The SQuAD v2 training set is split 90/10 with a fixed seed, and the 10% is
    used for validation.

    Parameters
    ----------
    null_train_fraction : float, optional
        If given, unanswerable examples in the training split are subsampled
        to this fraction and batches are drawn by plain shuffling. If None,
        the full split is used with a sampler that balances answerable and
        unanswerable examples. The validation split is never resampled.
    """
    raw_train = load_dataset("squad_v2", split="train")
    splits = raw_train.train_test_split(test_size=0.1, seed=42)

    decoder_tokenizer = create_decoder_tokenizer(config.decoder.model_name)
    ds_kwargs = dict(
        split="train",
        tokenizer=tokenizer,
        max_context_len=config.encoder.max_context_len,
        max_question_len=config.encoder.max_question_len,
        max_answer_len=config.vae_arch.max_answer_len,
        decoder_tokenizer=decoder_tokenizer,
        dec_max_answer_len=config.decoder.max_answer_len,
    )

    train_split = splits["train"]
    if null_train_fraction is not None:
        train_split = _subsample_to_null_fraction(train_split, null_train_fraction)

    train_ds = SQuADDataset(**ds_kwargs, data=train_split)
    val_ds = SQuADDataset(**ds_kwargs, data=splits["test"])

    if null_train_fraction is not None:
        # The balanced sampler would undo the subsampling, so shuffle instead.
        train_loader = DataLoader(
            train_ds,
            batch_size=config.vae_training.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=True,
            collate_fn=_squad_collate,
        )
    else:
        train_sampler = create_balanced_sampler(train_ds)
        train_loader = DataLoader(
            train_ds,
            batch_size=config.vae_training.batch_size,
            sampler=train_sampler,
            num_workers=0,
            drop_last=True,
            collate_fn=_squad_collate,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.vae_training.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        collate_fn=_squad_collate,
    )
    return train_loader, val_loader


def create_entailment_dataloaders(
    config: Config,
    tokenizer,
) -> Tuple[DataLoader, DataLoader]:
    """Training and validation DataLoaders over EntailmentBank sentences.

    Uses the deduplicated explanatory sentences with a 99/1 train/validation
    split, as in LangVAE (Carvalho et al., 2025). Batches have the same keys
    as the SQuAD loaders.
    """
    sentences = collect_explanatory_sentences()

    # Shuffle with a fixed seed before splitting so that the held-out 1% is a
    # random sample of the corpus.
    rng = random.Random(42)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    shuffled = [sentences[i] for i in order]
    n_val = max(1, round(len(shuffled) * 0.01))
    val_sents = shuffled[:n_val]
    train_sents = shuffled[n_val:]

    ds_kwargs = dict(
        tokenizer=tokenizer,
        max_answer_len=config.vae_arch.max_answer_len,
        max_context_len=config.encoder.max_context_len,
        max_question_len=config.encoder.max_question_len,
        decoder_tokenizer=create_decoder_tokenizer(config.decoder.model_name),
        dec_max_answer_len=config.decoder.max_answer_len,
    )
    train_ds = EntailmentBankDataset(sentences=train_sents, **ds_kwargs)
    val_ds = EntailmentBankDataset(sentences=val_sents, **ds_kwargs)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.vae_training.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        collate_fn=_squad_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.vae_training.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        collate_fn=_squad_collate,
    )
    return train_loader, val_loader


def create_vae_dataloaders(
    config: Config,
    tokenizer,
    null_train_fraction: float | None = None,
) -> Tuple[DataLoader, DataLoader]:
    """Build the DataLoaders for the corpus named by ``vae_training.dataset``.

    ``null_train_fraction`` only applies to ``"squad_v2"``; EntailmentBank has
    no unanswerable examples.
    """
    name = config.vae_training.dataset
    if name == "squad_v2":
        return create_squad_dataloaders(
            config, tokenizer, null_train_fraction=null_train_fraction
        )
    if name == "entailment_bank":
        return create_entailment_dataloaders(config, tokenizer)
    raise ValueError(
        f"Unknown vae_training.dataset={name!r}; expected 'squad_v2' or 'entailment_bank'"
    )
