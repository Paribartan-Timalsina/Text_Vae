"""SQuAD v2 dataset with on-the-fly tokenization."""

from __future__ import annotations

from typing import Any, List

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast

from src.data.tokenization import NULL_TOKEN, get_null_token_id


def _tokenize_and_pad(
    tokenizer: PreTrainedTokenizerFast,
    text: str,
    max_len: int,
    add_special_tokens: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize *text*, truncating or padding to *max_len*. Returns ``(ids, mask)``."""
    enc = tokenizer(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
        add_special_tokens=add_special_tokens,
    )
    return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)


def make_decoder_target(
    decoder_tokenizer: PreTrainedTokenizerFast,
    text: str,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize *text* with the decoder tokenizer and append EOS.

    Returns ``(ids, mask)`` padded to *max_len*. EOS follows the last real
    token when there is room and is covered by the mask, so the decoder is
    trained to emit it and stop.
    """
    ids, mask = _tokenize_and_pad(
        decoder_tokenizer, text, max_len, add_special_tokens=False
    )
    eos_id = decoder_tokenizer.eos_token_id
    if isinstance(eos_id, int):
        real_len = int(mask.sum().item())
        if real_len < max_len:
            ids[real_len] = int(eos_id)
            mask[real_len] = 1
    return ids, mask


class SQuADDataset(Dataset):
    """SQuAD v2 with on-the-fly tokenization.

    Unanswerable questions use the ``[NULL_ANS]`` token as their answer text.

    Parameters
    ----------
    split:
        ``"train"`` or ``"validation"``. Ignored when *data* is given.
    tokenizer:
        Encoder tokenizer with ``[NULL_ANS]`` registered.
    max_context_len, max_question_len, max_answer_len:
        Maximum token lengths of each field.
    data:
        A preloaded HuggingFace dataset to use instead of loading *split*.
    decoder_tokenizer, dec_max_answer_len:
        When given, each item also carries the answer tokenized in the
        decoder's vocabulary (``dec_answer_ids``, ``dec_answer_mask``).
    """

    def __init__(
        self,
        split: str,
        tokenizer: PreTrainedTokenizerFast,
        max_context_len: int,
        max_question_len: int,
        max_answer_len: int,
        data=None,
        decoder_tokenizer: PreTrainedTokenizerFast | None = None,
        dec_max_answer_len: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_context_len = max_context_len
        self.max_question_len = max_question_len
        self.max_answer_len = max_answer_len
        self.null_token_id = get_null_token_id(tokenizer)
        self.decoder_tokenizer = decoder_tokenizer
        self.dec_max_answer_len = dec_max_answer_len or max_answer_len

        self.data = data if data is not None else load_dataset("squad_v2", split=split)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        example = self.data[idx]

        context_ids, context_mask = _tokenize_and_pad(
            self.tokenizer,
            example["context"],
            self.max_context_len,
        )
        question_ids, question_mask = _tokenize_and_pad(
            self.tokenizer,
            example["question"],
            self.max_question_len,
        )

        answers = example["answers"]
        all_answer_texts: List[str] = answers["text"] if answers["text"] else []

        if len(all_answer_texts) > 0:
            answer_text = all_answer_texts[0]
            is_answerable = True
        else:
            answer_text = NULL_TOKEN
            is_answerable = False

        # No [CLS]; a trailing [SEP] marks the end of the answer.
        answer_ids, answer_mask = _tokenize_and_pad(
            self.tokenizer,
            answer_text,
            self.max_answer_len,
            add_special_tokens=False,
        )
        sep_id = self.tokenizer.sep_token_id
        if isinstance(sep_id, int):
            real_len = int(answer_mask.sum().item())
            if real_len < self.max_answer_len:
                answer_ids[real_len] = int(sep_id)
                answer_mask[real_len] = 1

        item = {
            "context_ids": context_ids,
            "context_mask": context_mask,
            "question_ids": question_ids,
            "question_mask": question_mask,
            "answer_ids": answer_ids,
            "answer_mask": answer_mask,
            "is_answerable": torch.tensor(is_answerable, dtype=torch.bool),
            "answer_text": answer_text,
            "all_answer_texts": all_answer_texts,
        }

        if self.decoder_tokenizer is not None:
            dec_ids, dec_mask = make_decoder_target(
                self.decoder_tokenizer, answer_text, self.dec_max_answer_len
            )
            item["dec_answer_ids"] = dec_ids
            item["dec_answer_mask"] = dec_mask

        return item
