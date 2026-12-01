"""EntailmentBank explanatory sentences for VAE training.

Following LangVAE (Carvalho et al., 2025), the VAE reconstructs individual
explanatory sentences from EntailmentBank (Dalvi et al., 2021): the facts and
intermediate conclusions of its entailment trees, one sentence per example,
deduplicated.

The sentences are read from the ``cot`` field of the
``nguyen-brat/entailment_bank`` dataset on the HuggingFace Hub.
"""

from __future__ import annotations

from typing import Any, List

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

from src.data.squad_dataset import _tokenize_and_pad, make_decoder_target

_HF_NAME = "nguyen-brat/entailment_bank"
_EXPLANATION_FIELD = "cot"


def collect_explanatory_sentences() -> list[str]:
    """Return the deduplicated explanatory sentences of EntailmentBank.

    Sentences are stripped, empty ones are dropped, and duplicates are removed
    while keeping first-seen order.
    """
    from datasets import load_dataset

    ds = load_dataset(_HF_NAME, split="train")

    seen: set[str] = set()
    sentences: list[str] = []
    for row in ds[_EXPLANATION_FIELD]:
        for sent in row or []:
            s = sent.strip()
            if s and s not in seen:
                seen.add(s)
                sentences.append(s)
    return sentences


class EntailmentBankDataset(Dataset):
    """A list of sentences with on-the-fly tokenization.

    Items have the same keys as :class:`SQuADDataset` items so that both
    corpora share one collate function and training loop. The sentence is the
    reconstruction target (``answer_ids``). The context and question fields
    are filled with the same sentence and are not used by the VAE.

    Parameters
    ----------
    sentences:
        The sentences of this split.
    tokenizer:
        Encoder tokenizer.
    max_answer_len:
        Maximum token length of the sentence.
    max_context_len, max_question_len:
        Lengths of the placeholder context and question fields.
    decoder_tokenizer, dec_max_answer_len:
        When given, each item also carries the sentence tokenized in the
        decoder's vocabulary (``dec_answer_ids``, ``dec_answer_mask``).
    """

    def __init__(
        self,
        sentences: List[str],
        tokenizer: PreTrainedTokenizerFast,
        max_answer_len: int,
        max_context_len: int,
        max_question_len: int,
        decoder_tokenizer: PreTrainedTokenizerFast | None = None,
        dec_max_answer_len: int | None = None,
    ) -> None:
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_answer_len = max_answer_len
        self.max_context_len = max_context_len
        self.max_question_len = max_question_len
        self.decoder_tokenizer = decoder_tokenizer
        self.dec_max_answer_len = dec_max_answer_len or max_answer_len

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sentence = self.sentences[idx]

        context_ids, context_mask = _tokenize_and_pad(
            self.tokenizer, sentence, self.max_context_len
        )
        question_ids, question_mask = _tokenize_and_pad(
            self.tokenizer, sentence, self.max_question_len
        )

        # No [CLS]; a trailing [SEP] marks the end of the sentence.
        answer_ids, answer_mask = _tokenize_and_pad(
            self.tokenizer, sentence, self.max_answer_len, add_special_tokens=False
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
            "is_answerable": torch.tensor(True, dtype=torch.bool),
            "answer_text": sentence,
            "all_answer_texts": [sentence],
        }

        if self.decoder_tokenizer is not None:
            dec_ids, dec_mask = make_decoder_target(
                self.decoder_tokenizer, sentence, self.dec_max_answer_len
            )
            item["dec_answer_ids"] = dec_ids
            item["dec_answer_mask"] = dec_mask

        return item
