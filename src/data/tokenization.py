"""Encoder and decoder tokenizers."""

from __future__ import annotations

from transformers import AutoTokenizer, PreTrainedTokenizerFast

NULL_TOKEN = "[NULL_ANS]"


def create_tokenizer(model_name: str) -> PreTrainedTokenizerFast:
    """Load the encoder tokenizer and register ``[NULL_ANS]``.

    ``[NULL_ANS]`` is the answer text of unanswerable SQuAD questions. It is
    added as a special token so that it is never split into sub-words.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if NULL_TOKEN not in tokenizer.get_vocab():
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [NULL_TOKEN]}
        )

    return tokenizer


def create_decoder_tokenizer(model_name: str) -> PreTrainedTokenizerFast:
    """Load the tokenizer of the causal-LM decoder.

    It tokenizes the reconstruction target and detokenizes generated ids. Two
    settings matter for GPT-2-style tokenizers:

    * ``add_prefix_space=True`` tokenizes a sentence-initial word the same way
      as that word in the middle of a sentence.
    * They have no pad token, so EOS is used for padding. Padded positions are
      masked out of the loss.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def get_null_token_id(tokenizer: PreTrainedTokenizerFast) -> int:
    """Return the id of ``[NULL_ANS]``, raising ValueError if it is missing."""
    token_id = tokenizer.convert_tokens_to_ids(NULL_TOKEN)
    if token_id == tokenizer.unk_token_id:
        raise ValueError(
            f"{NULL_TOKEN} is not in the tokenizer vocabulary. "
            "Call create_tokenizer() first."
        )
    return token_id
