"""Answer normalisation from the official SQuAD evaluation script."""

from __future__ import annotations

import re
import string


def normalize_answer(text: str) -> str:
    """Lowercase *text*, drop articles and punctuation, and collapse whitespace."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    exclude = set(string.punctuation)
    text = "".join(ch for ch in text if ch not in exclude)
    return " ".join(text.split())
