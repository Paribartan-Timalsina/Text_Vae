"""SQuAD-style exact match and token F1."""

from __future__ import annotations

from collections import Counter

from .normalize import normalize_answer


def exact_match(pred: str, gold: str) -> float:
    """1.0 if the normalised strings are identical, else 0.0."""
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    """Token-level F1 between the normalised prediction and reference."""
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens and not gold_tokens:
        return 1.0

    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)

    common = sum((pred_counter & gold_counter).values())

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_squad_metrics(
    predictions: list[str],
    references: list[list[str]],
) -> dict:
    """Exact match and F1 over a dataset, with the SQuAD v2 conventions.

    Parameters
    ----------
    predictions : list[str]
        One prediction per example. An empty string predicts "unanswerable".
    references : list[list[str]]
        The acceptable answers of each example. An example with no non-empty
        reference is unanswerable and is scored 1 for an empty prediction.

    Returns
    -------
    dict
        ``em`` and ``f1`` over all examples, ``has_ans_em`` and ``has_ans_f1``
        over answerable ones, ``no_ans_accuracy`` over unanswerable ones, and
        the counts ``total``, ``has_ans_count`` and ``no_ans_count``.
    """
    total = len(predictions)
    em_scores: list[float] = []
    f1_scores: list[float] = []
    has_ans_em: list[float] = []
    has_ans_f1: list[float] = []
    no_ans_correct: list[float] = []

    for pred, golds in zip(predictions, references):
        is_answerable = bool(golds) and any(g.strip() for g in golds)

        if is_answerable:
            best_em = max(exact_match(pred, g) for g in golds)
            best_f1 = max(token_f1(pred, g) for g in golds)
            em_scores.append(best_em)
            f1_scores.append(best_f1)
            has_ans_em.append(best_em)
            has_ans_f1.append(best_f1)
        else:
            correct = float(pred.strip() == "")
            em_scores.append(correct)
            f1_scores.append(correct)
            no_ans_correct.append(correct)

    def _mean(lst: list[float]) -> float:
        return sum(lst) / len(lst) if lst else 0.0

    return {
        "em": _mean(em_scores),
        "f1": _mean(f1_scores),
        "has_ans_em": _mean(has_ans_em),
        "has_ans_f1": _mean(has_ans_f1),
        "no_ans_accuracy": _mean(no_ans_correct),
        "total": total,
        "has_ans_count": len(has_ans_em),
        "no_ans_count": len(no_ans_correct),
    }
