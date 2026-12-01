"""ROUGE and BLEU.

The scoring packages are optional. Each function warns and returns an empty
dict when its package is not installed.
"""

from __future__ import annotations

import warnings


def compute_rouge(
    predictions: list[str],
    references: list[str],
) -> dict:
    """Mean ROUGE-1, ROUGE-2 and ROUGE-L F-measure (``rouge_score`` package).

    *references* holds one reference per prediction.
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        warnings.warn(
            "rouge_score is not installed; skipping ROUGE.",
            ImportWarning,
            stacklevel=2,
        )
        return {}

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=False
    )

    totals: dict[str, float] = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = len(predictions)

    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in totals:
            totals[key] += scores[key].fmeasure

    return {key: val / n if n else 0.0 for key, val in totals.items()}


def compute_bleu(
    predictions: list[str],
    references: list[str],
) -> dict:
    """Corpus-level BLEU on a 0-100 scale (``sacrebleu`` package).

    *references* holds one reference per prediction.
    """
    try:
        import sacrebleu
    except ImportError:
        warnings.warn(
            "sacrebleu is not installed; skipping BLEU.",
            ImportWarning,
            stacklevel=2,
        )
        return {}

    if not predictions:
        return {"bleu": 0.0}

    result = sacrebleu.corpus_bleu(predictions, [references])
    return {"bleu": result.score}


def compute_bleu_multiref(
    predictions: list[str],
    references: list[list[str]],
) -> dict:
    """Corpus-level multi-reference BLEU-4 on a 0-100 scale (``nltk`` package).

    Texts are normalised with :func:`normalize_answer` and split on whitespace,
    the same tokenisation as the exact-match and F1 metrics. N-gram counts are
    aggregated over the corpus with method-1 smoothing, since short texts often
    contain no 4-grams at all. Examples without a non-empty reference are
    skipped.

    *references* holds the list of acceptable references of each prediction.
    Returns an empty dict if nothing is left to score.
    """
    try:
        from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    except ImportError:
        warnings.warn(
            "nltk is not installed; skipping BLEU.",
            ImportWarning,
            stacklevel=2,
        )
        return {}

    from .normalize import normalize_answer

    hyps: list[list[str]] = []
    refs: list[list[list[str]]] = []
    for pred, golds in zip(predictions, references):
        pred_toks = normalize_answer(pred).split()
        gold_toks = [normalize_answer(g).split() for g in golds if g.strip()]
        if not gold_toks:
            continue
        hyps.append(pred_toks)
        refs.append(gold_toks)

    if not hyps:
        return {}

    score = corpus_bleu(
        refs, hyps, smoothing_function=SmoothingFunction().method1
    )
    return {"bleu": score * 100.0}
