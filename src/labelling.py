"""
Labelling utilities (proposal 3.5, 3.9).

A response is `hallucinated` if it fails exact-match against the gold answer
after normalisation, and `correct` otherwise. Token-F1 is used purely as a
noise filter to drop ambiguous labels (proposal 3.9, risk 3).

These functions are deliberately dependency-free and unit-tested so the
labelling rule is transparent and reproducible.
"""
from __future__ import annotations
import re
import string
from collections import Counter
from typing import List


_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalise(text: str) -> str:
    """Lower-case, strip punctuation, remove articles, collapse whitespace."""
    text = text.lower()
    text = text.translate(_PUNCT_TABLE)
    text = _ARTICLES.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction: str, gold: str) -> bool:
    """True if the normalised prediction equals the normalised gold answer.

    We accept a gold answer being *contained* in the prediction as a match,
    because models often answer in a full sentence ("The capital is Paris.")
    while the gold is a bare span ("Paris"). This reduces false hallucination
    labels without loosening the rule into fuzzy matching.
    """
    p, g = normalise(prediction), normalise(gold)
    if not g:
        return False
    return g == p or g in p.split() or _contains_phrase(p, g)


def _contains_phrase(haystack: str, needle: str) -> bool:
    return f" {needle} " in f" {haystack} "


def token_f1(prediction: str, gold: str) -> float:
    """Token-level F1 between prediction and gold (SQuAD-style)."""
    p_toks = normalise(prediction).split()
    g_toks = normalise(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(p_toks)
    recall = n_same / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def label_response(prediction: str, gold: str) -> int:
    """1 = hallucinated, 0 = correct."""
    return 0 if exact_match(prediction, gold) else 1


def is_clean(prediction: str, gold: str, threshold: float) -> bool:
    """Noise filter (proposal 3.9): drop a sample when the exact-match label
    and the token-F1 heuristic disagree.

    Disagreement = labelled hallucinated (no exact match) yet token-F1 is high,
    OR labelled correct yet token-F1 is very low. Such samples are ambiguous.
    """
    em = exact_match(prediction, gold)
    f1 = token_f1(prediction, gold)
    if not em and f1 >= (1.0 - threshold):   # "hallucinated" but very similar
        return False
    if em and f1 < threshold:                 # "correct" but barely overlapping
        return False
    return True
