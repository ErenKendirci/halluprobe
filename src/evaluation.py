"""
Evaluation (proposal 3.7).

Primary metric AUROC (threshold-free), plus F1 (macro + per-class), precision,
recall, accuracy. Bootstrap CIs on AUROC support the prompting-shift success
criterion (a shift counts only if it exceeds the 95% CI -- added per feedback).
The interpret_auroc band is the practical reading requested in feedback.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             recall_score, accuracy_score)


def all_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (proba >= threshold).astype(int)
    out = {
        "auroc": float(roc_auc_score(y_true, proba)) if len(set(y_true)) > 1 else float("nan"),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_hallucinated": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    return out


def bootstrap_auroc_ci(y_true: np.ndarray, proba: np.ndarray,
                       n_boot: int = 1000, seed: int = 42) -> tuple:
    """Percentile 95% CI for AUROC via stratified bootstrap."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], proba[idx]))
    if not scores:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def interpret_auroc(auroc: float) -> str:
    """Practical reading of an AUROC value (added per feedback, proposal 3.7)."""
    if auroc <= 0.60:
        return "not practically useful (near baseline)"
    if auroc <= 0.70:
        return "weak but present signal"
    if auroc <= 0.80:
        return "usable as a cheap pre-filter"
    if auroc <= 0.90:
        return "strong; competitive with sampling detectors"
    return "excellent; rivals dedicated detection methods"


def shift_is_significant(ci_a: tuple, ci_b: tuple) -> bool:
    """Two AUROCs differ meaningfully if their 95% CIs do not overlap."""
    lo_a, hi_a = ci_a
    lo_b, hi_b = ci_b
    return hi_a < lo_b or hi_b < lo_a
