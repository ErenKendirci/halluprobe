"""
Output-space baselines (proposal 3.7).

These are the cheap, text-only signals that the hidden-state probes must beat
to justify themselves:
  (1) Majority-class            -- trivial lower bound
  (2) Random                    -- AUROC 0.50 by construction
  (3) Token-probability         -- mean / min log-prob, sequence perplexity
  (4) Mean token-entropy        -- average entropy of the output distribution

(3) and (4) require per-token logits captured at generation time; this module
provides the feature computations and a small classifier wrapper so they are
evaluated on the *same* split as the probes.
"""
from __future__ import annotations
import numpy as np


def logprob_features(token_logprobs: np.ndarray) -> np.ndarray:
    """From per-token log-probs of the generated answer -> [mean, min, perplexity]."""
    lp = np.asarray(token_logprobs, dtype=np.float64)
    if lp.size == 0:
        return np.array([0.0, 0.0, 1.0])
    mean_lp = lp.mean()
    min_lp = lp.min()
    perplexity = float(np.exp(-mean_lp))
    return np.array([mean_lp, min_lp, perplexity])


def mean_entropy_feature(token_entropies: np.ndarray) -> float:
    e = np.asarray(token_entropies, dtype=np.float64)
    return float(e.mean()) if e.size else 0.0


def majority_class_auroc() -> float:
    return 0.50


def random_baseline_proba(n: int, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).random(n)
