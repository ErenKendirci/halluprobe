"""
Probing classifiers (proposal 3.5, 3.7).

Trains Logistic Regression, Linear SVM, and an MLP on hidden-state features.
Probes are trained independently per (layer, token-position) cell so we can
build the ablation heatmap (proposal 3.7). All use class-weight balancing on
an 80/10/10 split with a fixed seed.
"""
from __future__ import annotations
import numpy as np
from typing import Dict, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split


def make_probe(kind: str, seed: int):
    if kind == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    elif kind == "svm":
        clf = SVC(kernel="linear", class_weight="balanced", probability=True,
                  random_state=seed)
    elif kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=500,
                            early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"Unknown probe kind: {kind}")
    return make_pipeline(StandardScaler(), clf)


def split_indices(n: int, y: np.ndarray, cfg) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 80/10/10 split, deterministic from cfg.seed."""
    idx = np.arange(n)
    train_idx, temp_idx = train_test_split(
        idx, test_size=cfg.test_size + cfg.val_size,
        stratify=y, random_state=cfg.seed)
    rel_val = cfg.val_size / (cfg.test_size + cfg.val_size)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=1 - rel_val,
        stratify=y[temp_idx], random_state=cfg.seed)
    return train_idx, val_idx, test_idx


def get_cell_features(result: Dict, layer_i: int, pos_i: int) -> np.ndarray:
    """Slice the [N, L, 3, dim] tensor down to [N, dim] for one (layer, pos)."""
    return result["X"][:, layer_i, pos_i, :]


def train_eval_cell(X: np.ndarray, y: np.ndarray, kind: str, cfg) -> Dict:
    """Train one probe on one feature cell, return scores + held-out probabilities."""
    from .evaluation import all_metrics
    tr, va, te = split_indices(len(y), y, cfg)
    probe = make_probe(kind, cfg.seed)
    probe.fit(X[tr], y[tr])
    proba_te = probe.predict_proba(X[te])[:, 1]
    metrics = all_metrics(y[te], proba_te)
    return dict(metrics=metrics, test_idx=te, proba=proba_te, probe=probe)
