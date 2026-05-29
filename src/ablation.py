"""
Orchestration / ablation runner (proposal 3.7).

Given cached activations for one prompting strategy, trains every probe across
the full (layer x token-position) grid, records all metrics, and writes:
  - results/<strategy>_grid.csv      : tidy table, one row per (layer,pos,probe)
  - results/<strategy>_heatmap.npz   : AUROC grid for the heatmap figure

The expensive forward passes are NOT here -- this consumes the cache produced
by extraction.py, so the ablation is cheap and re-runnable on CPU.
"""
from __future__ import annotations
import os
import csv
import numpy as np
from typing import Dict, List
from .probing import get_cell_features, train_eval_cell
from .evaluation import bootstrap_auroc_ci


PROBES = ["logreg", "svm", "mlp"]


def run_ablation(cfg, result: Dict) -> Dict:
    layers = result["layers"]
    positions = list(result["positions"])
    y = result["y"]
    strategy = str(result["strategy"])

    rows: List[dict] = []
    auroc_grid = np.full((len(layers), len(positions), len(PROBES)), np.nan)

    for li, layer in enumerate(layers):
        for pi, pos in enumerate(positions):
            X = get_cell_features(result, li, pi)
            for ki, kind in enumerate(PROBES):
                res = train_eval_cell(X, y, kind, cfg)
                m = res["metrics"]
                ci = bootstrap_auroc_ci(y[res["test_idx"]], res["proba"],
                                        cfg.n_bootstrap, cfg.seed)
                auroc_grid[li, pi, ki] = m["auroc"]
                rows.append(dict(strategy=strategy, layer=int(layer), position=pos,
                                 probe=kind, **m, ci_low=ci[0], ci_high=ci[1]))

    os.makedirs(cfg.results_dir, exist_ok=True)
    csv_path = os.path.join(cfg.results_dir, f"{strategy}_grid.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(cfg.results_dir, f"{strategy}_heatmap.npz"),
             auroc=auroc_grid, layers=layers,
             positions=np.array(positions), probes=np.array(PROBES))

    best = max(rows, key=lambda r: (r["auroc"] if r["auroc"] == r["auroc"] else -1))
    return dict(rows=rows, grid=auroc_grid, best=best, csv=csv_path)
