"""
End-to-end pipeline entry point.

Usage (on a T4 with GPU):
    python scripts/run_pipeline.py --strategy zero_shot --n-samples 3000

Phase 2 (core result):  run with --strategy zero_shot only.
Phase 3 (optional):     also run cot and factuality, then compare.

Each run: load data -> (clean filter) -> extract+cache activations ->
run full ablation grid -> print best cell with practical interpretation.
"""
from __future__ import annotations
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.data import load_halueval_qa, class_balance
from src.labelling import is_clean
from src.extraction import extract
from src.ablation import run_ablation
from src.evaluation import interpret_auroc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="zero_shot",
                    choices=["zero_shot", "cot", "factuality"])
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--force", action="store_true", help="ignore activation cache")
    args = ap.parse_args()

    cfg = Config()
    if args.n_samples: cfg.n_samples = args.n_samples
    if args.model: cfg.model_name = args.model
    os.makedirs(cfg.results_dir, exist_ok=True)
    cfg.to_json(os.path.join(cfg.results_dir, "config_used.json"))

    print(f"[1/4] Loading HaluEval-QA ({cfg.n_samples} samples)...")
    examples = load_halueval_qa(cfg.n_samples, cfg.seed)
    print(f"      class balance: {class_balance(examples)}")

    print(f"[2/4] Applying token-F1 noise filter (threshold={cfg.token_f1_clean_threshold})...")
    before = len(examples)
    examples = [e for e in examples if is_clean(e.answer, e.gold, cfg.token_f1_clean_threshold)]
    print(f"      kept {len(examples)}/{before} after cleaning")

    print(f"[3/4] Extracting hidden states (strategy={args.strategy})... [GPU step]")
    result = extract(cfg, examples, args.strategy, use_provided_answer=True, force=args.force)
    print(f"      feature tensor X shape: {result['X'].shape}")

    print(f"[4/4] Running ablation grid...")
    out = run_ablation(cfg, result)
    b = out["best"]
    print("\n=== RESULT ===")
    print(f"Best cell: layer {b['layer']}, {b['position']}, {b['probe']} probe")
    print(f"AUROC = {b['auroc']:.3f}  ->  {interpret_auroc(b['auroc'])}")
    print(f"  (95% CI: {b['ci_low']:.3f}-{b['ci_high']:.3f}; "
          f"success threshold {cfg.success_auroc})")
    print(f"Full grid -> {out['csv']}")


if __name__ == "__main__":
    main()
