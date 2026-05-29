"""
Central configuration for the hallucination-probing pipeline.

Every tunable knob lives here so experiments are reproducible from a single
object and a single seed. Defaults are chosen to run on a free T4 (16 GB).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List
import json


@dataclass
class Config:
    # ---- reproducibility ----
    seed: int = 42

    # ---- model ----
    # Primary model (proposal 3.5). Fallbacks for GPU contention (proposal 3.9).
    model_name: str = "mistralai/Mistral-7B-v0.1"
    fallback_models: List[str] = field(
        default_factory=lambda: ["meta-llama/Llama-3.2-3B", "microsoft/Phi-3-mini-4k-instruct"]
    )
    load_in_4bit: bool = True          # bitsandbytes NF4 keeps Mistral-7B under 16 GB on a T4
    dtype: str = "bfloat16"
    max_new_tokens: int = 64           # factoid answers are short; keep generation cheap
    n_layers: int = 32                 # set automatically from the model at runtime

    # ---- data ----
    dataset: str = "halueval_qa"       # primary; "triviaqa" used only for OOD eval
    n_samples: int = 3000              # stratified subset (1500 / 1500)
    n_samples_fallback: int = 1000     # used if quota is tight (proposal 3.9)
    halueval_split: str = "qa"
    triviaqa_split: str = "rc.wikipedia"

    # ---- hidden-state extraction (proposal 3.5) ----
    # Layers to sweep: early / middle / late. Resolved against n_layers at runtime
    # so the same config works for a 32-layer or a 28-layer fallback model.
    layer_groups: dict = field(default_factory=lambda: {
        "early":  [1, 4, 8],
        "middle": [16, 18, 20],
        "late":   [28, 30, 32],
    })
    # Token positions: last prompt token, last generated token, mean-pool generated.
    token_positions: List[str] = field(
        default_factory=lambda: ["last_prompt", "last_gen", "mean_gen"]
    )

    # ---- prompting strategies (proposal 3.5) ----
    # Phase 2 uses only "zero_shot" (the core result). cot / factuality are Phase 3.
    prompt_strategies: List[str] = field(
        default_factory=lambda: ["zero_shot", "cot", "factuality"]
    )

    # ---- labelling (proposal 3.5 / 3.9) ----
    # exact-match after normalisation; token-F1 floor used to drop noisy labels.
    token_f1_clean_threshold: float = 0.3

    # ---- probing (proposal 3.5 / 3.7) ----
    test_size: float = 0.10
    val_size: float = 0.10
    n_bootstrap: int = 1000            # for AUROC 95% CIs (proposal 3.7 success criterion)
    success_auroc: float = 0.75        # core-claim threshold (added per feedback, 3.7)

    # ---- paths ----
    cache_dir: str = "cache"           # activations cached here; extraction runs ONCE
    results_dir: str = "results"

    def resolve_layers(self, n_layers: int) -> dict:
        """Clamp configured layer indices to the actual model depth."""
        out = {}
        for group, layers in self.layer_groups.items():
            out[group] = sorted({min(l, n_layers) for l in layers})
        return out

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path) as f:
            return cls(**json.load(f))


DEFAULT = Config()
