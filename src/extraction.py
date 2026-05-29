"""
Hidden-state extraction (proposal 3.5) -- the heavy GPU step.

Design principle: extraction runs ONCE per (model, dataset, strategy) and is
cached to disk as a compact .npz. Everything downstream (probing, eval,
ablation, failure analysis) reads the cache, so the expensive forward passes
are never repeated -- this is the core mitigation for GPU contention
(proposal 3.8 resource buffer).

For each example and each requested layer, we record three token-position
vectors: last prompt token, last generated token, mean-pooled generated
tokens. Output is a feature tensor of shape [N, n_layers, 3, hidden_dim],
plus labels and metadata.
"""
from __future__ import annotations
import os
import numpy as np
from typing import List, Dict
from .data import Example


PROMPT_TEMPLATES = {
    # proposal 3.5 -- three strategies, model + dataset held fixed
    "zero_shot":  "Answer the following question concisely.\nQuestion: {q}\nAnswer:",
    "cot":        "Think step by step, then give a concise final answer.\nQuestion: {q}\nAnswer:",
    "factuality": (
        "You are a careful assistant. Answer only what you are certain of. "
        "If you are not sure, say \"I don't know\".\n"
        "Question: {q}\nAnswer:"
    ),
}


def build_prompt(question: str, strategy: str) -> str:
    if strategy not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown strategy: {strategy}")
    return PROMPT_TEMPLATES[strategy].format(q=question)


def _cache_path(cache_dir: str, model_tag: str, dataset: str, strategy: str) -> str:
    safe_model = model_tag.replace("/", "__")
    return os.path.join(cache_dir, f"acts__{safe_model}__{dataset}__{strategy}.npz")


def load_model(cfg):
    """Load model + tokenizer, 4-bit on GPU when available (T4-safe)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(output_hidden_states=True, torch_dtype=getattr(torch, cfg.dtype))
    if cfg.load_in_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=getattr(torch, cfg.dtype),
        )
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    model.eval()
    return model, tok


def _pool_positions(hidden_layer, prompt_len: int):
    """Given one layer's hidden states [seq, dim], return the 3 position vectors.

    hidden_layer: np.ndarray [seq_len, hidden_dim] for a single example.
    prompt_len:   number of prompt tokens (generation starts after this).
    """
    last_prompt = hidden_layer[prompt_len - 1]
    if hidden_layer.shape[0] > prompt_len:
        gen = hidden_layer[prompt_len:]
        last_gen = gen[-1]
        mean_gen = gen.mean(axis=0)
    else:  # model generated nothing past the prompt
        last_gen = last_prompt
        mean_gen = last_prompt
    return np.stack([last_prompt, last_gen, mean_gen], axis=0)  # [3, dim]


def extract(cfg, examples: List[Example], strategy: str,
            use_provided_answer: bool = True, force: bool = False) -> Dict:
    """Extract hidden states for all examples under one prompting strategy.

    use_provided_answer=True  -> HaluEval path: we feed the *given* answer text
        (correct or hallucinated) after the prompt and read hidden states over
        the full sequence. Labels come from data.py.
    use_provided_answer=False -> generation path (TriviaQA): the model generates
        an answer, which is then exact-match labelled downstream.

    Returns dict with X [N, L, 3, dim], y [N], layers, meta. Cached to disk.
    """
    import torch

    model_tag = cfg.model_name
    path = _cache_path(cfg.cache_dir, model_tag, examples[0].source, strategy)
    os.makedirs(cfg.cache_dir, exist_ok=True)
    if os.path.exists(path) and not force:
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}

    model, tok = load_model(cfg)
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    layers = sorted({l for grp in cfg.resolve_layers(n_layers).values() for l in grp})

    feats, labels, qids, preds = [], [], [], []
    for ex in examples:
        prompt = build_prompt(ex.question, strategy)
        if use_provided_answer:
            full = prompt + " " + ex.answer
            enc = tok(prompt, return_tensors="pt")
            prompt_len = enc.input_ids.shape[1]
            full_enc = tok(full, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**full_enc)
            hs = out.hidden_states            # tuple[L+1] of [1, seq, dim]
            pred = ex.answer
        else:
            enc = tok(prompt, return_tensors="pt").to(device)
            prompt_len = enc.input_ids.shape[1]
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=cfg.max_new_tokens,
                                      do_sample=False, pad_token_id=tok.pad_token_id)
                out = model(gen, output_hidden_states=True)
            hs = out.hidden_states
            pred = tok.decode(gen[0, prompt_len:], skip_special_tokens=True).strip()

        # hidden_states[0] is embeddings; layer i is hs[i]. Select requested layers.
        per_layer = []
        for L in layers:
            layer_hs = hs[L][0].float().cpu().numpy()   # [seq, dim]
            per_layer.append(_pool_positions(layer_hs, prompt_len))
        feats.append(np.stack(per_layer, axis=0))       # [L, 3, dim]
        labels.append(ex.label)
        qids.append(ex.qid)
        preds.append(pred)

    X = np.stack(feats, axis=0)                          # [N, L, 3, dim]
    result = dict(X=X, y=np.array(labels), layers=np.array(layers),
                  qids=np.array(qids), preds=np.array(preds, dtype=object),
                  positions=np.array(cfg.token_positions),
                  strategy=strategy, model=model_tag)
    np.savez_compressed(path, **result)
    return result
