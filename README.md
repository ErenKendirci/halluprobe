# Detecting LLM Hallucinations via Hidden-State Probing

**CS 455 Term Project — Spring 2025/2026**
Mehmet Eren Kendirci (32219), Ali Durmuş Abay (32173)

Does prompt engineering modulate the internal hallucination signal that a
linear probe can read off a transformer's hidden states? We train probes on
Mistral-7B hidden states (HaluEval-QA), sweep layers × token positions, and
compare three prompting strategies — measuring everything with AUROC.

## Reproducibility

Developed on Colab Pro but **verified to run on a free T4 (16 GB)**. Mistral-7B
is loaded in 4-bit (NF4) to fit. Every result is keyed to `seed=42` in
`src/config.py`, and extracted activations are cached to `cache/` so the
expensive forward passes run exactly once.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# Phase 2 — the core result (zero-shot only):
python scripts/run_pipeline.py --strategy zero_shot --n-samples 3000

# Phase 3 — optional prompting comparison:
python scripts/run_pipeline.py --strategy cot
python scripts/run_pipeline.py --strategy factuality

# Tight on GPU? Use the fallback model + smaller subset:
python scripts/run_pipeline.py --model meta-llama/Llama-3.2-3B --n-samples 1000
```

Outputs land in `results/`: a tidy `<strategy>_grid.csv` (one row per
layer × position × probe with all metrics + bootstrap CIs) and
`<strategy>_heatmap.npz` for the ablation figure.

## Repository layout

```
src/
  config.py       Central Config dataclass — every knob, one seed
  data.py         HaluEval-QA + TriviaQA loaders, stratified subsampling
  labelling.py    Normalisation, exact-match, token-F1 noise filter
  extraction.py   Hidden-state extraction (GPU) + prompt templates + caching
  probing.py      LR / SVM / MLP probes, 80/10/10 stratified split
  evaluation.py   AUROC + F1 + bootstrap CIs + practical interpretation band
  baselines.py    Output-space baselines (log-prob, entropy)
  ablation.py     Full layer × position grid runner -> CSV + heatmap
scripts/
  run_pipeline.py End-to-end entry point
```

## Method (one paragraph)

A response is labelled *hallucinated* if it fails normalised exact-match
against the gold answer. For each (question, answer) pair we read Mistral's
hidden states at early/middle/late layers and three token positions
(last-prompt, last-generated, mean-pooled), train probes per cell, and report
AUROC. We then repeat under three prompting strategies and test whether the
AUROC shift between them exceeds the bootstrap 95% CI. Output-space baselines
(perplexity, entropy) set the bar the probes must clear.

## What was tested without a GPU

The labelling rules, the probing/evaluation math, and the full ablation runner
are all unit- and integration-tested on synthetic signal data (see commit
history). Only model loading and extraction require GPU hardware.

## AI assistance disclosure

Per the course academic-integrity policy, AI assistance (Claude) was used for
code scaffolding and report drafting; all design decisions, runs, and results
are the authors' own. Specific uses are itemised in the final report.
