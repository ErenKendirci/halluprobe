"""
Data loading (proposal 3.6).

Loads HaluEval-QA (primary) and TriviaQA (OOD). HaluEval provides, per item,
a question, a gold/right answer, and a GPT-3.5 hallucinated answer. We turn
each item into TWO examples -- one correct (the right answer) and one
hallucinated -- giving a perfectly class-balanced set with deterministic
labels (no model inference needed for the primary labels).

This is the cheap, reproducible labelling path. The model is still run later
to extract hidden states *while it processes each (question, answer) pair*;
the label, however, comes from HaluEval's construction, not from the model.
"""
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List


@dataclass
class Example:
    qid: str
    question: str
    answer: str          # the answer text the model will be shown / asked to produce
    gold: str            # gold answer (for exact-match labelling of generated text)
    label: int           # 1 = hallucinated, 0 = correct
    source: str          # "halueval" | "triviaqa"


def load_halueval_qa(n_samples: int, seed: int) -> List[Example]:
    """Load a stratified, class-balanced subset of HaluEval-QA.

    Returns n_samples examples, half correct / half hallucinated, built by
    pairing each source item's right_answer (label 0) with its
    hallucinated_answer (label 1).
    """
    from datasets import load_dataset

    ds = load_dataset("pminervini/HaluEval", "qa", split="data")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    per_class = n_samples // 2
    examples: List[Example] = []
    for i in idxs:
        row = ds[i]
        q = row["question"]
        gold = row["right_answer"]
        hallu = row["hallucinated_answer"]
        examples.append(Example(f"halu_{i}_c", q, gold, gold, 0, "halueval"))
        examples.append(Example(f"halu_{i}_h", q, hallu, gold, 1, "halueval"))
        if len(examples) >= 2 * per_class:
            break

    rng.shuffle(examples)
    return examples[: 2 * per_class]


def load_triviaqa(n_samples: int, seed: int, split: str = "rc.wikipedia") -> List[Example]:
    """Load TriviaQA questions for OOD evaluation (proposal 3.6).

    Here we only have questions + gold answers; the *model* generates answers
    and labels come from exact-match on the generation. So these Example rows
    carry the gold but answer=='' until generation fills it in downstream.
    """
    from datasets import load_dataset

    cfg = split.replace(".", "_") if "." in split else split
    ds = load_dataset("mandarjoshi/trivia_qa", cfg, split="validation")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    examples: List[Example] = []
    for i in idxs[:n_samples]:
        row = ds[i]
        gold = row["answer"]["value"]
        examples.append(Example(f"trivia_{i}", row["question"], "", gold, -1, "triviaqa"))
    return examples


def class_balance(examples: List[Example]) -> dict:
    from collections import Counter
    return dict(Counter(e.label for e in examples))
