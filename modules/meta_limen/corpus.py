"""
Conceptual corpus: one `<domain>.txt` file per domain, one sentence per line.
"""

import random
from pathlib import Path
from typing import Dict, List, Tuple

Corpus = Dict[str, List[str]]


def load_conceptual_corpus(directory: str, domains: List[str]) -> Corpus:
    """Read the sentences of each domain."""
    corpus = {}
    for domain in domains:
        path = Path(directory) / f"{domain}.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"No conceptual corpus for {domain}: {path}"
            )
        lines = path.read_text(encoding="utf-8").splitlines()
        corpus[domain] = [line.strip() for line in lines if line.strip()]
    return corpus


def split_corpus(
    corpus: Corpus, held_out: float, seed: int
) -> Tuple[Corpus, Corpus]:
    """Set aside the same share of sentences in each domain, at random."""
    rng = random.Random(seed)
    train, test = {}, {}
    for domain, sentences in corpus.items():
        shuffled = rng.sample(sentences, len(sentences))
        size = round(len(shuffled) * held_out)
        test[domain], train[domain] = shuffled[:size], shuffled[size:]
    return train, test
