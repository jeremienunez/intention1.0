"""
Word2Vec (skip-gram with negative sampling), small enough for a CPU.

This is the "simple embedding" MetaLIMEN starts from: it learns from the
conceptual corpus alone, without any pretrained language model.
"""

import re
from collections import Counter
from typing import Dict, List

import torch
import torch.nn.functional as F

from modules.meta_limen.reproducible import single_thread

# Function words: they carry no concept and appear in every domain
STOPWORDS = frozenset("""
    a about after all an and are around as at be because been before between
    but by can could do does each for from give given has have how in into is
    it its itself more most much no not of on once only or other others over
    same so some such than that the their them then these they this those
    through to toward under until up us we what when where which while who
    will with within without
    """.split())


def tokenize(text: str) -> List[str]:
    """Lower-case content words of a text, in order."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]


def _skip_gram_pairs(sentences: List[List[int]], window: int) -> torch.Tensor:
    pairs = [
        (center, sentence[j])
        for sentence in sentences
        for i, center in enumerate(sentence)
        for j in range(max(0, i - window), min(len(sentence), i + window + 1))
        if j != i
    ]
    return torch.tensor(pairs, dtype=torch.long)


@single_thread()
def train_word2vec(
    texts: List[str],
    dim: int = 64,
    window: int = 5,
    negatives: int = 5,
    epochs: int = 30,
    batch_size: int = 256,
    learning_rate: float = 0.01,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """
    Learn one vector per content word of the texts.

    Args:
        texts: sentences; words are only related inside a sentence.
        dim: size of the vectors.
        window: how far apart two related words can be.
        negatives: random words opposed to each real pair.
        epochs, batch_size, learning_rate: Adam settings.
        seed: same texts and same seed give the same vectors.

    Returns:
        the vector of each word, words sorted by decreasing frequency.
    """
    tokens = [tokenize(text) for text in texts]
    counts = Counter(word for sentence in tokens for word in sentence)
    vocab = sorted(counts, key=lambda w: (-counts[w], w))
    index = {word: i for i, word in enumerate(vocab)}
    pairs = _skip_gram_pairs(
        [[index[w] for w in sentence] for sentence in tokens], window
    )
    if len(pairs) == 0:
        raise ValueError("The corpus holds no two related words to learn from")

    generator = torch.Generator().manual_seed(seed)
    # negative words are drawn from the smoothed frequencies (Mikolov, 2013)
    noise = torch.tensor([counts[w] ** 0.75 for w in vocab])
    centers = (torch.rand(len(vocab), dim, generator=generator) - 0.5) / dim
    centers.requires_grad_()
    contexts = torch.zeros(len(vocab), dim, requires_grad=True)
    optimizer = torch.optim.Adam([centers, contexts], lr=learning_rate)

    for _ in range(epochs):
        order = torch.randperm(len(pairs), generator=generator)
        for batch in pairs[order].split(batch_size):
            center, context = centers[batch[:, 0]], contexts[batch[:, 1]]
            drawn = torch.multinomial(
                noise,
                len(batch) * negatives,
                replacement=True,
                generator=generator,
            )
            negative = contexts[drawn].view(len(batch), negatives, dim)
            close = (center * context).sum(-1)
            far = torch.einsum("bd,bnd->bn", center, negative)
            loss = -(F.logsigmoid(close) + F.logsigmoid(-far).sum(-1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return dict(zip(vocab, centers.detach().tolist()))


def save_word_vectors(vectors: Dict[str, List[float]], path: str) -> None:
    """Write vectors in the word2vec text format."""
    dim = len(next(iter(vectors.values())))
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(vectors)} {dim}\n")
        for word, vector in vectors.items():
            f.write(word + " " + " ".join(f"{x:.6f}" for x in vector) + "\n")


def load_word_vectors(path: str) -> Dict[str, List[float]]:
    """Read vectors in the word2vec or GloVe text format."""
    vectors = {}
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f):
            word, *values = line.rstrip().split(" ")
            if number == 0 and len(values) == 1:
                continue  # word2vec header: "<words> <dimension>"
            vectors[word] = [float(x) for x in values]
    if len({len(v) for v in vectors.values()}) != 1:
        raise ValueError(f"{path} is not a word2vec or GloVe text file")
    return vectors
