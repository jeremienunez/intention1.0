from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from modules.meta_limen.word2vec import (
    load_word_vectors,
    save_word_vectors,
    tokenize,
    train_word2vec,
)

ROOT = Path(__file__).resolve().parents[2]

# Two topics that share no word
TEXTS = ["cat dog fur paw", "dog paw cat", "cat fur dog"] * 5 + [
    "bond loan bank rate",
    "bank rate loan",
    "loan bond bank",
] * 5


def similarity(vectors, a, b):
    pair = torch.tensor([vectors[a], vectors[b]])
    return F.cosine_similarity(pair[0], pair[1], dim=0).item()


def test_tokenize_keeps_content_words():
    assert tokenize("The cell's DNA, and 2 énergies!") == [
        "cell",
        "dna",
        "énergies",
    ]


def test_words_used_together_get_close():
    # an epoch is one or two steps on so few words
    vectors = train_word2vec(TEXTS, dim=16, epochs=200)
    assert set(vectors) == set(" ".join(TEXTS).split())
    assert all(len(v) == 16 for v in vectors.values())
    for a, b, other in [("cat", "dog", "bank"), ("loan", "bank", "fur")]:
        assert similarity(vectors, a, b) > similarity(vectors, a, other) + 0.2


def test_same_seed_same_vectors():
    first = train_word2vec(TEXTS, dim=8, epochs=2, seed=1)
    assert train_word2vec(TEXTS, dim=8, epochs=2, seed=1) == first
    assert train_word2vec(TEXTS, dim=8, epochs=2, seed=2) != first


def test_result_does_not_depend_on_the_number_of_threads():
    texts = (ROOT / "data/conceptual_corpus/physics.txt").read_text()
    results = []
    initial = torch.get_num_threads()
    try:
        for threads in (1, 4):
            torch.set_num_threads(threads)
            results.append(train_word2vec(texts.splitlines(), epochs=2))
            assert torch.get_num_threads() == threads
    finally:
        torch.set_num_threads(initial)
    assert results[0] == results[1]


def test_corpus_without_related_words():
    with pytest.raises(ValueError, match="no two related words"):
        train_word2vec(["cell", "the bank"])


def test_word2vec_file_round_trip(tmp_path):
    path = tmp_path / "vectors.txt"
    save_word_vectors({"cat": [0.5, -1.0], "énergie": [0.25, 2.0]}, path)
    assert path.read_text(encoding="utf-8").startswith("2 2\ncat 0.5")
    assert load_word_vectors(path) == {
        "cat": [0.5, -1.0],
        "énergie": [0.25, 2.0],
    }


def test_glove_file_has_no_header(tmp_path):
    path = tmp_path / "glove.txt"
    path.write_text("cat 0.5 1\ndog 1 0\n", encoding="utf-8")
    assert load_word_vectors(path) == {"cat": [0.5, 1.0], "dog": [1.0, 0.0]}


@pytest.mark.parametrize("content", ["", "cat 0.5 1\ndog 1\n"])
def test_other_files_are_refused(tmp_path, content):
    path = tmp_path / "other.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="not a word2vec or GloVe"):
        load_word_vectors(path)
