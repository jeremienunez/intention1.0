"""Loss, training, measures and position of the meta-intention space."""

import pytest
import torch
from modules.meta_limen import metrics
from modules.meta_limen.core import MetaLimenCore
from modules.meta_limen.corpus import load_conceptual_corpus, split_corpus
from modules.meta_limen.meta_limen import MetaIntentionSpace
from modules.meta_limen.training import train_core

X_AXIS, Y_AXIS = [1.0, 0.0], [0.0, 1.0]


def test_loss_is_zero_when_domains_are_apart():
    points = torch.tensor([X_AXIS, [2.0, 0.0], Y_AXIS])
    _, parts = MetaLimenCore(2, 2).loss(points, torch.tensor([0, 0, 1]))
    assert parts["coherence"] == pytest.approx(0, abs=1e-6)
    assert parts["separation"] == 0


def test_loss_values_and_margins():
    # one point per domain, both at the same place: similarity 1
    points, labels = torch.tensor([X_AXIS, X_AXIS]), torch.tensor([0, 1])
    total, parts = MetaLimenCore(2, 2).loss(points, labels)
    assert parts["separation"] == pytest.approx(0.8)
    assert total.item() == pytest.approx(0.3 * 0.8 + 0.1 * 1)

    # one domain, orthogonal points: 2 pairs out of 4 are 1 too far
    points, labels = torch.tensor([X_AXIS, Y_AXIS]), torch.tensor([0, 0])
    _, parts = MetaLimenCore(2, 2).loss(points, labels, coherence_margin=0.2)
    assert parts["coherence"] == pytest.approx(0.4)


def test_batch_with_a_single_domain_gives_a_finite_loss():
    model = MetaLimenCore(2, 2)
    total, parts = model.loss(
        model(torch.tensor([X_AXIS, Y_AXIS])), torch.tensor([3, 3])
    )
    total.backward()
    assert parts["separation"] == 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_training_separates_domains_and_is_reproducible():
    generator = torch.Generator().manual_seed(0)
    centers = torch.tensor([[1.0, 0.2, 0.1], [1.0, -0.2, 0.1]])
    labels = torch.arange(20) % 2
    noise = 0.02 * torch.randn(20, 3, generator=generator)
    vectors = centers[labels] + noise
    config = {"meta_space_dim": 8, "training": {"max_epochs": 60}}

    model, history = train_core(vectors, labels, config)
    again, _ = train_core(vectors, labels, config)

    assert history["epoch"][-1] == 60
    assert history["separation"][-1] < history["separation"][0] / 2
    with torch.no_grad():
        points = {str(i): model(vectors[labels == i]) for i in range(2)}
        assert torch.equal(model(vectors), again(vectors))
    assert metrics.nearest_domain_accuracy(
        points, metrics.centroids(points)
    ) == pytest.approx(1)
    assert metrics.domain_distances(metrics.centroids(points))["0/1"] > 0.7


def test_measures():
    points = {
        "a": torch.tensor([X_AXIS, X_AXIS]),
        "b": torch.tensor([Y_AXIS, [0.0, 3.0]]),
        "c": torch.tensor([[-1.0, 0.0], Y_AXIS]),
    }
    centers = {"a": [1.0, 0], "b": [0, 1.0], "c": [-1.0, 0]}
    centers = {d: torch.tensor(c) for d, c in centers.items()}

    assert metrics.domain_distances(centers) == pytest.approx(
        {"a/b": 1, "a/c": 2, "b/c": 1}
    )
    # pairs inside a, b and c: similarity 1, 1 and 0
    assert metrics.coherence(points) == pytest.approx(2 / 3)
    # a/b: 4 pairs of 4, a/c: 4 of 4, b/c: 2 of 4
    assert metrics.separated_pairs(points, 0.7) == pytest.approx(10 / 12)
    # the second sentence of c sits on b
    assert metrics.nearest_domain_accuracy(points, centers) == pytest.approx(
        5 / 6
    )


def test_untrained_space_is_a_fixed_projection():
    space = MetaIntentionSpace(dim=64, input_dim=2)
    position = torch.tensor(space.locate(X_AXIS))
    assert position.norm().item() == pytest.approx(1)
    assert space.locate(X_AXIS) == MetaIntentionSpace(64, 2).locate(X_AXIS)
    opposite = torch.tensor(space.locate([-1.0, 0.0]))
    assert torch.allclose(opposite, -position)


def test_trained_space_is_read_from_its_checkpoint(tmp_path):
    core = MetaLimenCore(input_dim=2, meta_dim=5)
    torch.save(core.state_dict(), tmp_path / "core.pt")
    space = MetaIntentionSpace.load(tmp_path / "core.pt")
    with torch.no_grad():
        expected = torch.nn.functional.normalize(
            core(torch.tensor(X_AXIS)), dim=0
        )
    assert space.dim == 5
    assert space.map_domain_to_intention(X_AXIS) == expected.tolist()


def test_corpus_is_split_by_domain(tmp_path):
    for domain in ("a", "b"):
        lines = "\n\n".join(f"{domain} {i}" for i in range(10))
        (tmp_path / f"{domain}.txt").write_text(lines, encoding="utf-8")
    corpus = load_conceptual_corpus(tmp_path, ["a", "b"])
    train, test = split_corpus(corpus, 0.2, seed=1)
    for domain, sentences in corpus.items():
        assert (len(train[domain]), len(test[domain])) == (8, 2)
        assert sorted(train[domain] + test[domain]) == sorted(sentences)
    assert split_corpus(corpus, 0.2, seed=1) == (train, test)


def test_missing_corpus_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="physics.txt"):
        load_conceptual_corpus(tmp_path, ["physics"])
