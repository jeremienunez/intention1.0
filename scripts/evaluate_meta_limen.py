#!/usr/bin/env python3
"""
Measure the Sprint 1 criteria of MetaLIMEN on sentences it has not seen.

For each seed, a share of the corpus (`training.validation_split`) is set
aside. Word vectors and meta-intention space are learned from the rest, then
measured on:
- the intentions: one position per domain, from its one-line description;
- the sentences set aside.
The same measures before the space ("words") show what the space adds.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

# ensure project root on PYTHONPATH
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from modules.meta_limen import metrics
from modules.meta_limen.corpus import load_conceptual_corpus, split_corpus
from modules.meta_limen.meta_limen import (
    DomainIntentionMapper,
    MetaIntentionSpace,
    MetaLIMEN,
    SimpleWordEmbedder,
)
from modules.meta_limen.training import train_core
from modules.meta_limen.word2vec import train_word2vec


def embed(embedder, corpus):
    """Unit vector of each sentence, by domain."""
    mapper = DomainIntentionMapper()
    return {
        domain: torch.tensor([mapper.map(embedder.embed(s)) for s in texts])
        for domain, texts in corpus.items()
    }


def intention_distances(limen):
    """Distance between each pair of intentions, before and in the space."""
    intentions = limen.define_learning_intentions()
    return {
        stage: metrics.domain_distances(
            {i["domain"]: torch.tensor([i[key]]) for i in intentions}
        )
        for stage, key in (("words", "vector"), ("space", "meta_position"))
    }


def closest(distances):
    """The pair of domains with the smallest distance."""
    return min(distances.items(), key=lambda item: item[1])


def describe(points, references, threshold):
    """Measure sentences; references are the domains learned in training."""
    distances = metrics.domain_distances(metrics.centroids(points))
    return {
        "min_centroid_distance": min(distances.values()),
        "separated_pairs": metrics.separated_pairs(points, threshold),
        "coherence": metrics.coherence(points),
        "nearest_domain_accuracy": metrics.nearest_domain_accuracy(
            points, references
        ),
    }


def evaluate(config_path, config, corpus, seed):
    """Train on one split of the corpus and measure on the other."""
    config = {**config, "seed": seed}
    held_out = float(config["training"]["validation_split"])
    threshold = float(config["target_metrics"]["domain_distance"])
    train, test = split_corpus(corpus, held_out, seed)

    texts = [text for sentences in train.values() for text in sentences]
    dim = int(config["embedding_dim"])
    embedder = SimpleWordEmbedder(train_word2vec(texts, dim=dim, seed=seed))
    known, unseen = embed(embedder, train), embed(embedder, test)
    labels = [i for i, d in enumerate(known) for _ in known[d]]
    core, _ = train_core(
        torch.cat(list(known.values())), torch.tensor(labels), config
    )

    space = MetaIntentionSpace(dim=core.meta_dim, input_dim=dim, core=core)
    limen = MetaLIMEN(config_path, embedder=embedder, space=space)
    with torch.no_grad():
        located_known = {d: core(p) for d, p in known.items()}
        located_unseen = {d: core(p) for d, p in unseen.items()}
    return {
        "seed": seed,
        "sentences": sum(len(p) for p in unseen.values()),
        "sentences_without_known_word": sum(
            int((p.abs().sum(-1) == 0).sum()) for p in unseen.values()
        ),
        "intentions": intention_distances(limen),
        "unseen_sentences": {
            "words": describe(unseen, metrics.centroids(known), threshold),
            "space": describe(
                located_unseen, metrics.centroids(located_known), threshold
            ),
        },
    }


def summarize(runs, threshold):
    """Worst and mean values over the seeds, and the verdict."""
    worst = [min(r["intentions"]["space"].values()) for r in runs]
    summary = {
        "threshold": threshold,
        "min_intention_distance": min(worst),
        "seeds_above_threshold": sum(d > threshold for d in worst),
        "seeds": len(runs),
        "criterion_met": all(d > threshold for d in worst),
    }
    for stage in ("words", "space"):
        measures = [r["unseen_sentences"][stage] for r in runs]
        summary[stage] = {
            name: {
                "mean": sum(m[name] for m in measures) / len(measures),
                "worst": min(m[name] for m in measures),
            }
            for name in measures[0]
        }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Measure the Sprint 1 criteria of MetaLIMEN"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/meta_limen_4_domains.yaml",
        help="Path to meta_limen config YAML",
    )
    parser.add_argument(
        "--conceptual_data",
        type=str,
        default="data/conceptual_corpus",
        help="Directory with one <domain>.txt file per target domain",
    )
    parser.add_argument(
        "--seeds", type=int, default=5, help="Number of splits to measure"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Optional JSON report"
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    names = [d["name"] for d in config["target_domains"]]
    corpus = load_conceptual_corpus(args.conceptual_data, names)
    first = int(config.get("seed", 42))
    runs = [
        evaluate(args.config, config, corpus, seed)
        for seed in range(first, first + args.seeds)
    ]
    threshold = float(config["target_metrics"]["domain_distance"])
    summary = summarize(runs, threshold)

    print(f"Domains with an intention: {', '.join(names)}")
    print(f"Cosine distance between intentions (target > {threshold}):")
    for run in runs:
        pair, distance = closest(run["intentions"]["space"])
        before = min(run["intentions"]["words"].values())
        print(
            f"  seed {run['seed']}: closest pair {pair} at {distance:.3f}"
            f" (words alone: {before:.3f})"
        )
    print(f"Unseen sentences ({runs[0]['sentences']} per seed), mean [worst]:")
    for name in summary["space"]:
        words, space = summary["words"][name], summary["space"][name]
        print(
            f"  {name}: {space['mean']:.3f} [{space['worst']:.3f}]"
            f"  words alone: {words['mean']:.3f} [{words['worst']:.3f}]"
        )
    print(
        "Criterion met on"
        f" {summary['seeds_above_threshold']}/{summary['seeds']} seeds"
    )

    # the space that MetaLIMEN uses, trained on the whole corpus
    report = {"summary": summary, "runs": runs}
    checkpoint = config.get("meta_space_checkpoint")
    if checkpoint and Path(checkpoint).exists():
        report["saved_space"] = intention_distances(MetaLIMEN(args.config))
        pair, distance = closest(report["saved_space"]["space"])
        print(f"{checkpoint}: closest pair {pair} at {distance:.3f}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
