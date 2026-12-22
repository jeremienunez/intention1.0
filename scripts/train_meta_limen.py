#!/usr/bin/env python3
"""
Script to train the MetaLimenCore model on pre-linguistic domain descriptions.

With --conceptual_data, word vectors are first learned from the corpus, and the
space is trained on its sentences instead of the one-line descriptions.
"""

import os
import sys
import argparse
import yaml
import json
from pathlib import Path

import torch

# ensure project root on PYTHONPATH
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.meta_limen.corpus import load_conceptual_corpus
from modules.meta_limen.meta_limen import (
    DomainIntentionMapper,
    SimpleWordEmbedder,
    build_embedder,
)
from modules.meta_limen.training import train_core
from modules.meta_limen.word2vec import save_word_vectors, train_word2vec


def main():
    parser = argparse.ArgumentParser(
        description="Train MetaLimenCore on domain descriptions."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to meta_limen config YAML",
    )
    parser.add_argument(
        "--conceptual_data",
        type=str,
        default=None,
        help="Directory with one <domain>.txt file per target domain",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for model and metrics",
    )
    args = parser.parse_args()

    # load config
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # prepare dataset from config target_domains
    domains = config.get("target_domains", [])
    if args.conceptual_data:
        corpus = load_conceptual_corpus(
            args.conceptual_data, [d["name"] for d in domains]
        )
    else:
        corpus = {d["name"]: [d.get("description", "")] for d in domains}
    texts = [text for sentences in corpus.values() for text in sentences]
    labels = [i for i, name in enumerate(corpus) for _ in corpus[name]]

    # ready output dir
    os.makedirs(args.output, exist_ok=True)

    # choose embedder based on config
    embed_type = str(config.get("simple_embedder", "word2vec")).lower()
    if embed_type == "word2vec" and args.conceptual_data:
        vectors = train_word2vec(
            texts,
            dim=int(config.get("embedding_dim", 64)),
            seed=int(config.get("seed", 42)),
        )
        words_path = os.path.join(args.output, "word_vectors.txt")
        save_word_vectors(vectors, words_path)
        print(f"{len(vectors)} word vectors saved to {words_path}")
        embedder = SimpleWordEmbedder(vectors)
    else:
        embedder = build_embedder(config)
    print(f"[DEBUG] Using embedder dimension: {embedder.dim}")

    # embed sentences, as MetaLIMEN does before it locates them
    mapper = DomainIntentionMapper()
    embeds = [mapper.map(embedder.embed(text)) for text in texts]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training on device: {device}")
    X = torch.tensor(embeds, dtype=torch.float, device=device)
    y = torch.tensor(labels, dtype=torch.long, device=device)

    model, history = train_core(X, y, config)
    epochs = len(history["epoch"])
    for i, epoch in enumerate(history["epoch"]):
        print(
            f"Epoch {epoch}/{epochs}: total={history['total'][i]:.4f},"
            f" coh={history['coherence'][i]:.4f},"
            f" sep={history['separation'][i]:.4f},"
            f" reg={history['reg'][i]:.4f}"
        )

    # save model
    model_path = os.path.join(args.output, "meta_limen_core.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    # save metrics
    metrics_path = os.path.join(args.output, "training_history.json")
    with open(metrics_path, "w") as mf:
        json.dump(history, mf, indent=2)
    print(f"Training history saved to {metrics_path}")


if __name__ == "__main__":
    main()
