"""
Measures of the meta-intention space, on cosine distance (1 - similarity).
"""

from itertools import combinations
from typing import Dict

import torch
import torch.nn.functional as F

Points = Dict[str, torch.Tensor]  # domain -> [sentences, dim]


def cosine_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance between each row of a and each row of b, from 0 to 2."""
    return 1 - F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).t()


def domain_distances(positions: Points) -> Dict[str, float]:
    """Distance between each pair of domains, one position per domain."""
    return {
        f"{a}/{b}": cosine_distances(positions[a], positions[b]).item()
        for a, b in combinations(positions, 2)
    }


def centroids(points: Points) -> Points:
    """Mean direction of the sentences of each domain."""
    return {d: F.normalize(p, dim=-1).mean(0) for d, p in points.items()}


def coherence(points: Points) -> float:
    """Mean similarity between two different sentences of a same domain."""
    similarities = []
    for p in points.values():
        others = ~torch.eye(len(p), dtype=torch.bool)
        similarities.append((1 - cosine_distances(p, p))[others])
    return torch.cat(similarities).mean().item()


def separated_pairs(points: Points, threshold: float) -> float:
    """Share of sentence pairs from two domains farther than the threshold."""
    distances = [
        cosine_distances(a, b).flatten()
        for a, b in combinations(points.values(), 2)
    ]
    return (torch.cat(distances) > threshold).float().mean().item()


def nearest_domain_accuracy(points: Points, references: Points) -> float:
    """Share of sentences closer to their own domain than to the others."""
    names = list(points)
    centers = torch.stack([references[d] for d in names])
    hits = [
        cosine_distances(points[d], centers).argmin(-1) == i
        for i, d in enumerate(names)
    ]
    return torch.cat(hits).float().mean().item()
