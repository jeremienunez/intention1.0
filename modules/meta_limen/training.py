"""
Training of the meta-intention space.
"""

from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from modules.meta_limen.core import MetaLimenCore
from modules.meta_limen.reproducible import single_thread

METRICS = ("coherence", "separation", "reg", "total")


@single_thread()
def train_core(
    vectors: torch.Tensor, labels: torch.Tensor, config: Dict[str, Any]
) -> Tuple[MetaLimenCore, Dict[str, List[float]]]:
    """
    Train MetaLimenCore to gather each domain and push the others away.

    Args:
        vectors: [samples, dim] unit embeddings, on the training device.
        labels: [samples] domain of each embedding.
        config: MetaLIMEN config; reads `training`, `meta_intention_space`,
            `meta_space_dim` and `seed`.

    Returns:
        the trained model and the average of each loss, epoch by epoch.
    """
    # training hyperparameters
    train_cfg = config.get("training", {})
    epochs = int(train_cfg.get("max_epochs", 5))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    batch_size = int(train_cfg.get("batch_size", 32))

    # loss weights/margins
    opt_cfg = train_cfg.get("intention_optimization", {})
    margin_cfg = config.get("meta_intention_space", {})
    loss_cfg = {
        "separation_weight": float(opt_cfg.get("separation_loss_weight", 0.3)),
        "coherence_weight": float(opt_cfg.get("coherence_loss_weight", 0.7)),
        "reg_weight": float(opt_cfg.get("regularization_weight", 0.1)),
        "separation_margin": float(margin_cfg.get("separation_penalty", 0.2)),
        "coherence_margin": float(margin_cfg.get("coherence_reward", 0.0)),
    }

    # init model, optimizer; the seed fixes both weights and batches
    torch.manual_seed(int(config.get("seed", 42)))
    model = MetaLimenCore(
        input_dim=vectors.shape[1],
        meta_dim=int(config.get("meta_space_dim", vectors.shape[1])),
    ).to(vectors.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(vectors, labels), batch_size=batch_size, shuffle=True
    )

    history = {"epoch": [], **{k: [] for k in METRICS}}
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_metrics = dict.fromkeys(METRICS, 0.0)
        for xb, yb in loader:
            optimizer.zero_grad()
            loss, metrics = model.loss(model(xb), yb, **loss_cfg)
            loss.backward()
            optimizer.step()
            for k in METRICS:
                epoch_metrics[k] += metrics[k] / len(loader)
        history["epoch"].append(epoch)
        for k in METRICS:
            history[k].append(epoch_metrics[k])
    return model.eval(), history
