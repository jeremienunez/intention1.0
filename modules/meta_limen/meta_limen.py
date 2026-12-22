#!/usr/bin/env python3
"""
MetaLIMEN module: defines pre-linguistic learning intentions.
"""

from typing import Any, Dict, List, Optional

import torch
import yaml

from modules.meta_limen.core import MetaLimenCore
from modules.meta_limen.embedder import DeepSeekEmbedder
from modules.meta_limen.word2vec import load_word_vectors, tokenize


class SimpleWordEmbedder:
    """Embeds a text as the mean of its word vectors (Word2Vec, GloVe)."""

    def __init__(self, vectors: Dict[str, List[float]]):
        self.vectors = vectors
        self.dim = len(next(iter(vectors.values())))

    def embed(self, text: str) -> List[float]:
        """Zero vector when the text holds no known word."""
        known = [self.vectors[w] for w in tokenize(text) if w in self.vectors]
        if not known:
            return [0.0] * self.dim
        return torch.tensor(known).mean(dim=0).tolist()


class MetaIntentionSpace:
    """
    Meta-intention space: gives each embedding a unit position.

    With a trained MetaLimenCore, domains are gathered and separated as its
    loss asks. Without one, the space is a fixed random projection
    (`initialization: random_normal`): it keeps the similarities of the
    embeddings more or less as they are, and separates nothing by itself.
    """

    def __init__(
        self,
        dim: int = 64,
        input_dim: int = 64,
        core: Optional[MetaLimenCore] = None,
        seed: int = 42,
    ):
        self.dim = dim
        self.core = core
        generator = torch.Generator().manual_seed(seed)
        self.projection = torch.randn(input_dim, dim, generator=generator)

    @classmethod
    def load(cls, checkpoint: str) -> "MetaIntentionSpace":
        """Read a space trained by scripts/train_meta_limen.py."""
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        input_dim = state["encoder.0.weight"].shape[1]
        dim = state["encoder.2.weight"].shape[0]
        core = MetaLimenCore(input_dim=input_dim, meta_dim=dim)
        core.load_state_dict(state)
        return cls(dim=dim, input_dim=input_dim, core=core.eval())

    def locate(self, embedding: List[float]) -> List[float]:
        x = torch.tensor(embedding, dtype=torch.float)
        with torch.no_grad():
            position = (
                self.core(x) if self.core is not None else x @ self.projection
            )
        return torch.nn.functional.normalize(position, dim=0).tolist()

    def map_domain_to_intention(self, embedding: List[float]) -> List[float]:
        return self.locate(embedding)


class DomainIntentionMapper:
    """Maps domain to intention vector by normalizing embeddings."""

    def map(self, domain_vector: List[float]) -> List[float]:
        """Normalize the domain vector to unit length."""
        v = torch.tensor(domain_vector, dtype=torch.float)
        v = torch.nn.functional.normalize(v, p=2, dim=0)
        return v.tolist()


class SimpleCurriculumGenerator:
    """Generates curriculum schedule based on intentions."""

    def __init__(self):
        pass

    def create_data_filter_criteria(self, intention: Dict) -> Dict:
        """Generate simple data filtering criteria from an intention."""
        # Use keywords from the config, or every word of the description
        criteria = {
            "keywords": (
                intention.get("keywords")
                or intention.get("description", "").split()
            ),
            "objectives": intention.get("learning_objectives", []),
            # placeholder complexity based on number of objectives
            "complexity_level": (
                "medium"
                if len(intention.get("learning_objectives", [])) > 2
                else "low"
            ),
        }
        return criteria

    def create_progression_stages(self, intention: Dict) -> List[Dict]:
        """
        Generate progression stages based on learning objectives and curriculum
        weight.
        """
        objectives = intention.get("learning_objectives", [])
        total_weight = float(intention.get("curriculum_weight", 0.0))
        num = len(objectives)
        # equally distribute weight across objectives
        weight_per = total_weight / num if num > 0 else 0.0
        stages = []
        for idx, obj in enumerate(objectives):
            stages.append(
                {"stage": idx + 1, "objective": obj, "weight": weight_per}
            )
        return stages


def build_embedder(config: Dict[str, Any]):
    """Choose the embedder of the config: word2vec (or glove) or deepseek."""
    embed_type = str(config.get("simple_embedder", "word2vec")).lower()
    path = config.get("pretrained_embeddings")
    if embed_type == "deepseek":
        return DeepSeekEmbedder(path)
    if not path:
        raise ValueError(
            f"simple_embedder: {embed_type} needs word vectors in"
            " `pretrained_embeddings`; scripts/train_meta_limen.py"
            " --conceptual_data writes some"
        )
    return SimpleWordEmbedder(load_word_vectors(path))


class MetaLIMEN:
    """MetaLIMEN for defining learning intentions from config."""

    def __init__(
        self,
        config_path: str,
        embedder: Any = None,
        space: Optional[MetaIntentionSpace] = None,
    ):
        """
        Args:
            config_path: MetaLIMEN YAML config.
            embedder: replaces the embedder named by the config.
            space: replaces the space named by the config.
        """
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.simple_embedder = embedder or build_embedder(self.config)
        checkpoint = self.config.get("meta_space_checkpoint")
        if space is None and checkpoint:
            space = MetaIntentionSpace.load(checkpoint)
        self.meta_intention_space = space or MetaIntentionSpace(
            dim=self.config.get("meta_space_dim", 64),
            input_dim=self.simple_embedder.dim,
            seed=self.config.get("seed", 42),
        )
        self.domain_mapper = DomainIntentionMapper()
        self.curriculum_generator = SimpleCurriculumGenerator()

    def calculate_priority(self, dom_config: Dict) -> float:
        return dom_config.get("priority", 0.0)

    def calculate_curriculum_weight(self, dom_config: Dict) -> float:
        return dom_config.get("curriculum_weight", 0.0)

    def extract_learning_objectives(self, description: str) -> List[str]:
        """Words of the description, for want of stated objectives."""
        return description.split()

    def calculate_curriculum_priorities(
        self, dom_config: Dict
    ) -> Dict[str, float]:
        return dom_config.get("curriculum_priorities") or {
            dom_config.get("name"): dom_config.get("curriculum_weight", 0.0)
        }

    def define_learning_intentions(self) -> List[Dict]:
        meta_intentions = []
        for dom in self.config.get("target_domains", []):
            desc = dom.get("description", "")
            embedding = self.simple_embedder.embed(desc)
            if not any(embedding):
                raise ValueError(
                    f"{dom.get('name')}: the embedder knows no word of"
                    f" '{desc}'"
                )
            domain_vector = self.domain_mapper.map(embedding)
            meta_pos = self.meta_intention_space.map_domain_to_intention(
                domain_vector
            )
            intent = {
                "domain": dom.get("name"),
                "description": desc,
                "vector": domain_vector,
                "meta_position": meta_pos,
                "learning_priority": self.calculate_priority(dom),
                "curriculum_weight": self.calculate_curriculum_weight(dom),
                "learning_objectives": (
                    dom.get("learning_objectives")
                    or self.extract_learning_objectives(desc)
                ),
                "keywords": dom.get("keywords") or desc.split(),
                "curriculum_priorities": self.calculate_curriculum_priorities(
                    dom
                ),
            }
            meta_intentions.append(intent)
        return meta_intentions

    def generate_sft_curriculum(
        self, meta_intentions: List[Dict]
    ) -> Dict[str, Any]:
        curriculum = {
            "data_filtering_criteria": {},
            "priority_weights": {},
            "progression_stages": [],
        }
        for intent in meta_intentions:
            domain = intent.get("domain")
            curriculum["data_filtering_criteria"][domain] = (
                self.curriculum_generator.create_data_filter_criteria(intent)
            )
            curriculum["priority_weights"][domain] = intent.get(
                "curriculum_priorities"
            )
            stages = self.curriculum_generator.create_progression_stages(
                intent
            )
            curriculum["progression_stages"].extend(stages)
        return curriculum

    def provide_sft_guidance(
        self, training_data: Any, meta_intentions: List[Dict]
    ) -> Dict[str, Any]:
        guidance = {
            "filtered_data": {},
            "loss_weights": {},
            "curriculum_schedule": [],
        }
        for intent in meta_intentions:
            domain = intent.get("domain")
            guidance["filtered_data"][domain] = training_data
            guidance["loss_weights"][domain] = intent.get("learning_priority")
        sft_curriculum = self.generate_sft_curriculum(meta_intentions)
        guidance["curriculum_schedule"] = sft_curriculum.get(
            "progression_stages", []
        )
        return guidance
