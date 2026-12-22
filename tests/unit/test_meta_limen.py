import pytest
import torch
import yaml
from modules.meta_limen.meta_limen import MetaLIMEN, SimpleWordEmbedder


def test_define_learning_intentions(config_file):
    meta = MetaLIMEN(config_file)
    intents = meta.define_learning_intentions()
    assert isinstance(intents, list)
    # Should generate one intention per configured domain
    config = yaml.safe_load(open(config_file))
    expected_domains = {d["name"] for d in config["target_domains"]}
    assert len(intents) == len(expected_domains)
    domains = {i["domain"] for i in intents}
    assert domains == expected_domains
    for intent in intents:
        # Verify required keys and types
        assert isinstance(intent.get("description"), str)
        assert isinstance(intent.get("vector"), list)
        assert isinstance(intent.get("meta_position"), list)
        assert isinstance(intent.get("learning_priority"), float)
        assert isinstance(intent.get("curriculum_weight"), float)
        assert isinstance(intent.get("learning_objectives"), list)
        assert isinstance(intent.get("curriculum_priorities"), dict)


def test_generate_sft_curriculum(config_file):
    meta = MetaLIMEN(config_file)
    intents = meta.define_learning_intentions()
    curriculum = meta.generate_sft_curriculum(intents)
    # Basic structure
    assert "data_filtering_criteria" in curriculum
    assert "priority_weights" in curriculum
    assert "progression_stages" in curriculum
    # Domain keys
    config = yaml.safe_load(open(config_file))
    for domain in [d["name"] for d in config["target_domains"]]:
        assert domain in curriculum["data_filtering_criteria"]
        assert domain in curriculum["priority_weights"]
        # Placeholder implementations return dict for both
        assert isinstance(curriculum["data_filtering_criteria"][domain], dict)
        assert isinstance(curriculum["priority_weights"][domain], dict)
    # progression_stages defaults to empty list
    assert isinstance(curriculum["progression_stages"], list)


def test_provide_sft_guidance(config_file):
    meta = MetaLIMEN(config_file)
    intents = meta.define_learning_intentions()
    sample_data = ["item1", "item2"]
    guidance = meta.provide_sft_guidance(sample_data, intents)
    # Basic keys
    assert "filtered_data" in guidance
    assert "loss_weights" in guidance
    assert "curriculum_schedule" in guidance
    # filtered_data and loss_weights contain each domain
    for intent in intents:
        domain = intent["domain"]
        assert guidance["filtered_data"][domain] == sample_data
        assert isinstance(guidance["loss_weights"][domain], float)
    # curriculum_schedule is list
    assert isinstance(guidance["curriculum_schedule"], list)


def write_config(path, **config):
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def test_positions_are_not_a_placeholder(config_file):
    intents = MetaLIMEN(config_file).define_learning_intentions()
    positions = torch.tensor([i["meta_position"] for i in intents])
    assert positions.shape == (6, 64)
    assert torch.allclose(positions.norm(dim=1), torch.ones(6))
    assert len({tuple(i["meta_position"]) for i in intents}) == 6


def test_simple_word_embedder_averages_known_words():
    embedder = SimpleWordEmbedder({"cat": [1.0, 0.0], "dog": [0.0, 1.0]})
    assert embedder.dim == 2
    assert embedder.embed("The cat, the dog and a bird") == [0.5, 0.5]
    assert embedder.embed("bird") == [0.0, 0.0]


def test_word_vectors_named_by_the_config(tmp_path):
    vectors = tmp_path / "vectors.txt"
    vectors.write_text("2 2\ncat 1 0\nbank 0 1\n", encoding="utf-8")
    config = write_config(
        tmp_path / "config.yaml",
        simple_embedder="word2vec",
        pretrained_embeddings=str(vectors),
        target_domains=[
            {
                "name": "biology",
                "description": "the cat",
                "keywords": ["animal"],
                "learning_objectives": ["observe", "classify", "compare"],
                "curriculum_priorities": {"zoology": 1.0},
                "curriculum_weight": 0.6,
            },
            {"name": "economics", "description": "the bank"},
        ],
    )
    meta = MetaLIMEN(config)
    biology, economics = intents = meta.define_learning_intentions()

    assert biology["vector"] == [1.0, 0.0]
    assert biology["curriculum_priorities"] == {"zoology": 1.0}
    # nothing stated: the words of the description, the weight of the domain
    assert economics["learning_objectives"] == ["the", "bank"]
    assert economics["curriculum_priorities"] == {"economics": 0.0}

    curriculum = meta.generate_sft_curriculum(intents)
    assert curriculum["data_filtering_criteria"]["biology"] == {
        "keywords": ["animal"],
        "objectives": ["observe", "classify", "compare"],
        "complexity_level": "medium",
    }
    stages = curriculum["progression_stages"][:3]
    assert [s["weight"] for s in stages] == pytest.approx([0.2] * 3)


def test_unknown_description_is_refused(tmp_path):
    config = write_config(
        tmp_path / "config.yaml",
        target_domains=[{"name": "physics", "description": "motion"}],
    )
    meta = MetaLIMEN(config, embedder=SimpleWordEmbedder({"cat": [1.0]}))
    with pytest.raises(ValueError, match="physics: the embedder knows no"):
        meta.define_learning_intentions()


def test_word2vec_without_vectors_is_refused(tmp_path):
    config = write_config(tmp_path / "config.yaml", target_domains=[])
    with pytest.raises(ValueError, match="pretrained_embeddings"):
        MetaLIMEN(config)
