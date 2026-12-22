from pathlib import Path

import pytest
import yaml
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    """
    Save a one-layer Qwen2 model with random weights, and its tokenizer.

    The configs point at models/base/qwen2.5-math-7b, 15 GB that git ignores.
    This model has the same architecture and the real Qwen tokenizer (versioned
    in output/), so the loading code runs for real. Its answers mean nothing.
    """
    path = tmp_path_factory.mktemp("tiny-qwen2")
    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT / "output" / "intentional_sft")
    )
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def config_file(tiny_model, tmp_path_factory):
    """
    Return the real default YAML config, with the tiny model as embedder.
    """
    # Use the project's default config with real domains
    default = ROOT / "configs" / "meta_limen_config.yaml"
    config = yaml.safe_load(default.read_text(encoding="utf-8"))
    config["pretrained_embeddings"] = tiny_model
    path = tmp_path_factory.mktemp("config") / "meta_limen_config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)
