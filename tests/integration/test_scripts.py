"""Run the scripts as a user does, from the command line and on CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def run(cwd, script, *args, stdin=None):
    """
    Run a script and return what it printed.

    Scripts run in a temporary directory: train_sft.py writes .blackboard.json
    in the current one, and the developer's must not be overwritten.
    """
    result = subprocess.run(
        [sys.executable, ROOT / "scripts" / f"{script}.py", *map(str, args)],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        # no GPU, whatever the machine
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.fixture(scope="module")
def sft_config(tmp_path_factory):
    """The real SFT config, shortened to one epoch on short texts."""
    default = ROOT / "configs" / "sft_config.yaml"
    config = yaml.safe_load(default.read_text(encoding="utf-8"))
    config.update(
        epochs=1,
        max_length=16,
        data_pattern=str(ROOT / "data" / "sft_examples" / "*.jsonl"),
    )
    path = tmp_path_factory.mktemp("sft") / "sft_config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_conceptual_data_pipeline(config_file, tmp_path):
    concepts = tmp_path / "corpus" / "concepts.jsonl"
    mapped = tmp_path / "mapped" / "intents.jsonl"
    demo = tmp_path / "demo" / "filtering.jsonl"

    run(
        tmp_path,
        "prepare_conceptual_data",
        "--config",
        config_file,
        "--output_dir",
        concepts.parent,
    )
    run(
        tmp_path,
        "map_domain_to_intention",
        "--config",
        config_file,
        "--output",
        mapped,
    )
    run(
        tmp_path,
        "semantic_filtering_demo",
        "--concepts",
        concepts,
        "--output",
        demo,
    )

    names = [json.loads(line)["domain"] for line in concepts.open()]
    assert len(names) == 6
    for line in mapped.open():
        vector = json.loads(line)["vector_normalized"]
        assert sum(x * x for x in vector) == pytest.approx(1, abs=1e-4)
    assert [json.loads(line)["domain"] for line in demo.open()] == names


def test_train_meta_limen(config_file, tmp_path):
    run(
        tmp_path,
        "train_meta_limen",
        "--config",
        config_file,
        "--output",
        tmp_path,
    )
    history = json.loads((tmp_path / "training_history.json").read_text())
    assert history["epoch"] == [1, 2, 3, 4, 5]
    assert (tmp_path / "meta_limen_core.pt").exists()


def test_prepare_data(tiny_model, tmp_path):
    output = tmp_path / "sft" / "prepared.jsonl"
    run(
        tmp_path,
        "prepare_data",
        "--raw_data_path",
        ROOT / "data" / "prompts.jsonl",
        "--output_path",
        output,
        "--model_name_or_path",
        tiny_model,
    )
    raw = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8")
    texts = [json.loads(line)["text"] for line in output.open()]
    assert len(texts) == len(raw.splitlines())
    assert all("<|im_start|>assistant" in text for text in texts)


def test_train_sft(tiny_model, sft_config, tmp_path):
    run(
        tmp_path,
        "train_sft",
        "--config",
        sft_config,
        "--model_name_or_path",
        tiny_model,
        "--output",
        tmp_path / "sft",
    )
    assert (tmp_path / "sft" / "model.safetensors").exists()
    blackboard = json.loads((tmp_path / ".blackboard.json").read_text())
    assert blackboard == {"model_sft": str(tmp_path / "sft")}


def test_train_intentional_sft(tiny_model, config_file, sft_config, tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    with open(ROOT / "data" / "prompts.jsonl", encoding="utf-8") as raw:
        prompts.write_text("".join(raw.readlines()[:2]), encoding="utf-8")
    run(
        tmp_path,
        "train_intentional_sft",
        "--config",
        config_file,
        "--sft_config",
        sft_config,
        "--prompts",
        prompts,
        "--model_name_or_path",
        tiny_model,
        "--output_dir",
        tmp_path / "sft",
        "--peft",
        "--lora_target_modules",
        "q_proj,v_proj",
    )
    assert (tmp_path / "sft" / "adapter_model.safetensors").exists()
    assert list((tmp_path / "sft" / "logs").glob("events.*"))


def test_infer_with_meta_limen(tiny_model, config_file, tmp_path):
    printed = run(
        tmp_path,
        "infer_with_meta_limen",
        "--config",
        config_file,
        "--model_name_or_path",
        tiny_model,
        "--max_new_tokens",
        2,
        stdin="What is a cell?\n",
    )
    assert "Question: What is a cell?" in printed


def test_four_domains_from_corpus_to_criteria(tmp_path):
    """The commands of docs/modules/00_meta_limen.md, one after the other."""
    config = ROOT / "configs" / "meta_limen_4_domains.yaml"
    corpus = ROOT / "data" / "conceptual_corpus"
    run(
        tmp_path,
        "train_meta_limen",
        "--config",
        config,
        "--conceptual_data",
        corpus,
        "--output",
        "models/meta_limen",
    )
    run(
        tmp_path,
        "prepare_conceptual_data",
        "--config",
        config,
        "--output_dir",
        "intentions",
    )
    printed = run(
        tmp_path,
        "evaluate_meta_limen",
        "--config",
        config,
        "--conceptual_data",
        corpus,
        "--seeds",
        1,
        "--output",
        "reports/criteria.json",
    )

    lines = (tmp_path / "intentions" / "concepts.jsonl").read_text()
    intentions = [json.loads(line) for line in lines.splitlines()]
    domains = ["physics", "biology", "economics", "psychology"]
    assert [i["domain"] for i in intentions] == domains
    for intention in intentions:
        assert len(intention["learning_objectives"]) >= 3
        priorities = intention["curriculum_priorities"].values()
        assert sum(priorities) == pytest.approx(1)

    report = json.loads((tmp_path / "reports" / "criteria.json").read_text())
    summary, saved = report["summary"], report["saved_space"]
    # The verdict must follow from the measures; it is not required to be
    # "met", see the measured values in the documentation.
    worst = min(report["runs"][0]["intentions"]["space"].values())
    assert summary["min_intention_distance"] == worst
    assert summary["criterion_met"] == (worst > 0.7)
    assert f"Criterion met on {int(worst > 0.7)}/1 seeds" in printed
    # What the space is for: domains farther apart than with words alone
    assert len(saved["space"]) == 6
    assert min(saved["space"].values()) > min(saved["words"].values())
    space, words = summary["space"], summary["words"]
    assert space["separated_pairs"]["mean"] > words["separated_pairs"]["mean"]
