#!/usr/bin/env python3
"""
Ask one question to the base model, prefixed with a MetaLIMEN intention.
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import pipeline

# ensure project root on PYTHONPATH
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.meta_limen.meta_limen import MetaLIMEN


def main():
    parser = argparse.ArgumentParser(
        description="Ask the base model a question under a MetaLIMEN intention"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/meta_limen_config.yaml",
        help="Path to meta_limen config YAML",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="models/base/qwen2.5-math-7b",
        help="HF model identifier or local path",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=128, help="Length of the answer"
    )
    args = parser.parse_args()

    # Load MetaLIMEN config and define learning intentions
    ml = MetaLIMEN(args.config)
    meta_intentions = ml.define_learning_intentions()
    # Use the first intention as prefix
    intent = meta_intentions[0]
    # Prompt user for a question
    user_prompt = input("Question> ")
    # Enrich prompt with intention description
    enriched_prompt = (
        f"Intention d'apprentissage: {intent['description']}\n"
        f"Question: {user_prompt}"
    )
    # Initialize text-generation pipeline
    pipe = pipeline(
        "text-generation",
        model=args.model_name_or_path,
        trust_remote_code=True,
        device_map="auto",
        dtype=torch.float16 if torch.cuda.is_available() else "auto",
    )
    # Generate and print output
    result = pipe(
        enriched_prompt, max_new_tokens=args.max_new_tokens, temperature=0.2
    )
    print(result[0]["generated_text"])


if __name__ == "__main__":
    main()
