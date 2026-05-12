"""
Build calibration dataset from C4/WikiText/ShareGPT for SmoothQuant.
"""
import json
import random
import os
from typing import List

import torch
from transformers import AutoTokenizer
from datasets import load_dataset


def build_c4_samples(tokenizer, num_samples: int = 512, seq_len: int = 2048) -> List[List[int]]:
    """Extract calibration samples from C4 dataset."""
    print(f"Loading C4 dataset, target: {num_samples} samples x {seq_len} tokens")
    dataset = load_dataset("allenai/c4", "en", split="train", streaming=True, trust_remote_code=True)

    samples = []
    for item in dataset:
        text = item["text"]
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) >= seq_len:
            samples.append(tokens[:seq_len])
            if len(samples) >= num_samples:
                break

    print(f"Collected {len(samples)} C4 samples")
    return samples


def build_sharegpt_samples(tokenizer, num_samples: int = 256, seq_len: int = 2048) -> List[List[int]]:
    """Extract calibration samples from ShareGPT conversations."""
    print(f"Loading ShareGPT dataset, target: {num_samples} samples x {seq_len} tokens")
    try:
        dataset = load_dataset("Aeala/ShareGPT_Vicuna_unfiltered", split="train", streaming=True)
    except Exception:
        print("ShareGPT not available, trying alternative...")
        try:
            dataset = load_dataset("anon8231489123/ShareGPT_Vicuna_unfiltered", split="train", streaming=True)
        except Exception:
            print("ShareGPT unavailable, skipping")
            return []

    samples = []
    for item in dataset:
        conversations = item.get("conversations", [])
        text = " ".join(
            turn.get("value", "") for turn in conversations
            if turn.get("from") in ("human", "gpt")
        )
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) >= seq_len:
            samples.append(tokens[:seq_len])
            if len(samples) >= num_samples:
                break

    print(f"Collected {len(samples)} ShareGPT samples")
    return samples


def build_wikitext_samples(tokenizer, num_samples: int = 128, seq_len: int = 2048) -> List[List[int]]:
    """Extract calibration samples from WikiText-2."""
    print(f"Loading WikiText-2, target: {num_samples} samples x {seq_len} tokens")
    try:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
    except Exception:
        print("WikiText unavailable, skipping")
        return []

    samples = []
    for item in dataset:
        text = item["text"]
        if not text or text.strip() == "":
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) >= seq_len:
            samples.append(tokens[:seq_len])
            if len(samples) >= num_samples:
                break

    print(f"Collected {len(samples)} WikiText samples")
    return samples


def main():
    model_dir = "/home/qwen_quant/project/models/qwen3.5-4b"
    output_path = "/home/qwen_quant/project/calibration/dataset/calibration_data.pt"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    seq_len = 2048
    num_c4 = 512
    num_sharegpt = 256
    num_wiki = 128

    all_samples = []

    c4_samples = build_c4_samples(tokenizer, num_c4, seq_len)
    all_samples.extend(c4_samples)

    sg_samples = build_sharegpt_samples(tokenizer, num_sharegpt, seq_len)
    all_samples.extend(sg_samples)

    wiki_samples = build_wikitext_samples(tokenizer, num_wiki, seq_len)
    all_samples.extend(wiki_samples)

    print(f"\nTotal calibration samples: {len(all_samples)}")

    # Save as tokenized tensors
    data = {
        "input_ids": [torch.tensor(s, dtype=torch.long) for s in all_samples],
        "num_samples": len(all_samples),
        "seq_len": seq_len,
    }
    torch.save(data, output_path)
    print(f"Saved calibration data to {output_path}")

    # Also save prompts.json for benchmark
    prompts = [
        "Once upon a time, in a land far away,",
        "The capital of France is",
        "Write a short story about a robot learning to paint.",
        "Explain the theory of relativity in simple terms.",
        "def fibonacci(n):",
        "# Python program to compute the sum of",
        "The key difference between DNA and RNA is",
        "In 2024, the global AI industry",
    ]
    prompts_path = "/home/qwen_quant/project/calibration/dataset/prompts.json"
    with open(prompts_path, "w") as f:
        json.dump({"prompts": prompts}, f, indent=2)
    print(f"Saved prompts to {prompts_path}")


if __name__ == "__main__":
    main()
