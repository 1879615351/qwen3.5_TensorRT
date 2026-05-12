#!/usr/bin/env python3
"""
Prefill / Decode Latency Benchmark.
Separately measures prefill and per-token decode latency.
"""
import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, "/home/qwen_quant/project")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict


MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-4b"
OUTPUT_DIR = "/home/qwen_quant/project/benchmarks/reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def measure_prefill_latency(
    model,
    tokenizer,
    prompts: List[str],
) -> Dict:
    """Measure time to process prompt (prefill)."""
    print("\n=== Prefill Latency ===")
    results = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]

        # Warmup
        with torch.no_grad():
            _ = model(**inputs)

        torch.cuda.synchronize()

        # Measure
        t0 = time.time()
        with torch.no_grad():
            outputs = model(**inputs)
        torch.cuda.synchronize()
        elapsed = time.time() - t0

        prefill_tps = input_len / elapsed if elapsed > 0 else 0
        results.append({
            "prompt": prompt[:50],
            "input_len": input_len,
            "prefill_ms": elapsed * 1000,
            "prefill_tps": prefill_tps,
        })
        print(f"  {input_len} tokens: {elapsed*1000:.1f} ms ({prefill_tps:.0f} t/s)")

    avg_ms = np.mean([r["prefill_ms"] for r in results])
    print(f"  Average prefill: {avg_ms:.1f} ms")
    return {"results": results, "avg_prefill_ms": avg_ms}


def measure_decode_latency(
    model,
    tokenizer,
    num_tokens: int = 50,
    context_len: int = 128,
) -> Dict:
    """Measure per-token decode latency."""
    print("\n=== Decode Latency ===")

    # Create dummy context
    dummy_ids = torch.randint(100, 50000, (1, context_len), dtype=torch.long).to(model.device)

    per_token_times = []

    # Warmup
    with torch.no_grad():
        past_key_values = None
        outputs = model(input_ids=dummy_ids, use_cache=True)
        past_key_values = outputs.past_key_values
        last_token = outputs.logits[:, -1:].argmax(dim=-1)

    # Measure per-token decode
    for i in range(num_tokens):
        torch.cuda.synchronize()
        t0 = time.time()

        with torch.no_grad():
            outputs = model(
                input_ids=last_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            last_token = outputs.logits[:, -1:].argmax(dim=-1)

        torch.cuda.synchronize()
        elapsed = time.time() - t0

        per_token_times.append(elapsed * 1000)  # ms

    avg_ms = np.mean(per_token_times)
    p50_ms = np.percentile(per_token_times, 50)
    p95_ms = np.percentile(per_token_times, 95)
    tps = 1000 / avg_ms if avg_ms > 0 else 0

    print(f"  Tokens measured: {num_tokens}")
    print(f"  Avg: {avg_ms:.2f} ms/token ({tps:.1f} t/s)")
    print(f"  P50: {p50_ms:.2f} ms, P95: {p95_ms:.2f} ms")

    return {
        "num_tokens": num_tokens,
        "context_len": context_len,
        "avg_ms_per_token": avg_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "tps": tps,
        "per_token_ms": per_token_times[:10],
    }


def main():
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Prefill test
    prompts = [
        "Once upon a time,",
        "The capital of France is Paris. France is a country located in",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
    ]
    prefill_results = measure_prefill_latency(model, tokenizer, prompts)

    # Decode test
    decode_results = measure_decode_latency(model, tokenizer, num_tokens=50, context_len=128)

    # Save
    report = {
        "prefill": prefill_results,
        "decode": decode_results,
    }
    with open(os.path.join(OUTPUT_DIR, "latency_breakdown.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nLatency results saved to {OUTPUT_DIR}/latency_breakdown.json")


if __name__ == "__main__":
    main()
