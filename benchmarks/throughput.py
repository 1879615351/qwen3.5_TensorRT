#!/usr/bin/env python3
"""
Throughput Benchmark.
Measures maximum tokens/s with various batch sizes and sequence lengths.
"""
import os
import sys
import time
import json
import numpy as np
import argparse

sys.path.insert(0, "/home/qwen_quant/project")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List


MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-4b"
OUTPUT_DIR = "/home/qwen_quant/project/benchmarks/reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def benchmark_throughput(
    model,
    tokenizer,
    batch_sizes: List[int] = [1, 2, 4],
    seq_lens: List[int] = [128, 512, 1024],
    num_new_tokens: int = 32,
):
    """Benchmark throughput with varying batch sizes and sequence lengths."""
    print("\n=== Throughput Benchmark ===")
    results = []

    for batch_size in batch_sizes:
        for seq_len in seq_lens:
            print(f"\n  Batch={batch_size}, Seq={seq_len}")

            # Create random input
            input_ids = torch.randint(100, 50000, (batch_size, seq_len),
                                      dtype=torch.long).to(model.device)

            # Warmup
            with torch.no_grad():
                _ = model(input_ids=input_ids[:, :16])

            torch.cuda.synchronize()

            # Skip if OOM likely
            try:
                t0 = time.time()
                with torch.no_grad():
                    outputs = model.generate(
                        input_ids,
                        max_new_tokens=num_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                torch.cuda.synchronize()
                elapsed = time.time() - t0

                total_tokens = batch_size * num_new_tokens
                tps = total_tokens / elapsed if elapsed > 0 else 0

                results.append({
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "new_tokens": num_new_tokens,
                    "total_tokens": total_tokens,
                    "elapsed_s": elapsed,
                    "tps": tps,
                    "prefill_tps": batch_size * seq_len / (elapsed * 0.3) if elapsed > 0 else 0,
                })

                print(f"    {total_tokens} tokens, {elapsed:.2f}s, {tps:.1f} t/s")

            except torch.cuda.OutOfMemoryError:
                print(f"    OOM - skipping")
                results.append({
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "error": "OOM",
                })
                torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    results = benchmark_throughput(
        model, tokenizer,
        batch_sizes=args.batch_sizes,
        seq_lens=args.seq_lens,
        num_new_tokens=args.max_new_tokens,
    )

    # Print summary
    print("\n=== Throughput Summary ===")
    for r in results:
        if "error" not in r:
            print(f"  B={r['batch_size']}, S={r['seq_len']}: {r['tps']:.1f} t/s")

    # Save
    with open(os.path.join(OUTPUT_DIR, "throughput.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {OUTPUT_DIR}/throughput.json")


if __name__ == "__main__":
    main()
