#!/usr/bin/env python3
"""
Compare token-level outputs between FP16 PyTorch and TensorRT INT8.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, "/home/qwen_quant/project")

REF_DIR = "/home/qwen_quant/project/benchmarks/reference"
TRT_DIR = "/home/qwen_quant/project/benchmarks/tensorrt"
OUTPUT_DIR = "/home/qwen_quant/project/benchmarks/reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_tokens():
    """Load reference and tensorrt token outputs."""
    ref_path = os.path.join(REF_DIR, "pytorch_tokens.json")
    trt_path = os.path.join(TRT_DIR, "trt_tokens.json")

    ref_tokens = None
    trt_tokens = None

    if os.path.exists(ref_path):
        with open(ref_path) as f:
            ref_tokens = json.load(f)
        print(f"Loaded reference tokens: {len(ref_tokens)} prompts")
    else:
        print(f"Reference tokens not found: {ref_path}")

    if os.path.exists(trt_path):
        with open(trt_path) as f:
            trt_tokens = json.load(f)
        print(f"Loaded TensorRT tokens: {len(trt_tokens)} prompts")
    else:
        print(f"TensorRT tokens not found: {trt_path}")

    return ref_tokens, trt_tokens


def compare_token_sequences(ref: list, trt: list) -> dict:
    """Compare generated token sequences."""
    results = []

    for i, (r, t) in enumerate(zip(ref, trt)):
        r_tokens = r.get("new_tokens", r.get("tokens", []))
        t_tokens = t.get("new_tokens", t.get("tokens", []))

        min_len = min(len(r_tokens), len(t_tokens))
        if min_len == 0:
            continue

        matches = sum(1 for j in range(min_len) if r_tokens[j] == t_tokens[j])
        accuracy = matches / min_len * 100 if min_len > 0 else 0

        # Exact match
        exact = r_tokens[:min_len] == t_tokens[:min_len]

        results.append({
            "prompt": r.get("prompt", f"prompt_{i}"),
            "ref_len": len(r_tokens),
            "trt_len": len(t_tokens),
            "match_count": matches,
            "total": min_len,
            "accuracy_pct": accuracy,
            "exact_match": exact,
        })

    if not results:
        return {"error": "No sequences to compare"}

    avg_accuracy = np.mean([r["accuracy_pct"] for r in results])
    exact_rate = np.mean([r["exact_match"] for r in results])

    return {
        "num_sequences": len(results),
        "avg_top1_accuracy_pct": avg_accuracy,
        "exact_match_rate_pct": exact_rate * 100,
        "per_sequence": results,
    }


def main():
    print("=" * 60)
    print("Token Comparison: FP16 PyTorch vs TensorRT INT8")
    print("=" * 60)

    ref, trt = load_tokens()

    if ref is None or trt is None:
        print("\nCannot compare: missing token data")
        print("Run reference.py and TensorRT inference first")
        return

    metrics = compare_token_sequences(ref, trt)

    print(f"\n=== Token Accuracy ===")
    if "error" in metrics:
        print(f"  Error: {metrics['error']}")
        return

    print(f"  Sequences compared: {metrics['num_sequences']}")
    print(f"  Avg Top-1 Accuracy: {metrics['avg_top1_accuracy_pct']:.2f}%")
    print(f"  Exact Match Rate:   {metrics['exact_match_rate_pct']:.2f}%")

    for r in metrics["per_sequence"]:
        print(f"  [{r['prompt'][:40]}] match={r['accuracy_pct']:.1f}%"
              f" ({r['match_count']}/{r['total']}) {'✓' if r['exact_match'] else '✗'}")

    # Append to accuracy report
    report_path = os.path.join(OUTPUT_DIR, "accuracy_report.md")
    with open(report_path, "a") as f:
        f.write(f"\n## Token Accuracy\n\n")
        f.write(f"- Sequences: {metrics['num_sequences']}\n")
        f.write(f"- Top-1 Token Accuracy: {metrics['avg_top1_accuracy_pct']:.2f}%\n")
        f.write(f"- Exact Match Rate: {metrics['exact_match_rate_pct']:.2f}%\n")

    print(f"\nAppended to {report_path}")


if __name__ == "__main__":
    main()
