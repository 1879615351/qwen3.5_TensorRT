#!/usr/bin/env python3
"""
Compare text generation quality using BLEU, ROUGE, and token overlap metrics.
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


def compute_text_similarity(ref_text: str, gen_text: str) -> dict:
    """Compute text similarity metrics."""
    metrics = {}

    # Token-level overlap
    ref_tokens = ref_text.lower().split()
    gen_tokens = gen_text.lower().split()

    if ref_tokens and gen_tokens:
        overlap = set(ref_tokens) & set(gen_tokens)
        metrics["token_overlap_rate"] = len(overlap) / len(set(ref_tokens)) if ref_tokens else 0
        metrics["token_precision"] = len(overlap) / len(set(gen_tokens)) if gen_tokens else 0
    else:
        metrics["token_overlap_rate"] = 0
        metrics["token_precision"] = 0

    # Character-level similarity
    if ref_text and gen_text:
        min_len = min(len(ref_text), len(gen_text))
        char_matches = sum(1 for i in range(min_len) if ref_text[i] == gen_text[i])
        metrics["char_match_rate"] = char_matches / min_len if min_len > 0 else 0
    else:
        metrics["char_match_rate"] = 0

    # BLEU score (simplified)
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        smoother = SmoothingFunction()
        metrics["BLEU"] = sentence_bleu(
            [ref_tokens], gen_tokens,
            smoothing_function=smoother.method1,
            weights=(0.25, 0.25, 0.25, 0.25),
        )
    except ImportError:
        # Simple BLEU approximation
        if ref_tokens and gen_tokens:
            matches = sum(1 for t in gen_tokens if t in ref_tokens)
            metrics["BLEU"] = matches / len(gen_tokens) if gen_tokens else 0
        else:
            metrics["BLEU"] = 0

    # ROUGE-L approximation
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        scores = scorer.score(ref_text, gen_text)
        metrics["ROUGE-L"] = scores['rougeL'].fmeasure
    except ImportError:
        # Simple longest common subsequence ratio
        metrics["ROUGE-L"] = _lcs_ratio(ref_text, gen_text)

    return metrics


def _lcs_ratio(a: str, b: str) -> float:
    """Approximate ROUGE-L using longest common substring ratio."""
    if not a or not b:
        return 0.0

    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(min(m, 500) + 1)]

    max_len = 0
    for i in range(1, min(m, 500) + 1):
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
                max_len = max(max_len, dp[i][j])

    return max_len / len(a) if a else 0


def load_outputs():
    """Load reference and tensorrt text outputs."""
    ref_path = os.path.join(REF_DIR, "pytorch_outputs.txt")
    trt_path = os.path.join(TRT_DIR, "trt_outputs.txt")

    ref_outputs = {}
    trt_outputs = {}

    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            content = f.read()
            # Parse sections
            sections = content.split("=== Prompt: ")
            for sec in sections[1:]:
                lines = sec.strip().split("\n")
                if lines:
                    prompt_key = lines[0].split(" ===")[0].strip()[:60]
                    output_started = False
                    output_lines = []
                    for line in lines:
                        if line.startswith("Output:"):
                            output_started = True
                            output_lines.append(line[7:].strip())
                        elif output_started:
                            output_lines.append(line.strip())
                    ref_outputs[prompt_key] = " ".join(output_lines)

    if os.path.exists(trt_path):
        with open(trt_path, "r", encoding="utf-8") as f:
            content = f.read()
            sections = content.split("=== Prompt: ")
            for sec in sections[1:]:
                lines = sec.strip().split("\n")
                if lines:
                    prompt_key = lines[0].split(" ===")[0].strip()[:60]
                    output_started = False
                    output_lines = []
                    for line in lines:
                        if line.startswith("Output:"):
                            output_started = True
                            output_lines.append(line[7:].strip())
                        elif output_started:
                            output_lines.append(line.strip())
                    trt_outputs[prompt_key] = " ".join(output_lines)

    return ref_outputs, trt_outputs


def main():
    print("=" * 60)
    print("Text Similarity Comparison")
    print("=" * 60)

    ref_outputs, trt_outputs = load_outputs()

    if not ref_outputs:
        print("No reference outputs found")
        return
    if not trt_outputs:
        print("No TensorRT outputs found")
        return

    all_metrics = []
    for prompt_key in ref_outputs:
        if prompt_key in trt_outputs:
            ref = ref_outputs[prompt_key]
            trt = trt_outputs[prompt_key]

            metrics = compute_text_similarity(ref, trt)
            metrics["prompt"] = prompt_key
            all_metrics.append(metrics)

            print(f"\n  [{prompt_key[:50]}...]")
            print(f"    BLEU: {metrics['BLEU']:.4f}")
            print(f"    ROUGE-L: {metrics['ROUGE-L']:.4f}")
            print(f"    Token Overlap: {metrics['token_overlap_rate']:.4f}")
            print(f"    Char Match: {metrics['char_match_rate']:.4f}")

    if not all_metrics:
        print("No matching prompts to compare")
        return

    # Aggregate
    avg_bleu = np.mean([m["BLEU"] for m in all_metrics])
    avg_rouge = np.mean([m["ROUGE-L"] for m in all_metrics])
    avg_overlap = np.mean([m["token_overlap_rate"] for m in all_metrics])
    avg_char = np.mean([m["char_match_rate"] for m in all_metrics])

    print(f"\n=== Summary ===")
    print(f"  Avg BLEU:         {avg_bleu:.4f}")
    print(f"  Avg ROUGE-L:      {avg_rouge:.4f}")
    print(f"  Avg Token Overlap: {avg_overlap:.4f}")
    print(f"  Avg Char Match:   {avg_char:.4f}")

    # Append to accuracy report
    report_path = os.path.join(OUTPUT_DIR, "accuracy_report.md")
    with open(report_path, "a") as f:
        f.write(f"\n## Text Similarity\n\n")
        f.write(f"- BLEU: {avg_bleu:.4f}\n")
        f.write(f"- ROUGE-L: {avg_rouge:.4f}\n")
        f.write(f"- Token Overlap Rate: {avg_overlap:.4f}\n")
        f.write(f"- Char Match Rate: {avg_char:.4f}\n")

    print(f"\nAppended to {report_path}")


if __name__ == "__main__":
    main()
