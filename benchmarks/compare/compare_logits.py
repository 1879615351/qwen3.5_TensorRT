#!/usr/bin/env python3
"""
Compare logits between FP16 PyTorch and TensorRT INT8.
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


def load_logits():
    """Load reference and tensorrt logits."""
    ref_path = os.path.join(REF_DIR, "pytorch_logits.npy")
    trt_path = os.path.join(TRT_DIR, "trt_logits.npy")

    if not os.path.exists(ref_path):
        print(f"Reference logits not found: {ref_path}")
        print("Run quantization/reference.py first")
        return None, None

    ref_logits = np.load(ref_path)
    print(f"Loaded reference logits: {ref_logits.shape}")

    if os.path.exists(trt_path):
        trt_logits = np.load(trt_path)
        print(f"Loaded TensorRT logits: {trt_logits.shape}")
    else:
        print(f"TensorRT logits not found: {trt_path}")
        print("Run TensorRT inference first")
        trt_logits = None

    return ref_logits, trt_logits


def compute_metrics(ref: np.ndarray, trt: np.ndarray) -> dict:
    """Compute accuracy metrics between reference and quantized logits."""
    # Ensure same shape
    min_seq = min(ref.shape[1], trt.shape[1]) if ref.ndim > 1 else min(ref.shape[0], trt.shape[0])
    if ref.ndim > 1:
        ref = ref[:, :min_seq, :]
        trt = trt[:, :min_seq, :]
    else:
        ref = ref[:min_seq]
        trt = trt[:min_seq]

    # Convert to float32 for stable computation
    ref_f32 = ref.astype(np.float32)
    trt_f32 = trt.astype(np.float32)

    diff = np.abs(ref_f32 - trt_f32)

    metrics = {
        "MAE": float(np.mean(diff)),
        "MSE": float(np.mean(diff ** 2)),
        "RMSE": float(np.sqrt(np.mean(diff ** 2))),
        "MaxError": float(np.max(diff)),
        "MedianError": float(np.median(diff)),
        "P95Error": float(np.percentile(diff, 95)),
        "P99Error": float(np.percentile(diff, 99)),
    }

    # Cosine similarity
    ref_flat = ref_f32.reshape(-1)
    trt_flat = trt_f32.reshape(-1)
    cos_sim = np.dot(ref_flat, trt_flat) / (
        np.linalg.norm(ref_flat) * np.linalg.norm(trt_flat) + 1e-8
    )
    metrics["CosineSimilarity"] = float(cos_sim)

    # Signal-to-Noise ratio
    signal_power = np.mean(ref_f32 ** 2)
    noise_power = np.mean(diff ** 2)
    metrics["SNR_dB"] = float(10 * np.log10(signal_power / noise_power + 1e-10))

    # Per-sequence metrics
    if ref.ndim > 1:
        per_seq = {}
        for s in range(min_seq):
            r = ref_f32[:, s, :].reshape(-1)
            t = trt_f32[:, s, :].reshape(-1)
            per_seq[f"seq_{s}_mae"] = float(np.mean(np.abs(r - t)))
        # Average per-sequence MAE
        metrics["AvgSeqMAE"] = float(np.mean([v for v in per_seq.values()]))

    return metrics


def compare_logits_cli():
    """CLI entry point for logits comparison."""
    print("=" * 60)
    print("Logits Comparison: FP16 PyTorch vs TensorRT INT8")
    print("=" * 60)

    ref, trt = load_logits()

    if ref is not None:
        print(f"\nReference logits stats:")
        print(f"  Shape: {ref.shape}")
        print(f"  Range: [{ref.min():.4f}, {ref.max():.4f}]")
        print(f"  Mean: {ref.mean():.4f}, Std: {ref.std():.4f}")

    if trt is not None:
        print(f"\nTensorRT logits stats:")
        print(f"  Shape: {trt.shape}")
        print(f"  Range: [{trt.min():.4f}, {trt.max():.4f}]")
        print(f"  Mean: {trt.mean():.4f}, Std: {trt.std():.4f}")

    if ref is not None and trt is not None:
        metrics = compute_metrics(ref, trt)

        print(f"\n=== Accuracy Metrics ===")
        print(f"  MAE:              {metrics['MAE']:.6f}")
        print(f"  MSE:              {metrics['MSE']:.6f}")
        print(f"  RMSE:             {metrics['RMSE']:.6f}")
        print(f"  Max Error:        {metrics['MaxError']:.6f}")
        print(f"  P95 Error:        {metrics['P95Error']:.6f}")
        print(f"  P99 Error:        {metrics['P99Error']:.6f}")
        print(f"  Cosine Similarity: {metrics['CosineSimilarity']:.6f}")
        print(f"  SNR:              {metrics['SNR_dB']:.1f} dB")

        if 'AvgSeqMAE' in metrics:
            print(f"  Avg Seq MAE:      {metrics['AvgSeqMAE']:.6f}")

        # Save
        report_path = os.path.join(OUTPUT_DIR, "accuracy_report.md")
        with open(report_path, "w") as f:
            f.write("# Accuracy Report\n\n")
            f.write("## Logits Error\n\n")
            f.write(f"- MAE: {metrics['MAE']:.6f}\n")
            f.write(f"- MSE: {metrics['MSE']:.6f}\n")
            f.write(f"- RMSE: {metrics['RMSE']:.6f}\n")
            f.write(f"- Max Error: {metrics['MaxError']:.6f}\n")
            f.write(f"- P95 Error: {metrics['P95Error']:.6f}\n")
            f.write(f"- P99 Error: {metrics['P99Error']:.6f}\n")
            f.write(f"- Cosine Similarity: {metrics['CosineSimilarity']:.6f}\n")
            f.write(f"- SNR: {metrics['SNR_dB']:.1f} dB\n\n")

            # Interpret results
            if metrics['CosineSimilarity'] > 0.99:
                f.write("**Accuracy: EXCELLENT** (Cosine Similarity > 0.99)\n")
            elif metrics['CosineSimilarity'] > 0.95:
                f.write("**Accuracy: GOOD** (Cosine Similarity > 0.95)\n")
            else:
                f.write("**Accuracy: NEEDS IMPROVEMENT** (Cosine Similarity < 0.95)\n")

        print(f"\nAccuracy report saved to {report_path}")

        # Save metrics JSON
        with open(os.path.join(OUTPUT_DIR, "accuracy_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        return metrics

    return None


if __name__ == "__main__":
    compare_logits_cli()
