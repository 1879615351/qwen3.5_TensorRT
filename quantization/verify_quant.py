"""
Verify quantized model accuracy against FP16 reference.
Checks: Perplexity on calibration data, max error between outputs.
"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, "/home/qwen_quant/project")

from transformers import AutoModelForCausalLM
from quant_config import QuantConfig


MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-4b"
W8A8_DIR = "/home/qwen_quant/project/models/qwen3.5-4b-w8a8"


def compute_perplexity(model, input_ids: torch.Tensor) -> float:
    """Compute perplexity on a single sequence."""
    with torch.no_grad():
        outputs = model(input_ids=input_ids)
        logits = outputs.logits  # [1, seq, vocab]

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        loss_fn = torch.nn.CrossEntropyLoss()
        loss = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        return torch.exp(loss).item()


def compare_outputs(fp16_model, int8_model, input_ids: torch.Tensor) -> dict:
    """Compare logits between FP16 and INT8 models."""
    with torch.no_grad():
        fp16_out = fp16_model(input_ids=input_ids)
        int8_out = int8_model(input_ids=input_ids)

    fp16_logits = fp16_out.logits.float().cpu().numpy()
    int8_logits = int8_out.logits.float().cpu().numpy()

    diff = np.abs(fp16_logits - int8_logits)
    mae = np.mean(diff)
    mse = np.mean(diff ** 2)
    max_err = np.max(diff)

    # Cosine similarity
    fp16_flat = fp16_logits.reshape(-1)
    int8_flat = int8_logits.reshape(-1)
    cos_sim = np.dot(fp16_flat, int8_flat) / (
        np.linalg.norm(fp16_flat) * np.linalg.norm(int8_flat) + 1e-8
    )

    # Top-1 token match
    fp16_top1 = np.argmax(fp16_logits, axis=-1)
    int8_top1 = np.argmax(int8_logits, axis=-1)
    top1_match = np.mean(fp16_top1 == int8_top1)

    return {
        "MAE": mae,
        "MSE": mse,
        "MaxError": max_err,
        "CosineSimilarity": cos_sim,
        "Top1Match": top1_match,
    }


def main():
    print("=== Quantization Verification ===")

    # Load models
    print(f"Loading FP16 model from {MODEL_DIR}...")
    fp16_model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    fp16_model.eval()

    if not os.path.exists(W8A8_DIR):
        print(f"W8A8 model not found at {W8A8_DIR}")
        print("Run smoothquant.py first")
        return

    print(f"Loading W8A8 model from {W8A8_DIR}...")
    int8_model = AutoModelForCausalLM.from_pretrained(
        W8A8_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    int8_model.eval()

    # Test inputs
    test_inputs = [
        torch.randint(100, 50000, (1, 128), dtype=torch.long).to("cuda"),
        torch.randint(100, 50000, (1, 512), dtype=torch.long).to("cuda"),
    ]

    for i, inp in enumerate(test_inputs):
        print(f"\n--- Test {i+1}: shape={inp.shape} ---")

        # Perplexity
        fp16_ppl = compute_perplexity(fp16_model, inp)
        int8_ppl = compute_perplexity(int8_model, inp)
        print(f"  FP16 PPL: {fp16_ppl:.4f}")
        print(f"  W8A8 PPL: {int8_ppl:.4f}")
        print(f"  PPL diff: {abs(fp16_ppl - int8_ppl):.4f}")

        # Output comparison
        metrics = compare_outputs(fp16_model, int8_model, inp)
        print(f"  MAE:            {metrics['MAE']:.6f}")
        print(f"  MSE:            {metrics['MSE']:.6f}")
        print(f"  Max Error:      {metrics['MaxError']:.6f}")
        print(f"  Cos Similarity: {metrics['CosineSimilarity']:.6f}")
        print(f"  Top1 Match:     {metrics['Top1Match']:.4%}")

    print("\n=== Verification complete ===")


if __name__ == "__main__":
    main()
