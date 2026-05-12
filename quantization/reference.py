"""
FP16 PyTorch Reference Inference.
Generates ground-truth logits and tokens for accuracy comparison.
"""
import os
import json
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-4b"
OUTPUT_DIR = "/home/qwen_quant/project/benchmarks/reference"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_model():
    """Load Qwen3.5-4B in FP16."""
    print(f"Loading model from {MODEL_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    print(f"Device: {model.device}")
    return model, tokenizer


def run_inference(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> dict:
    """Run FP16 inference and collect all outputs."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    input_len = input_ids.shape[1]

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            return_dict_in_generate=True,
            output_scores=True,
            output_logits=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - t0

    # Get generated tokens
    generated_ids = outputs.sequences[0]
    generated_tokens = generated_ids.tolist()
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    new_tokens = generated_ids[input_len:]
    num_new = len(new_tokens)

    # Get logits for each generation step
    logits_list = []
    if hasattr(outputs, 'logits') and outputs.logits:
        for logit_tensor in outputs.logits:
            logits_list.append(logit_tensor[0].detach().cpu().numpy())
    logits_array = np.array(logits_list) if logits_list else np.array([])

    result = {
        "prompt": prompt,
        "input_len": input_len,
        "num_new_tokens": num_new,
        "generated_text": generated_text,
        "tokens": generated_tokens,
        "new_tokens": new_tokens if isinstance(new_tokens, list) else new_tokens.tolist(),
        "elapsed_s": elapsed,
        "tps": num_new / elapsed if elapsed > 0 else 0,
        "input_ids": input_ids[0].tolist(),
    }
    return result, logits_array


def run_multiple_prompts(model, tokenizer, prompts: list, max_new_tokens: int = 128) -> list:
    """Run inference on multiple prompts and collect results."""
    results = []
    all_logits = []

    for i, prompt in enumerate(prompts):
        print(f"\n[{i+1}/{len(prompts)}] Prompt: {prompt[:60]}...")
        result, logits = run_inference(model, tokenizer, prompt, max_new_tokens)
        results.append(result)
        all_logits.append(logits)
        print(f"  Generated {result['num_new_tokens']} tokens in {result['elapsed_s']:.2f}s ({result['tps']:.1f} t/s)")

    return results, all_logits


def main():
    model, tokenizer = load_model()

    # Test prompts (short, medium, long)
    prompts = [
        "Once upon a time, in a land far away,",
        "The capital of France is",
        "Write a short story about a robot learning to paint.",
        "Explain the theory of relativity in simple terms.",
        "def fibonacci(n):",
        "The key difference between DNA and RNA is",
        "In 2024, the global AI industry",
        "Quantum computing works by",
    ]

    print("\n=== Running FP16 Reference Inference ===")
    results, all_logits = run_multiple_prompts(model, tokenizer, prompts, max_new_tokens=128)

    # Save results
    outputs_path = os.path.join(OUTPUT_DIR, "pytorch_outputs.txt")
    with open(outputs_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(f"=== Prompt: {r['prompt']} ===\n")
            f.write(f"Input length: {r['input_len']} tokens\n")
            f.write(f"New tokens: {r['num_new_tokens']}\n")
            f.write(f"Time: {r['elapsed_s']:.3f}s, TPS: {r['tps']:.1f}\n")
            f.write(f"Output:\n{r['generated_text']}\n\n")

    # Save tokens
    tokens_path = os.path.join(OUTPUT_DIR, "pytorch_tokens.json")
    with open(tokens_path, "w") as f:
        json.dump([{
            "prompt": r["prompt"],
            "input_ids": r["input_ids"],
            "tokens": r["tokens"],
            "new_tokens": r["new_tokens"],
        } for r in results], f, indent=2)

    # Save logits for the first prompt (main accuracy reference)
    if all_logits and len(all_logits[0]) > 0:
        logits_path = os.path.join(OUTPUT_DIR, "pytorch_logits.npy")
        np.save(logits_path, all_logits[0])
        print(f"\nSaved reference logits: {all_logits[0].shape} -> {logits_path}")

    print(f"\nSaved outputs to: {outputs_path}")
    print(f"Saved tokens to: {tokens_path}")

    # Print summary
    print("\n=== FP16 Reference Summary ===")
    for r in results:
        print(f"  {r['prompt'][:50]}... | {r['num_new_tokens']} tokens | {r['elapsed_s']:.2f}s | {r['tps']:.1f} t/s")

    return results, all_logits


if __name__ == "__main__":
    main()
