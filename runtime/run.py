#!/usr/bin/env python3
"""Python wrapper for C++ TRT runtime with HuggingFace tokenizer."""
import argparse, subprocess, sys, os
from transformers import AutoTokenizer

MODEL_PATH = "/home/qwen_quant/project/models/qwen3.5-0.8b"
ENGINE_DIR = "/home/qwen_quant/project/tensorrt/engines"
RUNTIME_BIN = os.path.join(os.path.dirname(__file__), "build", "qwen_runtime")

ENGINES = {
    "FP32": os.path.join(ENGINE_DIR, "qwen0.8b_fp32.plan"),
    "FP16": os.path.join(ENGINE_DIR, "qwen0.8b_fp16.plan"),
    "INT8": os.path.join(ENGINE_DIR, "qwen0.8b_int8.plan"),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mode", default="FP16", choices=["FP32","FP16","INT8"])
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    token_ids = tokenizer.encode(args.prompt)
    token_str = ",".join(str(t) for t in token_ids)

    engine_path = ENGINES.get(args.mode)
    if not os.path.exists(engine_path):
        print(f"Engine {engine_path} not found. Building via infer.py --mode {args.mode}...")
        subprocess.run([sys.executable,
            os.path.join(ENGINE_DIR, "../infer.py"),
            "--prompt", args.prompt, "--mode", args.mode])
        if not os.path.exists(engine_path):
            sys.exit(1)

    cmd = [RUNTIME_BIN, "--engine", engine_path, "--tokens", token_str,
           "--runs", str(args.runs), "--warmup", str(args.warmup), "--topk", str(args.topk)]
    print(f"Prompt: '{args.args.prompt}' -> {token_ids}")
    print(f"Mode: {args.mode}\n")
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
