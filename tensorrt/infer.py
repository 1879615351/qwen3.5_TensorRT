#!/usr/bin/env python3
"""
TensorRT Inference Script for Qwen3.5-0.8B.

Usage:
    python3 infer.py --prompt "what model you are" --mode FP16
    python3 infer.py --prompt "Hello, how are you?" --mode INT8
    python3 infer.py --prompt "what model you are" --mode FP32

If no engine exists for the given mode, it will be built and cached.
"""

import argparse, os, sys, time, ctypes, gc
import numpy as np
import torch
import cupy as cp
import tensorrt as trt
from transformers import AutoTokenizer

# ── Configuration ───────────────────────────────────────────────────
MODEL_PATH = "/home/qwen_quant/project/models/qwen3.5-0.8b"
WEIGHT_DIR = "/home/qwen_quant/project/tensorrt/weights"
PLUGIN_DIR = "/home/qwen_quant/project/tensorrt/plugins"
ENGINE_DIR = "/home/qwen_quant/project/tensorrt/engines"

PLUGINS = [
    f"{PLUGIN_DIR}/causal_conv1d/libcausal_conv1d_plugin.so",
    f"{PLUGIN_DIR}/gated_delta_rule/libgated_delta_rule_plugin.so",
    f"{PLUGIN_DIR}/attention/libattention_plugin.so",
]


def load_plugins():
    """Load all TensorRT custom plugins."""
    for so in PLUGINS:
        if os.path.exists(so):
            ctypes.CDLL(so)
        else:
            print(f"WARNING: Plugin not found: {so}")


def get_engine_path(mode: str) -> str:
    """Get the cached engine path for a given mode."""
    os.makedirs(ENGINE_DIR, exist_ok=True)
    return os.path.join(ENGINE_DIR, f"qwen0.8b_{mode.lower()}.plan")


def build_engine(mode: str) -> trt.ICudaEngine:
    """Build TensorRT engine for the given mode."""
    import build_engine

    print(f"Building {mode} engine (this may take 30-120s)...")
    t0 = time.time()

    # Load model config and weights
    model = torch.zeros(1)  # placeholder, build_engine loads weights directly
    cfg = build_engine.get_model_config()
    hidden, vocab = cfg["hidden_size"], cfg["vocab_size"]

    embed_data = np.load(os.path.join(WEIGHT_DIR, "embed.npz"))
    embed_w = embed_data["weight"]
    final_norm_data = np.load(os.path.join(WEIGHT_DIR, "final_norm.npz"))

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )

    input_ids = network.add_input("input_ids", trt.DataType.INT32, [-1, -1])
    embed_const = network.add_constant(
        trt.Dims2(vocab, hidden), trt.Weights(embed_w)
    )
    embed = network.add_gather_v2(
        embed_const.get_output(0), input_ids, trt.GatherMode.DEFAULT
    )
    x = embed.get_output(0)

    for layer_idx in range(cfg["num_layers"]):
        lt = cfg["layer_types"][layer_idx]
        weights = build_engine.load_layer_weights(layer_idx)
        if lt == "full_attention":
            x = build_engine._build_transformer_layer(
                network, x, layer_idx, cfg, weights
            )
        else:
            x = build_engine._build_deltanet_layer(
                network, x, layer_idx, cfg, weights
            )

    x = build_engine._rmsnorm(
        network, x, final_norm_data["weight"], cfg["rms_norm_eps"], "final_norm"
    )
    lm_shuffle = network.add_shuffle(x)
    lm_shuffle.reshape_dims = trt.Dims([-1, hidden])
    lm_head = build_engine._fc(
        network, lm_shuffle.get_output(0), embed_w, "lm_head"
    )
    out_shuffle = network.add_shuffle(lm_head)
    out_shuffle.reshape_dims = trt.Dims([1, -1, vocab])
    network.mark_output(out_shuffle.get_output(0))

    builder_config = builder.create_builder_config()
    builder_config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, 4 * 1024 * 1024 * 1024
    )

    if mode.upper() == "FP16":
        builder_config.set_flag(trt.BuilderFlag.FP16)
    elif mode.upper() == "INT8":
        builder_config.set_flag(trt.BuilderFlag.INT8)
        builder_config.set_flag(trt.BuilderFlag.FP16)
        calibrator = _create_calibrator()
        builder_config.int8_calibrator = calibrator

    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1, 1), (1, 4), (1, 64))
    builder_config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, builder_config)
    if serialized is None:
        raise RuntimeError(f"Engine build failed for mode {mode}")

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(serialized)

    # Cache to disk
    engine_path = get_engine_path(mode)
    with open(engine_path, "wb") as f:
        f.write(bytes(serialized))

    print(f"  Built in {time.time() - t0:.1f}s, saved to {engine_path}")
    print(f"  Size: {os.path.getsize(engine_path) / 1024**2:.1f} MB")
    return engine


def _create_calibrator():
    """Create INT8 entropy calibrator using C4 calibration data."""
    calib_path = "/home/qwen_quant/project/tensorrt/calibration_data/c4_calib.npy"

    class C4Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            trt.IInt8EntropyCalibrator2.__init__(self)
            self.current_idx = 0
            self._device_ptr = None

            if os.path.exists(calib_path):
                full_data = np.load(calib_path)
                # Take windows of 64 tokens from each sample for calibration
                self.batches = []
                for sample in full_data:
                    if len(sample) >= 64:
                        for start in range(0, min(len(sample) - 64 + 1, 256), 64):
                            self.batches.append(
                                sample[start : start + 64]
                                .astype(np.int32)
                                .reshape(1, -1)
                            )
                            if len(self.batches) >= 256:
                                break
                    if len(self.batches) >= 256:
                        break
                print(f"  Calibrator: {len(self.batches)} batches from C4 data")
            else:
                # Fallback: random tokens
                print(f"  Calibrator: C4 data not found, using random fallback")
                np.random.seed(42)
                self.batches = [
                    np.random.randint(0, 50000, size=(1, 64), dtype=np.int32)
                    for _ in range(64)
                ]

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.current_idx >= len(self.batches):
                return None
            batch = self.batches[self.current_idx]
            self.current_idx += 1
            d_arr = cp.asarray(batch)
            self._device_ptr = d_arr.data.ptr
            return [int(self._device_ptr)]

        def read_calibration_cache(self):
            cache_file = "/tmp/trt_int8_c4_calib.cache"
            if os.path.exists(cache_file):
                with open(cache_file, "rb") as f:
                    return f.read()
            return None

        def write_calibration_cache(self, cache):
            with open("/tmp/trt_int8_c4_calib.cache", "wb") as f:
                f.write(cache)

    return C4Calibrator()


def load_or_build_engine(mode: str) -> trt.ICudaEngine:
    """Load cached engine or build if not found."""
    engine_path = get_engine_path(mode)
    if os.path.exists(engine_path) and os.path.getsize(engine_path) > 0:
        print(f"Loading cached {mode} engine from {engine_path}")
        with open(engine_path, "rb") as f:
            engine_data = f.read()
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        return runtime.deserialize_cuda_engine(engine_data)
    else:
        return build_engine(mode)


def run_inference(engine: trt.ICudaEngine, token_ids: list, num_warmup: int = 5,
                  num_runs: int = 10) -> tuple:
    """Run inference and return (predicted_token, logits, avg_latency_ms, std_latency_ms)."""
    B, T = 1, len(token_ids)
    input_np = np.array([token_ids], dtype=np.int32)

    context = engine.create_execution_context()
    io_names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    iname = next(n for n in io_names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
    oname = next(n for n in io_names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
    context.set_input_shape(iname, (B, T))

    d_in = cp.asarray(input_np)
    d_out = cp.empty((1, T, engine.get_tensor_shape(oname)[2]), dtype=cp.float32)

    # Warmup
    for _ in range(num_warmup):
        context.set_tensor_address(iname, d_in.data.ptr)
        context.set_tensor_address(oname, d_out.data.ptr)
        context.execute_async_v3(0)
        cp.cuda.Stream.null.synchronize()

    # Benchmark
    times = []
    for _ in range(num_runs):
        context.set_tensor_address(iname, d_in.data.ptr)
        context.set_tensor_address(oname, d_out.data.ptr)
        t0 = time.perf_counter()
        context.execute_async_v3(0)
        cp.cuda.Stream.null.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    logits = cp.asnumpy(d_out)[0, -1, :]
    token = int(np.argmax(logits))
    return token, logits, float(np.mean(times)), float(np.std(times))


def main():
    parser = argparse.ArgumentParser(description="TensorRT Inference for Qwen3.5-0.8B")
    parser.add_argument("--prompt", type=str, required=True, help="Input prompt text")
    parser.add_argument("--mode", type=str, default="FP16",
                        choices=["FP32", "FP16", "INT8"],
                        help="Engine precision mode (default: FP16)")
    parser.add_argument("--max-tokens", type=int, default=1,
                        help="Number of tokens to generate (default: 1, single prediction)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Show top-K predictions (default: 5)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild engine even if cached")
    args = parser.parse_args()

    # ── Setup ──
    print("=" * 60)
    print(f"TensorRT Inference — Qwen3.5-0.8B ({args.mode})")
    print("=" * 60)

    load_plugins()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    token_ids = tokenizer.encode(args.prompt)
    print(f"Prompt: '{args.prompt}'")
    print(f"Token IDs: {token_ids} ({len(token_ids)} tokens)")

    # ── Load/Build Engine ──
    if args.rebuild:
        engine_path = get_engine_path(args.mode)
        if os.path.exists(engine_path):
            os.remove(engine_path)
    engine = load_or_build_engine(args.mode)

    # ── Inference ──
    print(f"\nRunning inference ({args.mode})...")
    token, logits, latency, std = run_inference(engine, token_ids)
    text = tokenizer.decode([token])

    # ── Results ──
    print(f"\n{'─' * 50}")
    print(f"Prediction:")
    print(f"  Token ID:  {token}")
    print(f"  Text:      '{text}'")
    print(f"  Logit:     {logits[token]:.4f}")
    print(f"  Latency:   {latency:.2f}ms ± {std:.2f}ms")
    print(f"\nTop-{args.top_k} predictions:")
    top_indices = np.argsort(logits)[::-1][:args.top_k]
    for i, idx in enumerate(top_indices):
        marker = " ←" if idx == token else ""
        print(f"  {i+1}. token={idx:<8} text='{tokenizer.decode([idx])}'  logit={logits[idx]:.4f}{marker}")

    # ── Multi-token generation (if requested) ──
    if args.max_tokens > 1:
        print(f"\n{'─' * 50}")
        print(f"Generating {args.max_tokens} tokens...")
        generated = token_ids.copy()
        total_time = 0.0
        for step in range(args.max_tokens):
            tok, _, lat, _ = run_inference(engine, generated, num_warmup=0, num_runs=1)
            generated.append(tok)
            total_time += lat
            gen_text = tokenizer.decode(generated[len(token_ids):])
            print(f"  Step {step+1}: token={tok} '{tokenizer.decode([tok])}' → '{gen_text}' ({lat:.1f}ms)")
        print(f"\n  Full output: '{tokenizer.decode(generated[len(token_ids):])}'")
        print(f"  Total time: {total_time:.1f}ms ({total_time/args.max_tokens:.1f}ms/token)")


if __name__ == "__main__":
    main()
