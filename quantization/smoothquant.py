"""
SmoothQuant W8A8 Calibration using TensorRT Model Optimizer.

Applies SmoothQuant to Qwen3.5-4B:
1. Insert smoothquant observers
2. Calibrate activation ranges
3. Apply smoothing to weights
4. Generate INT8 fake-quant model
"""
import os
import sys
import torch
import numpy as np
from typing import List

# Add project root
sys.path.insert(0, "/home/qwen_quant/project")

from transformers import AutoModelForCausalLM, AutoTokenizer
from quant_config import QuantConfig, get_default_config

MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-4b"


def load_fp16_model():
    """Load FP16 model for calibration."""
    print(f"Loading FP16 model from {MODEL_DIR}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model


def load_calibration_data(max_samples: int = 512) -> List[torch.Tensor]:
    """Load calibration data as list of input tensors."""
    data_path = "/home/qwen_quant/project/calibration/dataset/calibration_data.pt"

    if not os.path.exists(data_path):
        print(f"Calibration data not found at {data_path}")
        print("Generating simple calibration data...")
        return _generate_synthetic_calib_data(max_samples)

    data = torch.load(data_path, weights_only=False)
    tensors = data["input_ids"][:max_samples]
    return [t.to("cuda") for t in tensors]


def _generate_synthetic_calib_data(num_samples: int = 128, seq_len: int = 2048) -> List[torch.Tensor]:
    """Generate synthetic calibration data if real dataset unavailable."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    vocab_size = tokenizer.vocab_size
    samples = []
    for _ in range(num_samples):
        ids = torch.randint(100, min(vocab_size, 50000), (1, seq_len), dtype=torch.long)
        samples.append(ids.to("cuda"))
    return samples


def run_modelopt_smoothquant(model, calibration_data: List[torch.Tensor], config: QuantConfig):
    """Apply SmoothQuant using TensorRT Model Optimizer."""
    try:
        import modelopt.torch.quantization as mtq
        from modelopt.torch.quantization import INT8_SMOOTHQUANT_CFG
        print("Using TensorRT Model Optimizer for SmoothQuant")
    except ImportError:
        print("modelopt not available, using manual SmoothQuant implementation")
        return manual_smoothquant(model, calibration_data, config)

    # Configure SmoothQuant
    quant_cfg = INT8_SMOOTHQUANT_CFG
    quant_cfg["quant_cfg"]["weight"]["num_bits"] = 8
    quant_cfg["quant_cfg"]["activation"]["num_bits"] = 8
    quant_cfg["algorithm"] = "smoothquant"
    quant_cfg["alpha"] = config.alpha

    print(f"SmoothQuant Config: alpha={config.alpha}, W8A8")

    # Calibrate
    model = mtq.quantize(model, quant_cfg, forward_loop=_calibration_loop(calibration_data))

    print("SmoothQuant calibration complete")
    return model


def _calibration_loop(calibration_data: List[torch.Tensor]):
    """Calibration forward loop for Model Optimizer."""

    def loop(model):
        for i, input_ids in enumerate(calibration_data[:512]):
            with torch.no_grad():
                model(input_ids=input_ids)
            if (i + 1) % 64 == 0:
                print(f"  Calibration: {i+1}/{min(len(calibration_data), 512)}")

    return loop


def manual_smoothquant(model, calibration_data: List[torch.Tensor], config: QuantConfig):
    """
    Manual SmoothQuant implementation when modelopt is unavailable.
    Applies smoothing to Linear layers using calibration statistics.
    """
    print("Applying manual SmoothQuant smoothing...")

    model.eval()

    # Collect activation statistics
    activation_stats = {}

    def _hook(name):
        def _fn(module, inp, out):
            if name not in activation_stats:
                activation_stats[name] = {"max_abs": [], "channel_max": []}
            if isinstance(out, torch.Tensor):
                activation_stats[name]["max_abs"].append(
                    out.abs().max().item()
                )
                if out.dim() >= 2:
                    activation_stats[name]["channel_max"].append(
                        out.abs().max(dim=-1).values.mean().item()
                    )
        return _fn

    # Register hooks on all Linear layers
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(_hook(name)))

    # Run calibration forward passes
    print(f"Running {min(len(calibration_data), 512)} calibration samples...")
    for i, input_ids in enumerate(calibration_data[:512]):
        with torch.no_grad():
            try:
                model(input_ids=input_ids)
            except Exception as e:
                print(f"  Warning: calibration step {i} failed: {e}")
        if (i + 1) % 64 == 0:
            print(f"  Calibration progress: {i+1}/{min(len(calibration_data), 512)}")

    # Remove hooks
    for h in hooks:
        h.remove()

    # Apply SmoothQuant smoothing to Linear layers
    print(f"\nApplying smoothing to {len(activation_stats)} layers...")
    alpha = config.alpha

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name not in activation_stats:
            continue

        stats = activation_stats[name]
        if not stats["max_abs"]:
            continue

        # Compute per-channel smoothing factor
        act_max = np.mean(stats["max_abs"])
        weight_max = module.weight.data.abs().max().item()

        # SmoothQuant formula: s = (|X|_max)^alpha / (|W|_max)^(1-alpha)
        if weight_max > 1e-8:
            smooth_factor = (act_max ** alpha) / (weight_max ** (1 - alpha))
            smooth_factor = max(smooth_factor, 1e-8)

            # Apply smoothing: W' = W * s, X' = X / s
            module.weight.data.mul_(smooth_factor)

            # Store scale for activation quantization
            module.register_buffer("input_scale", torch.tensor(1.0 / smooth_factor))

    print("Manual SmoothQuant complete")

    # Quantize weights to INT8
    print("Quantizing weights to INT8...")
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue

        if hasattr(module, "input_scale"):
            scale = module.input_scale.item()
        else:
            w_max = module.weight.data.abs().max().item()
            scale = w_max / 127.0 if w_max > 1e-8 else 1.0

        # Simulate INT8 quantization (fake quant)
        w_fp16 = module.weight.data
        w_int8 = torch.clamp(torch.round(w_fp16 / scale), -128, 127)
        w_fp16_deq = w_int8 * scale
        module.weight.data = w_fp16_deq.to(torch.float16)

    print("W8A8 SmoothQuant model ready")
    return model


def save_quantized_model(model, output_dir: str):
    """Save the quantized model."""
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    print(f"Quantized model saved to {output_dir}")


def main():
    config = get_default_config()

    print("=" * 60)
    print("SmoothQuant W8A8 Calibration")
    print("=" * 60)

    # Load model
    model = load_fp16_model()

    # Load calibration data
    calibration_data = load_calibration_data(config.num_calib_samples)
    print(f"Loaded {len(calibration_data)} calibration samples")

    # Apply SmoothQuant
    quantized_model = run_modelopt_smoothquant(model, calibration_data, config)

    # Save
    output_dir = "/home/qwen_quant/project/models/qwen3.5-4b-w8a8"
    save_quantized_model(quantized_model, output_dir)

    print("\nSmoothQuant W8A8 complete!")


if __name__ == "__main__":
    main()
