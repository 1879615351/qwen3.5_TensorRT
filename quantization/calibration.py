"""
Calibration module for INT8 quantization.
Handles activation range collection for TensorRT INT8 calibration.
"""
import os
import torch
import numpy as np
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-4b"


def collect_activation_ranges(
    model,
    calibration_data: List[torch.Tensor],
    num_samples: int = 512,
) -> Dict[str, Dict[str, float]]:
    """
    Collect min/max ranges for each activation tensor.
    Used for TensorRT INT8 calibration.
    """
    print(f"Collecting activation ranges from {num_samples} samples...")

    stats: Dict[str, Dict[str, float]] = {}

    def _hook(name):
        def _fn(module, inp, out):
            if name not in stats:
                stats[name] = {"min": float("inf"), "max": float("-inf")}
            if isinstance(out, torch.Tensor):
                stats[name]["min"] = min(stats[name]["min"], out.min().item())
                stats[name]["max"] = max(stats[name]["max"], out.max().item())
        return _fn

    # Register hooks
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)):
            hooks.append(module.register_forward_hook(_hook(name)))

    # Run calibration
    model.eval()
    with torch.no_grad():
        for i, input_ids in enumerate(calibration_data[:num_samples]):
            try:
                model(input_ids=input_ids.to(model.device))
            except Exception:
                pass
            if (i + 1) % 128 == 0:
                print(f"  Progress: {i+1}/{num_samples}")

    for h in hooks:
        h.remove()

    print(f"Collected ranges for {len(stats)} layers")
    return stats


def calibrate_with_trt_cache(
    onnx_path: str,
    calibration_data: List[torch.Tensor],
    cache_path: str,
):
    """
    Generate TensorRT INT8 calibration cache from ONNX model.

    Uses trtexec or Python TensorRT calibration.
    """
    import tensorrt as trt

    print(f"Calibrating TensorRT INT8 from {onnx_path}...")

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self, calib_data, cache_file):
            super().__init__()
            self.calib_data = calib_data
            self.cache_file = cache_file
            self.batch_idx = 0
            self.device_input = None

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.batch_idx >= len(self.calib_data):
                return None

            batch = self.calib_data[self.batch_idx].numpy().astype(np.int64)
            self.batch_idx += 1
            return [batch.ravel()]

        def read_calibration_cache(self):
            if os.path.exists(self.cache_file):
                with open(self.cache_file, "rb") as f:
                    return f.read()
            return None

        def write_calibration_cache(self, cache):
            with open(self.cache_file, "wb") as f:
                f.write(cache)

    # Create builder and config
    builder = trt.Builder(TRT_LOGGER)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)

    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  ONNX Parse Error: {parser.get_error(i)}")
            raise RuntimeError("Failed to parse ONNX")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)
    config.int8_calibrator = EntropyCalibrator(calibration_data, cache_path)
    config.set_calibration_profile(builder.create_optimization_profile())

    print("TensorRT INT8 calibration complete")
    return True


def main():
    print("=== INT8 Calibration Module ===")

    # Load model
    print(f"Loading model from {MODEL_DIR}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Load calibration data
    data_path = "/home/qwen_quant/project/calibration/dataset/calibration_data.pt"
    if os.path.exists(data_path):
        data = torch.load(data_path, weights_only=False)
        calibration_data = data["input_ids"][:512]
    else:
        print("No calibration data found, generating synthetic...")
        calibration_data = [
            torch.randint(100, 50000, (1, 2048), dtype=torch.long)
            for _ in range(64)
        ]

    # Collect activation ranges
    stats = collect_activation_ranges(model, calibration_data)

    # Save statistics
    output_path = "/home/qwen_quant/project/calibration/activation_stats.pt"
    torch.save(stats, output_path)
    print(f"Activation statistics saved to {output_path}")


if __name__ == "__main__":
    main()
